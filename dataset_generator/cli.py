"""CLI(规范 23 节):

    python -m dataset_generator generate --episodes 20000 --output data/
    python -m dataset_generator validate --input data/train.jsonl
    python -m dataset_generator stats     --input data/train.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

from dataset_generator.export.jsonl import compute_stats, print_stats, write_jsonl
from dataset_generator.generator.sampler import ROLE_TARGETS, Sampler
from dataset_generator.generator.trajectory import EpisodeBuilder, replay_episode
from dataset_generator.validation.dataset_validator import DatasetValidator, load_jsonl_episodes

CONFIG_PATH = Path(__file__).parent / "configs" / "generator.yaml"


def load_config(path: Path) -> dict:
    import yaml
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    return {}


def _split_quotas(total: int) -> dict[str, int]:
    train = int(total * 0.8)
    valid = int(total * 0.1)
    test = total - train - valid
    return {"train": train, "valid": valid, "test": test}


_SPLIT_UNIVERSE = {"train": "train", "valid": "train", "test": "test"}
_SPLIT_ID_RANGE = {"train": (100, 4999), "valid": (5000, 6999), "test": (7000, 9999)}
# --universe:所有 split 使用同一独立宇宙(如 Phase 9 Test B 的 "unseen"),
# 实体 ID 段与 train/test 完全错开。
# 每个宇宙单独一段:不同宇宙撞 ID 不影响训练(它们从不同时加载),但会让跨宇宙的
# 日志/分析无法区分实体来源,排查时很费劲。
_UNIVERSE_ID_RANGE: dict[str, tuple[int, int]] = {
    "unseen": (20000, 29999),
    "mine": (30000, 39999),
}
_DEFAULT_UNIVERSE_ID_RANGE = (20000, 29999)


def _split_universe_config(universe: str | None) -> tuple[dict[str, str], dict[str, tuple[int, int]]]:
    if not universe:
        return _SPLIT_UNIVERSE, _SPLIT_ID_RANGE
    rng = _UNIVERSE_ID_RANGE.get(universe, _DEFAULT_UNIVERSE_ID_RANGE)
    return ({s: universe for s in ("train", "valid", "test")},
            {s: rng for s in ("train", "valid", "test")})


def cmd_generate(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config)) if args.config else load_config(CONFIG_PATH)
    seed = args.seed if args.seed is not None else cfg.get("seed", 20260919)
    rng = random.Random(seed)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = args.episodes
    quotas = _split_quotas(total)
    split_universe, split_id_range = _split_universe_config(getattr(args, "universe", None))
    max_attempts_factor = float(cfg.get("max_attempts_factor", 1.6))

    validator = DatasetValidator()
    sampler = Sampler(rng, cfg.get("sampler"))

    counters = {
        "generated": 0, "valid": 0, "invalid": 0, "filtered": 0,
        "drop_reasons": Counter(), "role_targets": ROLE_TARGETS,
    }
    seen_worlds: set[str] = set()
    role_counter: Counter[str] = Counter()
    split_records: dict[str, list[dict]] = {"train": [], "valid": [], "test": []}
    hard_negatives: list[dict] = []
    episode_counter = 0
    example: dict | None = None

    t0 = time.time()
    for split, quota in quotas.items():
        builder = EpisodeBuilder(random.Random(rng.randint(0, 2**31 - 1)),
                                 split_universe[split], split_id_range[split])
        attempts = 0
        max_attempts = int(quota * max_attempts_factor) + 100
        accepted = 0
        while accepted < quota and attempts < max_attempts:
            attempts += 1
            counters["generated"] += 1
            builder.task_gen.large_file_prob = sampler.large_file_prob
            goal, difficulty, fault_kind = sampler.sample()
            episode_counter += 1
            episode_id = f"E{episode_counter:06d}"
            try:
                result = builder.build(episode_id, goal, difficulty, fault_kind)
            except Exception as exc:  # noqa: BLE001 - 任何生成失败都记为过滤并继续
                counters["filtered"] += 1
                counters["drop_reasons"][type(exc).__name__ + ": " + str(exc)[:60]] += 1
                continue
            problems = validator.validate_episode(result.records)
            if result.world is not None:
                problems = problems + replay_episode(result.world, result.records)
            if problems:
                counters["invalid"] += 1
                counters["drop_reasons"]["validation: " + problems[0][:70]] += 1
                continue
            # 隐藏世界指纹去重(规范 21 节 #12)
            world_fp = _world_fingerprint(result)
            if world_fp in seen_worlds:
                counters["invalid"] += 1
                counters["drop_reasons"]["duplicate_world"] += 1
                continue
            seen_worlds.add(world_fp)
            counters["valid"] += 1
            accepted += 1
            records = result.records
            split_records[split].extend(records)
            for rec in records:
                role_counter[rec["context"]["train_role"]] += 1
            hard_negatives.extend(result.negatives)
            # FINISH_DECISION 切片(规范 7.10 节)
            if sampler.want_finish_slice():
                episode_counter += 1
                slice_rec = EpisodeBuilder.finish_slice(f"E{episode_counter:06d}", result)
                if slice_rec is not None:
                    counters["generated"] += 1
                    counters["valid"] += 1
                    accepted += 1
                    split_records[split].append(slice_rec)
                    role_counter["finish"] += 1
            # 挑选完整样例(规范 24 节):优先带同名进程死端检查的端口任务(展示结构干扰与恢复)
            good = (result.goal == "FIND_PORT_OWNER" and difficulty in ("medium", "hard")
                    and (result.fault or {}).get("kind") == "dead_end_inspect"
                    and bool(result.negatives) and len(result.records) >= 5)
            if example is None or (good and not example["_good"]):
                example = _build_example(episode_id, result, split_universe[split])
                example["_good"] = good
            # 动态调整(规范 18 节)
            if counters["valid"] % 500 == 0:
                shares = {r: c / max(1, sum(role_counter.values())) for r, c in role_counter.items()}
                notes = sampler.adjust(shares, counters["valid"])
                if notes:
                    print(f"[sampler] adjust @ valid={counters['valid']}: {notes}", file=sys.stderr)
        if accepted < quota:
            print(f"[warn] split {split}: only {accepted}/{quota} episodes after {attempts} attempts",
                  file=sys.stderr)

    # 导出(规范 22 节)
    for split in ("train", "valid", "test"):
        write_jsonl(out_dir / f"{split}.jsonl", split_records[split])
    write_jsonl(out_dir / "hard_negative.jsonl", hard_negatives)

    stats = compute_stats(split_records, hard_negatives, counters)
    stats["seed"] = seed
    stats["elapsed_seconds"] = round(time.time() - t0, 1)
    with open(out_dir / "stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    if example is not None:
        example.pop("_good", None)
        ex_dir = Path(__file__).parent / "examples"
        ex_dir.mkdir(parents=True, exist_ok=True)
        with open(ex_dir / "example_episode.json", "w", encoding="utf-8") as fh:
            json.dump(example, fh, ensure_ascii=False, indent=2)

    print(f"== generate done in {stats['elapsed_seconds']}s ==")
    print_stats(stats)
    return 0


def _world_fingerprint(result) -> str:
    """基于隐藏世界实质内容的去重指纹(任务 + 文件路径/内容 + 进程组合 + 端口)。"""
    world = result.world
    files = sorted((e.attributes.get("path"), hash(e.attributes.get("content", "")))
                   for e in world.by_type("file"))
    procs = sorted((e.attributes.get("name"), e.attributes.get("user"), e.attributes.get("cwd"))
                   for e in world.by_type("process"))
    ports = sorted(int(p.attributes["number"]) for p in world.by_type("port"))
    runtimes = sorted((r.attributes.get("name"), r.attributes.get("version")) for r in world.by_type("runtime"))
    payload = json.dumps({"goal": result.goal, "params": result.task.parameters,
                          "difficulty": result.difficulty, "fault": result.fault,
                          "files": files, "procs": procs, "ports": ports, "runtimes": runtimes},
                         sort_keys=True)
    return hashlib.sha1(payload.encode()).hexdigest()


def _build_example(episode_id: str, result, universe: str) -> dict:
    """规范 24 节:完整样例(合成世界 -> 任务 -> GT -> 决策/观察/状态演化)。"""
    return {
        "episode_id": episode_id,
        "universe": universe,
        "task": {"goal": result.task.goal, "parameters": result.task.parameters},
        "ground_truth": result.gt.to_json(),
        "difficulty": result.difficulty,
        "fault": result.fault,
        "synthetic_world": result.world.serialize_hidden() if result.world else None,
        "steps": result.records,
    }


def cmd_validate(args: argparse.Namespace) -> int:
    # hard_negative.jsonl 走专用结构校验
    with open(args.input, encoding="utf-8") as fh:
        first = fh.readline()
    probe = json.loads(first) if first.strip() else {}
    if "correct_decision" in probe:
        from dataset_generator.schema import HardNegativeRecord
        total, bad = 0, 0
        with open(args.input, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    HardNegativeRecord.model_validate_json(line)
                except Exception:  # noqa: BLE001
                    bad += 1
        summary = {"file": args.input, "kind": "hard_negative", "records": total, "invalid": bad}
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if bad == 0 else 1
    validator = DatasetValidator()
    summary = validator.validate_file(args.input)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["invalid_episodes"] == 0 else 1


def cmd_stats(args: argparse.Namespace) -> int:
    episodes, parse_errors = load_jsonl_episodes(args.input)
    records = [r for recs in episodes.values() for r in recs]
    split_data = {"all": records}
    stats = compute_stats(split_data, [], {})
    stats["parse_errors"] = parse_errors
    print_stats(stats)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dataset_generator",
                                     description="LDM 训练数据生成器(Synthetic World -> Structured Decision)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="生成训练数据")
    p_gen.add_argument("--episodes", type=int, default=20000, help="episode 总数(80/10/10 切分)")
    p_gen.add_argument("--output", default="data", help="输出目录")
    p_gen.add_argument("--seed", type=int, default=None)
    p_gen.add_argument("--config", default=None, help="generator.yaml 路径")
    p_gen.add_argument("--universe", default=None,
                       help="所有 split 使用指定宇宙(如 unseen);默认 train/valid=train, test=test")

    p_val = sub.add_parser("validate", help="校验 JSONL 数据文件")
    p_val.add_argument("--input", required=True)

    p_st = sub.add_parser("stats", help="统计 JSONL 数据文件")
    p_st.add_argument("--input", required=True)

    args = parser.parse_args(argv)
    if args.command == "generate":
        return cmd_generate(args)
    if args.command == "validate":
        return cmd_validate(args)
    return cmd_stats(args)


if __name__ == "__main__":
    raise SystemExit(main())
