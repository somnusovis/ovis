"""Read-only genotype extraction and deterministic common-substrate assays.

The assay never writes to the source world.  It compares inherited executable
programs in fresh, mutation-disabled worlds with paired random seeds.  The
result is evidence about performance in this declared substrate, not a scalar
fitness function and not proof of open-ended evolution.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sqlite3
from statistics import median

from .core import Config, RULE_VERSION, SEED_PROGRAM, World


def genotype(code: list[int]) -> str:
    return hashlib.sha256(bytes(code)).hexdigest()[:12]


def dominant_from_world(directory: str | Path) -> dict:
    """Return the current dominant executable code from a verified checkpoint."""
    path = Path(directory).resolve() / "world.sqlite3"
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=10) as db:
        row = db.execute(
            "SELECT fingerprint,payload FROM checkpoints ORDER BY tick DESC LIMIT 1"
        ).fetchone()
    if row is None:
        raise ValueError("world has no checkpoint")
    if hashlib.sha256(row[1].encode()).hexdigest() != row[0]:
        raise ValueError("checkpoint checksum mismatch")
    snapshot = json.loads(row[1])
    if snapshot.get("rules") != RULE_VERSION:
        raise ValueError("unsupported rule version")
    groups = Counter(tuple(p["code"]) for p in snapshot["programs"])
    if not groups:
        raise ValueError("world is extinct")
    code, count = min(groups.items(), key=lambda item: (-item[1], item[0]))
    return {
        "world": str(Path(directory).resolve()),
        "tick": snapshot["tick"],
        "checkpoint": row[0],
        "population": len(snapshot["programs"]),
        "count": count,
        "share": count / len(snapshot["programs"]),
        "code": list(code),
        "genotype": genotype(list(code)),
        "config": snapshot["config"],
        "rules": snapshot["rules"],
    }


def scaled_config(source: Config, seed: int, population: int = 192) -> Config:
    """Preserve per-capita resource pressure while bounding assay cost."""
    population = max(source.founders, min(population, source.max_population))
    scale = population / source.max_population
    founders = max(1, round(source.founders * scale))
    return replace(
        source,
        seed=seed,
        founders=founders,
        max_population=population,
        memory_words=max(founders * source.max_genome, round(source.memory_words * scale)),
        cpu_slots=max(founders, round(source.cpu_slots * scale)),
        supply_per_zone=source.supply_per_zone * scale,
        bank_capacity=source.bank_capacity * scale,
        mutation_enabled=False,
        mutation_rate=0.0,
    )


def run_genotype(code: list[int], config: Config, ticks: int) -> dict:
    if not config.min_genome <= len(code) <= config.max_genome:
        raise ValueError("candidate genome length is outside configured bounds")
    world = World(config)
    for program in world.programs.values():
        program.code = list(code)
    for _ in range(ticks):
        if not world.programs:
            break
        world.step()
        world.drain_events()
    m = world.metrics()
    return {
        "tick": m["tick"],
        "extinct": not world.programs,
        "alive": m["alive"],
        "descendants": m["descendant_births"],
        "services": m["services"],
        "instructions": m["instructions"],
        "services_per_million_instructions": round(
            m["services"] * 1_000_000 / max(1, m["instructions"]), 6
        ),
        "credits": m["credits"],
        "max_generation": m["max_generation"],
    }


def _comparison(candidate: list[dict], ancestor: list[dict]) -> dict:
    metrics = ("alive", "descendants", "services_per_million_instructions", "credits")
    result = {}
    for key in metrics:
        diffs = [a[key] - b[key] for a, b in zip(candidate, ancestor)]
        result[key] = {
            "candidate_median": median(r[key] for r in candidate),
            "ancestor_median": median(r[key] for r in ancestor),
            "paired_difference_median": median(diffs),
            "candidate_wins": sum(x > 0 for x in diffs),
            "ties": sum(x == 0 for x in diffs),
            "replicates": len(diffs),
        }
    return result


def common_substrate_assay(source: dict, *, ticks: int = 2400,
                           replicates: int = 8, seed: int = 91000,
                           population: int = 192) -> dict:
    if ticks < 1 or replicates < 2:
        raise ValueError("ticks must be positive and replicates must be at least two")
    candidate_code = source["code"]
    base = Config(**source["config"])
    candidate_runs, ancestor_runs, configs = [], [], []
    for assay_seed in range(seed, seed + replicates):
        cfg = scaled_config(base, assay_seed, population)
        configs.append(asdict(cfg))
        candidate_runs.append(run_genotype(candidate_code, cfg, ticks))
        ancestor_runs.append(run_genotype(SEED_PROGRAM, cfg, ticks))
    return {
        "schema": 1,
        "kind": "paired-common-substrate-assay",
        "interpretation": (
            "Mutation is disabled and each pair uses the same declared substrate and random seed. "
            "Differences are repeatable performance evidence in this assay, not a universal fitness "
            "score or proof of open-ended evolution."
        ),
        "source": source,
        "ticks": ticks,
        "replicates": replicates,
        "seeds": list(range(seed, seed + replicates)),
        "assay_configs": configs,
        "candidate": {"genotype": genotype(candidate_code), "code": candidate_code,
                      "runs": candidate_runs},
        "engineered_ancestor": {"genotype": genotype(SEED_PROGRAM),
                                "code": list(SEED_PROGRAM), "runs": ancestor_runs},
        "comparison": _comparison(candidate_runs, ancestor_runs),
    }


def chinese_report(result: dict) -> str:
    src, comp = result["source"], result["comparison"]
    labels = {
        "alive": "终点存活数",
        "descendants": "后代出生数",
        "services_per_million_instructions": "每百万指令有效输出",
        "credits": "终点执行额度",
    }
    lines = [
        "# OVIS 共同基质配对复测",
        "",
        f"来源世界：`{src['world']}`，已提交 T{src['tick']}。",
        f"候选为当时主导程序 `{src['genotype']}`：{src['count']}/{src['population']} "
        f"（{src['share']:.1%}）。",
        f"共 {result['replicates']} 对复测，每对运行 {result['ticks']} tick；变异关闭，"
        "候选与人工祖先使用相同配置和配对随机种子。",
        "",
        "| 指标 | 候选中位数 | 祖先中位数 | 配对差中位数 | 候选胜/平/总数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in labels.items():
        c = comp[key]
        lines.append(f"| {label} | {c['candidate_median']:.6g} | "
                     f"{c['ancestor_median']:.6g} | {c['paired_difference_median']:.6g} | "
                     f"{c['candidate_wins']}/{c['ties']}/{c['replicates']} |")
    lines += [
        "",
        "这是特定人工基质中的可重复表现对照。它可以支持或反驳‘候选在该环境下优于祖先’的具体说法，",
        "不能单独证明普适适应性、复杂度增长或开放式进化。多个种子仍只是有限样本。",
    ]
    return "\n".join(lines) + "\n"
