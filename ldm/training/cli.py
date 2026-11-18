"""训练闭环 CLI:ldm-train(独立于 ldm 运行时 CLI)。

用法:
  ldm-train pipeline --n-train 30 --n-eval 12 --rounds 2 --levels 1-8 --out runs/exp1
  ldm-train generate --n 10 --levels 1-4 --seed 7 --out scenarios.jsonl
  ldm-train collect --scenarios scenarios.jsonl --teacher rule --out traj.jsonl
  ldm-train train --traj scenarios.jsonl --config ldm/configs/tiny_model.yaml --ckpt ckpt.pt
  ldm-train eval --ckpt ckpt.pt --scenarios scenarios.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ldm.evaluation.evaluator import EvaluationAgent
from ldm.training.dataset.dataset import DatasetBuilder
from ldm.training.generator.generator import ScenarioGenerator
from ldm.training.generator.runner import ScenarioRunner
from ldm.training.hard_examples.store import HardExampleStore
from ldm.training.teacher.teacher import RuleTeacher, Teacher
from ldm.training.trainer.bc import BCTrainer, build_model


def _parse_levels(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    if "-" in raw:
        lo, _, hi = raw.partition("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in raw.split(",")]


def _get_teacher(name: str) -> Teacher:
    if name == "rule":
        return RuleTeacher()
    if name == "llm":
        from ldm.training.teacher.llm import LLMTeacher

        # LLM 失败时降级到规则教师,保证不中断造数据(降级步会被标记)
        return LLMTeacher(fallback=RuleTeacher())
    raise SystemExit(f"未知教师: {name}(可扩展: llm / ensemble,见 training/teacher/teacher.py)")


def _load_specs(path: str) -> list[Any]:
    from ldm.training.generator.scenario import ScenarioSpec

    specs: list[ScenarioSpec] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                specs.append(ScenarioSpec.model_validate(json.loads(line)))
    return specs


def _save_specs(specs: list[Any], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for spec in specs:
            fh.write(json.dumps(spec.model_dump(mode="json"), ensure_ascii=True) + "\n")


def cmd_pipeline(args: argparse.Namespace) -> int:
    import torch

    torch.manual_seed(args.seed)
    from ldm.model.decision_model import ModelConfig
    from ldm.training.pipeline import SelfImprovementPipeline

    config = ModelConfig.from_dict(_load_model_config(args.config)) if args.config else ModelConfig(
        layers=2, hidden_size=64, num_heads=2, hash_buckets=1024, max_entities=32, dropout=0.0
    )
    pipeline = SelfImprovementPipeline(
        teacher=_get_teacher(args.teacher),
        model_config=config,
        hard_examples=HardExampleStore(Path(args.out) / "hard_examples.jsonl") if args.out else None,
        out_dir=args.out,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=args.seed,
    )
    reports = pipeline.run(
        rounds=args.rounds,
        n_train_scenarios=args.n_train,
        n_eval_scenarios=args.n_eval,
        levels=_parse_levels(args.levels),
    )
    for report in reports:
        print(json.dumps(report.summary(), ensure_ascii=True, indent=2))
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        with open(Path(args.out) / "pipeline_report.json", "w", encoding="utf-8") as fh:
            json.dump([r.summary() for r in reports], fh, ensure_ascii=True, indent=2)
    return 0


def _load_model_config(path: str | None) -> dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data.get("model", {})


def cmd_generate(args: argparse.Namespace) -> int:
    generator = ScenarioGenerator(seed=args.seed)
    specs = generator.generate(args.n, levels=_parse_levels(args.levels))
    _save_specs(specs, args.out)
    print(json.dumps({"generated": len(specs), "output": args.out}, ensure_ascii=True))
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    specs = _load_specs(args.scenarios)
    teacher = _get_teacher(args.teacher)
    runner = ScenarioRunner(max_steps=args.max_steps)
    from ldm.training.reward.reward import RuleRewardFunction

    reward = RuleRewardFunction()
    builder = DatasetBuilder()
    kept: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    dropped = 0
    for spec in specs:
        run = runner.run(teacher, spec)
        records = [r.to_json() for r in run.records]
        score = reward.score_episode(records, spec.model_dump(mode="json"))
        if score.flags.get("task_done"):
            kept.append((spec.model_dump(mode="json"), records))
        else:
            dropped += 1
    count = builder.save_jsonl(builder.from_trajectories(kept), args.out)
    print(json.dumps({"examples": count, "episodes_kept": len(kept), "episodes_dropped": dropped, "output": args.out}, ensure_ascii=True))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    import torch

    torch.manual_seed(args.seed)
    examples = DatasetBuilder.load_jsonl(args.data)
    config = ModelConfig.from_dict(_load_model_config(args.config)) if args.config else None
    trainer = BCTrainer(build_model(config), batch_size=args.batch_size, epochs=args.epochs)
    report = trainer.train(examples)
    trainer.save(args.ckpt)
    print(json.dumps(report.summary(), ensure_ascii=True, indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    specs = _load_specs(args.scenarios)
    config = ModelConfig.from_dict(_load_model_config(args.config)) if args.config else None
    trainer = BCTrainer(build_model(config))
    trainer.load(args.ckpt)
    teacher = _get_teacher(args.teacher)
    runner = ScenarioRunner(max_steps=args.max_steps)
    teacher_runs = {spec.scenario_id: runner.run(teacher, spec) for spec in specs}
    evaluator = EvaluationAgent(runner=runner, hard_example_store=HardExampleStore(args.hard_examples) if args.hard_examples else None)
    report = evaluator.evaluate(trainer.model, specs, teacher_runs=teacher_runs)
    print(json.dumps(report.metrics(), ensure_ascii=True, indent=2))
    return 0




def cmd_compare(args: argparse.Namespace) -> int:
    """ldm-train compare --synthetic <synthetic_metrics.json> --real <real_metrics.json>"""
    from pathlib import Path

    syn = json.loads(Path(args.synthetic).read_text(encoding="utf-8")) if args.synthetic else {}
    real = json.loads(Path(args.real).read_text(encoding="utf-8")) if args.real else {}
    print(json.dumps({"synthetic": syn, "real": real}, ensure_ascii=False, indent=2))
    return 0


def cmd_llm_check(args: argparse.Namespace) -> int:
    """Phase 10 §十四:LLM 教师凭证/连通性自检(不写任何数据)。"""
    from ldm.training.teacher.llm import LLMTeacher

    teacher = LLMTeacher(model=args.model)
    result = teacher.health_check()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


def cmd_teacher_agreement(args: argparse.Namespace) -> int:
    """Phase 10 §十五:两个教师在相同 context 上的一致性(默认 reference vs llm)。

    `--a reference` 表示基准取数据集自带 label(产出该数据的 ground-truth 教师决策),
    这是唯一覆盖全部 goal 的可信参照;`--a rule` 走 ldm 自带 RuleTeacher(仅覆盖 3/9 goal,
    仅用于小规模自检,跑 data_v2 会因 unknown_goal 严重低估一致性)。
    """
    from ldm.evaluation.teacher_agreement import (
        recompute_alignment,
        run_teacher_agreement,
        write_agreement_report,
    )
    from ldm.training.dataset.loader import load_split

    # --recompute:对已有报告的 steps 离线重算三层一致性(不重跑教师、不花 LLM 额度)。
    # 判定规则更新后应走这条路,避免为了刷新指标重复调用外部 API。
    if getattr(args, "recompute", None):
        src = json.loads(Path(args.recompute).read_text(encoding="utf-8"))
        result = recompute_alignment(src)
        if args.out:
            write_agreement_report(result, args.out)
            print(f"[agreement] -> {args.out}", file=sys.stderr)
        print(json.dumps(result["alignment"], ensure_ascii=False, indent=2))
        return 0

    # data/*.jsonl 是 episode-step 记录格式,必须经 load_split 归一化为 DatasetExample。
    examples = load_split(args.data) if args.data else []
    if not examples:
        raise SystemExit("teacher-agreement 需要 --data(episode-step JSONL,如 data_v2/valid.jsonl)")
    # 文件按 episode 分组,直接取前 N 条会退化成同一 episode 的连续步 ->
    # 改为**均匀跨全集抽样**,保证 context 覆盖不同 episode/goal。
    if args.limit and len(examples) > args.limit:
        stride = len(examples) / args.limit
        examples = [examples[min(int(i * stride), len(examples) - 1)] for i in range(args.limit)]
    reference_from_label = args.a == "reference"
    a = _get_teacher("rule") if reference_from_label else _get_teacher(args.a)
    b = _get_teacher(args.b)
    result = run_teacher_agreement(a, b, examples, limit=args.limit,
                                   sample_disagreements=args.samples,
                                   reference_from_label=reference_from_label)
    result["teacher_a"] = args.a
    result["teacher_b"] = args.b
    result["data"] = args.data
    if args.out:
        write_agreement_report(result, args.out)
        print(f"[agreement] -> {args.out}", file=sys.stderr)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_ablation(args: argparse.Namespace) -> int:
    """Phase 10 §十八:EXP-A/B/C 统一评测网格 + markdown 报告。"""
    from ldm.evaluation.ablation import parse_pairs, run_ablation, write_ablation_report

    experiments = parse_pairs(args.experiments, "--experiments")
    test_sets = parse_pairs(args.tests, "--tests")
    if not experiments or not test_sets:
        raise SystemExit("ablation 需要 --experiments A=runs/..,B=runs/.. --tests v1=data/test.jsonl,v2=data_v2/test.jsonl")
    report = run_ablation(experiments, test_sets)
    json_path, md_path = write_ablation_report(report, args.out)
    print(f"[ablation] -> {md_path}")
    print(f"[ablation] -> {json_path}")
    return 0


def cmd_confusion(args: argparse.Namespace) -> int:
    """Phase 10.6:教师强制逐步混淆矩阵。

    只做**单步**预测(教师强制),不跑 rollout —— 目的是把"状态表示有没有学到"
    与"rollout 误差累积"分开;后者归 §十八 的评测网格。
    """
    import torch
    import yaml

    from ldm.evaluation.confusion import build_confusion, write_confusion_report
    from ldm.evaluation.offline import evaluate_split
    from ldm.model.decision_model import ModelConfig
    from ldm.training.dataset.loader import load_split
    from ldm.training.trainer.bc import build_model

    torch.set_num_threads(args.threads)
    run_dir = Path(args.run)
    # 用 run 目录里的 config.yaml 副本建模型 —— 保证结构与该 checkpoint 一致,
    # 不依赖 ldm/configs 下的默认值(各实验的层数/宽度可能不同)。
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.exists():
        raise SystemExit(f"缺少 {cfg_path};无法确定模型结构")
    cfg = ModelConfig.from_dict(yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["model"])

    ckpt = Path(args.ckpt) if args.ckpt else run_dir / "checkpoints" / "best.pt"
    if not ckpt.exists():
        ckpt = run_dir / "checkpoints" / "last.pt"
    if not ckpt.exists():
        raise SystemExit(f"{run_dir} 下没有 checkpoint")

    model = build_model(cfg)
    model.load_state_dict(torch.load(ckpt, weights_only=False))
    # limit 仅用于抽样冒烟。注意文件按 episode 分组,取前 N 条会偏向少数 goal,
    # 正式报告必须跑全量,否则 tool 矩阵会缺行、比例失真。
    examples = load_split(args.test, limit=args.limit)
    if not examples:
        raise SystemExit(f"{args.test} 没有可用样本")
    result = evaluate_split(model, examples, batch_size=args.batch_size)

    report = build_confusion(result["steps"])
    report["checkpoint"] = str(ckpt)
    report["test"] = args.test
    report["n_examples"] = len(examples)
    report["overall_metrics"] = result["metrics"]["overall"]

    out_dir = Path(args.out) if args.out else run_dir / "confusion"
    json_path, md_path = write_confusion_report(
        report, out_dir, title=f"教师强制逐步混淆矩阵 — {run_dir.name}")
    print(f"[confusion] -> {md_path}")
    print(f"[confusion] -> {json_path}")
    return 0


def cmd_hard_examples(args: argparse.Namespace) -> int:
    """Phase 10.7:从学生模型的逐步错误挖 hard example(错题回灌的输入)。

    用**教师强制**口径(输入真实历史),与 `confusion` 同源。理由:BC 训练数据本身就是
    教师强制构造的;若用 rollout 的上下文挖矿,挖出的 context 会偏离训练分布,
    回灌时反而引入分布错位。
    """
    import torch
    import yaml

    from ldm.evaluation.offline import evaluate_split
    from ldm.model.decision_model import ModelConfig
    from ldm.training.dataset.loader import load_split
    from ldm.training.hard_examples.store import HardExampleStore
    from ldm.training.trainer.bc import build_model

    torch.set_num_threads(args.threads)
    run_dir = Path(args.run)
    cfg = ModelConfig.from_dict(yaml.safe_load(
        (run_dir / "config.yaml").read_text(encoding="utf-8"))["model"])
    ckpt = Path(args.ckpt) if args.ckpt else run_dir / "checkpoints" / "best.pt"
    if not ckpt.exists():
        ckpt = run_dir / "checkpoints" / "last.pt"
    if not ckpt.exists():
        raise SystemExit(f"{run_dir} 下没有 checkpoint")

    model = build_model(cfg)
    model.load_state_dict(torch.load(ckpt, weights_only=False))

    wanted = set(args.error_types) if args.error_types else None
    store = HardExampleStore(args.out)
    store.clear()
    by_type: dict[str, int] = {}
    by_task: dict[str, int] = {}
    total_steps = 0
    for split in args.test:
        examples = load_split(split, limit=args.limit)
        if not examples:
            continue
        total_steps += len(examples)
        result = evaluate_split(model, examples, batch_size=args.batch_size)
        for example, step in zip(examples, result["steps"]):
            etype = step.get("error_type")
            if not etype or step.get("exact_ok"):
                continue
            if wanted and etype not in wanted:
                continue
            store.add(context=example.context, teacher_decision=step["expected"],
                      student_decision=step["predicted"], error_type=etype,
                      scenario_id=f"{step['episode_id']}#step{step['step']}")
            by_type[etype] = by_type.get(etype, 0) + 1
            by_task[step["task"]] = by_task.get(step["task"], 0) + 1
    print(json.dumps({
        "checkpoint": str(ckpt), "splits": list(args.test),
        "evaluated_steps": total_steps, "hard_examples": len(store),
        "by_error_type": dict(sorted(by_type.items())),
        "by_task": dict(sorted(by_task.items())),
        "out": str(args.out),
    }, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ldm-train", description="LDM 训练闭环 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("pipeline", help="生成→教学→BC训练→考试→错题回灌 完整闭环")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--n-train", type=int, default=20)
    p.add_argument("--n-eval", type=int, default=10)
    p.add_argument("--levels", help="课程级别,如 1-4 或 1,3,5(默认 1-8 轮转)")
    p.add_argument("--teacher", default="rule")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--config", help="模型配置 YAML(默认内置 tiny 架构)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="产物目录(数据集/checkpoint/错题集/报告)")
    p.set_defaults(func=cmd_pipeline)

    p = sub.add_parser("generate", help="只生成场景")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--levels")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("collect", help="教师跑场景 → 示范数据集")
    p.add_argument("--scenarios", required=True)
    p.add_argument("--teacher", default="rule")
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser("train", help="BC 训练")
    p.add_argument("--data", required=True, help="DatasetExample JSONL")
    p.add_argument("--config", help="模型配置 YAML")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt", required=True)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="学生模型考试")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--scenarios", required=True)
    p.add_argument("--config", help="模型配置 YAML")
    p.add_argument("--teacher", default="rule")
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument("--hard-examples", help="错题集输出路径")
    p.set_defaults(func=cmd_eval)
    p_cmp = sub.add_parser("compare", help="对比 synthetic / real 指标(Phase 10)")
    p_cmp.add_argument("--synthetic", default="runs/transfer_001/synthetic_metrics.json")
    p_cmp.add_argument("--real", default="runs/transfer_001/real_metrics.json")
    p_cmp.set_defaults(func=cmd_compare)

    p_llm = sub.add_parser("llm-check", help="Phase 10 §十四:LLM 教师凭证/连通性自检")
    p_llm.add_argument("--model", default=None, help="覆盖 LDM_LLM_MODEL")
    p_llm.set_defaults(func=cmd_llm_check)

    p_ag = sub.add_parser("teacher-agreement", help="Phase 10 §十五:两教师决策一致性")
    p_ag.add_argument("--a", default="reference",
                      help="基准教师:reference=数据集label(全goal,推荐) / rule=ldm RuleTeacher(仅3/9 goal)")
    p_ag.add_argument("--b", default="llm")
    p_ag.add_argument("--data", default="data_v2/valid.jsonl",
                      help="episode-step JSONL(如 data_v2/valid.jsonl),内部经 load_split 归一化")
    p_ag.add_argument("--limit", type=int, default=200)
    p_ag.add_argument("--samples", type=int, default=20, help="不一致样本抽样条数")
    p_ag.add_argument("--out", default="runs/teacher_agreement.json")
    p_ag.add_argument("--recompute", default=None,
                      help="已有报告路径:只重算三层一致性(alignment),不重跑教师/不花额度")
    p_ag.set_defaults(func=cmd_teacher_agreement)

    p_ab = sub.add_parser("ablation", help="Phase 10 §十八:EXP-A/B/C 统一评测网格")
    p_ab.add_argument("--experiments", nargs="+", required=True,
                      help="name=run_dir 列表,如 A=runs/exp_large_001 B=runs/exp_v2_001")
    p_ab.add_argument("--tests", nargs="+", required=True,
                      help="name=jsonl 列表,如 v1=data/test.jsonl v2=data_v2/test.jsonl")
    p_ab.add_argument("--out", default="runs/ablation_001", help="报告输出目录")
    p_ab.set_defaults(func=cmd_ablation)

    p_cf = sub.add_parser("confusion", help="Phase 10.6:教师强制逐步混淆矩阵")
    p_cf.add_argument("--run", required=True, help="实验目录(需含 config.yaml 与 checkpoints/)")
    p_cf.add_argument("--ckpt", default=None, help="显式 checkpoint(默认 best.pt,回退 last.pt)")
    p_cf.add_argument("--test", required=True, help="测试集 JSONL(如 data_v2/test.jsonl)")
    p_cf.add_argument("--batch-size", type=int, default=128)
    p_cf.add_argument("--threads", type=int, default=16)
    p_cf.add_argument("--limit", type=int, default=None,
                      help="只取前 N 步(冒烟用;正式报告勿设,会因 episode 分组而偏向少数 goal)")
    p_cf.add_argument("--out", default=None, help="报告输出目录(默认 <run>/confusion)")
    p_cf.set_defaults(func=cmd_confusion)

    p_he = sub.add_parser("mine-hard-examples", help="Phase 10.7:从逐步错误挖 hard example")
    p_he.add_argument("--run", required=True, help="学生实验目录(需含 config.yaml 与 checkpoints/)")
    p_he.add_argument("--ckpt", default=None, help="显式 checkpoint(默认 best.pt,回退 last.pt)")
    p_he.add_argument("--test", nargs="+", required=True, help="挖矿用的 JSONL(可多个)")
    p_he.add_argument("--out", required=True, help="输出的 HardExampleStore JSONL")
    p_he.add_argument("--error-types", nargs="+", default=None,
                      help="只保留这些错误类型(如 premature_finish);默认全部")
    p_he.add_argument("--batch-size", type=int, default=128)
    p_he.add_argument("--threads", type=int, default=16)
    p_he.add_argument("--limit", type=int, default=None)
    p_he.set_defaults(func=cmd_hard_examples)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
