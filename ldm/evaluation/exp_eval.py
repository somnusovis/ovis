"""Phase 9 评估驱动(exp_large_001)。

用法(训练完成后):
    python -m ldm.evaluation.exp_eval --run runs/exp_large_001

产出(写入 run 目录):
    eval.json                  全部指标(Test A/B/C、探针、基线、回灌统计)
    predictions.jsonl          Test A 逐步预测
    hard_examples_round1.jsonl 错题(按错误类型分类)
    error_analysis.json        20 正确 + 20 错误抽样分析
    report.md                  实验报告
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from ldm.evaluation.baselines import DatasetRulePolicy, RandomPolicy
from ldm.evaluation.offline import (
    aggregate_steps,
    context_summary,
    evaluate_policy_stepwise,
    evaluate_split,
    sample_steps,
    world_summary,
)
from ldm.evaluation.probes import probe_worlds, read_offset_contexts
from ldm.evaluation.rollout import rollout_eval
from ldm.training.dataset.loader import hard_negative_context, load_hard_negatives, load_split
from ldm.training.hard_examples.store import HardExampleStore
from ldm.training.trainer.bc import build_model


class _TorchPolicy:
    """TorchDecisionModel → rollout 策略适配。"""

    def __init__(self, model):
        self.model = model

    def decide(self, context):
        return self.model.decode_batch([context])[0]


def _model_config(run_dir: Path):
    """优先用 run 目录里的 `config.yaml` 副本构造模型。

    各实验的层数/宽度可能不同,若一律用 `build_model()` 的默认值,
    结构对不上时会按错的结构去 load(或直接 size mismatch)。
    旧 run 没有 config.yaml 副本时回退到默认(与历史行为一致)。
    """
    cfg_path = Path(run_dir) / "config.yaml"
    if not cfg_path.exists():
        return None
    import yaml

    from ldm.model.decision_model import ModelConfig

    return ModelConfig.from_dict(yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["model"])


def _load_model(run_dir: Path):
    ckpt_path = run_dir / "checkpoints" / "best.pt"
    if not ckpt_path.exists():
        ckpt_path = run_dir / "checkpoints" / "last.pt"
    model = build_model(_model_config(run_dir))
    model.load_state_dict(torch.load(ckpt_path, weights_only=False))
    return model, ckpt_path.name


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")


def _read_continuation_split(examples, steps):
    """§13 离线口径:filesystem.read 步骤按"是否为续读"分组统计 offset 正确率。"""
    groups = {"first_read": [0, 0], "continuation": [0, 0]}
    for example, step in zip(examples, steps):
        if step["expected"].get("tool_id") != "filesystem.read":
            continue
        tid = step["expected"].get("target_id")
        is_cont = any((h.get("action") or {}).get("tool_id") == "filesystem.read"
                      and (h.get("action") or {}).get("target_id") == tid
                      and (h.get("observation") or {}).get("success") is True
                      for h in example.context.get("history") or [])
        key = "continuation" if is_cont else "first_read"
        pred_args = step["predicted"].get("arguments") or {}
        ok = pred_args.get("offset") == step["expected"]["arguments"].get("offset")
        groups[key][0] += int(bool(ok))
        groups[key][1] += 1
    return {
        k: {"correct_offset": v[0], "total": v[1],
            "rate": round(v[0] / v[1], 4) if v[1] else None}
        for k, v in groups.items()
    }


def _find_port_owner_breakdown(steps):
    """§12:FIND_PORT_OWNER 的 tool/target/both 统计(教师标签逐步对比)。"""
    sub = [s for s in steps if s["task"] == "FIND_PORT_OWNER"]
    answer_steps = [s for s in sub if s["expected"].get("tool_id") == "process.inspect"]
    def stat(rows):
        n = len(rows)
        if not n:
            return {"n": 0}
        tool_ok = sum(1 for s in rows if s["predicted"].get("tool_id") == s["expected"].get("tool_id")
                      and s["predicted"].get("action_type") == s["expected"].get("action_type"))
        target_ok = sum(1 for s in rows if s["predicted"].get("target_id") == s["expected"].get("target_id"))
        both = sum(1 for s in rows if s["predicted"].get("tool_id") == s["expected"].get("tool_id")
                   and s["predicted"].get("target_id") == s["expected"].get("target_id")
                   and s["predicted"].get("action_type") == s["expected"].get("action_type"))
        return {"n": n, "tool_correct": tool_ok, "target_correct": target_ok, "both_correct": both,
                "tool_rate": round(tool_ok / n, 4), "target_rate": round(target_ok / n, 4),
                "both_rate": round(both / n, 4)}
    return {"all_steps": stat(sub), "inspect_answer_steps": stat(answer_steps)}


def _hard_negative_eval(model, records, limit=3000):
    """Test C:score(correct) 须高于所有 negatives。"""
    if len(records) > limit:
        stride = len(records) / limit
        records = [records[int(i * stride)] for i in range(limit)]
    n = 0
    top1 = 0
    beats = Counter()
    kind_total = Counter()
    examples = []
    for rec in records:
        ctx = hard_negative_context(rec)
        correct = rec["correct_decision"]
        s_correct = model.score_decision(ctx, correct)["total"]
        row_kinds = {}
        all_beat = True
        for neg in rec.get("negatives") or []:
            s_neg = model.score_decision(ctx, neg["decision"])["total"]
            beat = s_correct > s_neg
            all_beat = all_beat and beat
            kind = neg.get("kind", "?")
            row_kinds.setdefault(kind, [0, 0])
            row_kinds[kind][0] += int(beat)
            row_kinds[kind][1] += 1
        n += 1
        top1 += int(all_beat)
        for kind, (b, t) in row_kinds.items():
            beats[kind] += b
            kind_total[kind] += t
        if len(examples) < 5:
            examples.append({
                "episode_id": rec.get("episode_id"), "step": rec.get("step"), "goal": rec.get("goal"),
                "correct": correct, "n_negatives": len(rec.get("negatives") or []),
                "beats_all": bool(all_beat),
            })
    return {
        "records": n,
        "correct_top1_accuracy": round(top1 / max(1, n), 4),
        "per_kind": {k: {"beats": beats[k], "total": kind_total[k],
                         "rate": round(beats[k] / kind_total[k], 4) if kind_total[k] else None}
                     for k in sorted(kind_total)},
        "examples": examples,
    }


def _real_read_offset_probes(examples, limit=3):
    """§13 数据驱动探针:同一 READ_FILE episode 中同文件的首次读(offset 0)
    与续读(offset 前移)两步 —— 状态与训练分布一致,只有读取进度不同。"""
    by_episode: dict[str, list] = {}
    for e in examples:
        meta = e.context.get("_meta") or {}
        if meta.get("task_goal") != "READ_FILE" or e.label.get("tool_id") != "filesystem.read":
            continue
        by_episode.setdefault(meta.get("episode_id", ""), []).append(e)
    probes = []
    for ep_id, steps in by_episode.items():
        steps.sort(key=lambda x: (x.context["_meta"]["step"]))
        if len(steps) < 2:
            continue
        first, second = steps[0], steps[1]
        fa, sa = first.label.get("arguments") or {}, second.label.get("arguments") or {}
        if first.label.get("target_id") != second.label.get("target_id"):
            continue
        if fa.get("offset") != 0 or sa.get("offset") != fa.get("offset", 0) + fa.get("limit", 4096):
            continue
        probes.append({
            "episode_id": ep_id,
            "target_id": first.label.get("target_id"),
            "first": {"step": first.context["_meta"]["step"], "expected_arguments": fa},
            "second": {"step": second.context["_meta"]["step"], "expected_arguments": sa},
            "_examples": (first, second),
        })
        if len(probes) >= limit:
            break
    return probes


def _probe_eval(model, test_examples=None):
    out = {"relational": {}, "args_synthetic": {}, "args_real_data": []}
    for name, (ctx, expected) in probe_worlds().items():
        pred = model.decode_batch([ctx])[0]
        out["relational"][name] = {
            "expected": expected,
            "predicted": pred,
            "tool_correct": pred.get("tool_id") == expected["tool_id"],
            "target_correct": pred.get("target_id") == expected["target_id"],
            "args_correct": (pred.get("arguments") or {}) == (expected["arguments"] or {}),
            "exact": pred == expected,
        }
    for name, (ctx, expected_args) in read_offset_contexts().items():
        pred = model.decode_batch([ctx])[0]
        out["args_synthetic"][name] = {
            "expected_arguments": expected_args,
            "predicted_decision": pred,
            "match": (pred.get("arguments") or {}) == expected_args,
        }
    if test_examples:
        for probe in _real_read_offset_probes(test_examples):
            first, second = probe.pop("_examples")
            p1 = model.decode_batch([first.context])[0]
            p2 = model.decode_batch([second.context])[0]
            probe["first"]["predicted"] = p1
            probe["second"]["predicted"] = p2
            probe["first"]["match"] = (p1.get("arguments") or {}) == probe["first"]["expected_arguments"] \
                and p1.get("tool_id") == "filesystem.read"
            probe["second"]["match"] = (p2.get("arguments") or {}) == probe["second"]["expected_arguments"] \
                and p2.get("tool_id") == "filesystem.read"
            probe["offset_varies_with_context"] = (
                (p1.get("arguments") or {}).get("offset") != (p2.get("arguments") or {}).get("offset")
            ) or (probe["first"]["match"] and probe["second"]["match"])
            out["args_real_data"].append(probe)
    return out


def _hard_examples_round1(steps, run_dir: Path):
    """§15:Test A 错误样本 → HardExampleStore(hard_examples_round1.jsonl)。"""
    store = HardExampleStore(run_dir / "hard_examples_round1.jsonl")
    store.clear()
    type_counter: Counter[str] = Counter()
    per_task: Counter[str] = Counter()
    per_task_total: Counter[str] = Counter()
    per_diff: Counter[str] = Counter()
    per_diff_total: Counter[str] = Counter()
    for s in steps:
        per_task_total[s["task"]] += 1
        per_diff_total[s["difficulty"]] += 1
        if s["exact_ok"] or not s.get("error_type"):
            continue
        etype = s["error_type"]
        type_counter[etype] += 1
        per_task[s["task"]] += 1
        per_diff[s["difficulty"]] += 1
        label = s["expected"]
        context = dict(s.get("_context") or {})
        store.add(
            context=context,
            teacher_decision=label,
            student_decision=s["predicted"],
            error_type=etype,
            scenario_id=f"{s['episode_id']}#step{s['step']}",
        )
    stats = {
        "total_steps": len(steps),
        "wrong_steps": sum(type_counter.values()),
        "error_rate": round(sum(type_counter.values()) / max(1, len(steps)), 4),
        "by_error_type": dict(type_counter),
        "error_rate_by_task": {t: round(per_task[t] / per_task_total[t], 4) for t in sorted(per_task_total)},
        "error_rate_by_difficulty": {d: round(per_diff[d] / per_diff_total[d], 4) for d in sorted(per_diff_total)},
    }
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(prog="exp_eval")
    ap.add_argument("--run", default="runs/exp_large_001")
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--valid", default="data/valid.jsonl")
    ap.add_argument("--unseen", default="data/unseen/test.jsonl")
    ap.add_argument("--hard-negative", default="data/hard_negative.jsonl")
    ap.add_argument("--hn-limit", type=int, default=3000)
    ap.add_argument("--rollout-episodes", type=int, default=150)
    ap.add_argument("--seed", type=int, default=20260919)
    args = ap.parse_args()

    run_dir = Path(args.run)
    torch.set_num_threads(16)
    model, ckpt_name = _load_model(run_dir)
    eval_out: dict = {"checkpoint": ckpt_name}

    # ---- Test A:普通测试集 -------------------------------------------------
    print("[eval] Test A: test.jsonl", flush=True)
    test_examples = load_split(args.test)
    test_result = evaluate_split(model, test_examples)
    eval_out["test_a"] = {
        "metrics": test_result["metrics"],
        "find_port_owner_breakdown": _find_port_owner_breakdown(test_result["steps"]),
        "read_offset": _read_continuation_split(test_examples, test_result["steps"]),
    }
    preds = [{k: s[k] for k in ("episode_id", "step", "task", "difficulty", "role",
                                "expected", "predicted", "action_ok", "target_ok", "args_ok",
                                "exact_ok", "invalid", "error_type")}
             for s in test_result["steps"]]
    _write_jsonl(run_dir / "predictions.jsonl", preds)

    # ---- Test B:全新世界 ----------------------------------------------------
    print("[eval] Test B: unseen world", flush=True)
    unseen_examples = load_split(args.unseen)
    unseen_result = evaluate_split(model, unseen_examples)
    eval_out["test_b_unseen_world"] = {"metrics": unseen_result["metrics"]}

    # ---- 最终模型在 valid 集复测(固定解码器口径) ---------------------------
    print("[eval] valid recheck", flush=True)
    valid_examples = load_split(args.valid)
    eval_out["valid_final"] = {"metrics": evaluate_split(model, valid_examples)["metrics"]}

    # ---- Test C:Hard Negative ----------------------------------------------
    print("[eval] Test C: hard negatives", flush=True)
    hn_records = load_hard_negatives(args.hard_negative)
    eval_out["test_c_hard_negative"] = _hard_negative_eval(model, hn_records, limit=args.hn_limit)

    # ---- 探针(§11 关系泛化 / §13 参数) ------------------------------------
    print("[eval] probes", flush=True)
    eval_out["probes"] = _probe_eval(model, test_examples)

    # ---- Baseline(§14):离线同测试集 --------------------------------------
    print("[eval] baselines offline", flush=True)
    eval_out["baselines_offline"] = {
        "torch_decision_model": test_result["metrics"],
        "rule_policy": evaluate_policy_stepwise(DatasetRulePolicy(), test_examples)["metrics"],
        "random_policy": evaluate_policy_stepwise(RandomPolicy(seed=args.seed), test_examples)["metrics"],
    }

    # ---- Baseline(§14):交互式 rollout -------------------------------------
    print("[eval] rollout baselines (train universe)", flush=True)
    policies = {
        "torch_decision_model": _TorchPolicy(model),
        "rule_policy": DatasetRulePolicy(),
        "random_policy": RandomPolicy(seed=args.seed),
    }
    eval_out["rollout_train_universe"] = {
        name: rollout_eval(policy, args.rollout_episodes, "train", args.seed) for name, policy in policies.items()
    }
    print("[eval] rollout baselines (test universe)", flush=True)
    eval_out["rollout_test_universe"] = {
        name: rollout_eval(policy, args.rollout_episodes, "test", args.seed + 1) for name, policy in policies.items()
    }

    # ---- Hard Example 回灌(§15) -------------------------------------------
    print("[eval] hard examples round1", flush=True)
    # store.add 需要 context;evaluate_split 的 steps 未携带,重建映射
    context_by_step = {}
    for example, s in zip(test_examples, test_result["steps"]):
        context_by_step[(s["episode_id"], s["step"])] = example.context
    for s in test_result["steps"]:
        s["_context"] = context_by_step.get((s["episode_id"], s["step"]), {})
    eval_out["hard_examples_round1"] = _hard_examples_round1(test_result["steps"], run_dir)

    # ---- 误差分析(§16) -----------------------------------------------------
    analysis = sample_steps(test_result["steps"], n_correct=20, n_wrong=20, seed=args.seed)
    with open(run_dir / "error_analysis.json", "w", encoding="utf-8") as fh:
        json.dump(analysis, fh, ensure_ascii=False, indent=2)

    with open(run_dir / "eval.json", "w", encoding="utf-8") as fh:
        json.dump(eval_out, fh, ensure_ascii=False, indent=2)
    print("[eval] done -> eval.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
