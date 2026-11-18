"""离线逐步评估:把模型/基线在数据集 split 上与教师标签逐步对比。

产出:
- 全局与分层(task/difficulty/train_role)指标:action/target/argument/
  exact_decision 准确率、invalid_action_rate;
- 每步预测记录(predictions.jsonl 用);
- 错误分类(wrong_tool/wrong_target/wrong_argument/premature_finish/
  unnecessary_call/failure_recovery),供 HardExampleStore 回灌与误差分析。
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any

from ldm.training.dataset.dataset import DatasetExample
from ldm.training.trainer.bc import decision_metrics

ERROR_WRONG_TOOL = "wrong_tool"
ERROR_WRONG_TARGET = "wrong_target"
ERROR_WRONG_ARGS = "wrong_argument"
ERROR_PREMATURE_FINISH = "premature_finish"
ERROR_UNNECESSARY_CALL = "unnecessary_call"
ERROR_FAILURE_RECOVERY = "failure_recovery"


def classify_error(pred: dict[str, Any], label: dict[str, Any], role: str = "") -> str | None:
    """错误类型:与教师标签逐步对比后归类(完全一致返回 None)。"""
    exact = (
        pred.get("action_type") == label.get("action_type")
        and pred.get("tool_id") == label.get("tool_id")
        and pred.get("target_id") == label.get("target_id")
        and (pred.get("arguments") or {}) == (label.get("arguments") or {})
    )
    if exact:
        return None
    pred_finish = pred.get("action_type") == "finish"
    label_finish = label.get("action_type") == "finish"
    if pred_finish and label_finish:
        return None
    if pred_finish and not label_finish:
        return ERROR_PREMATURE_FINISH
    if label_finish and not pred_finish:
        return ERROR_UNNECESSARY_CALL
    if pred.get("tool_id") != label.get("tool_id"):
        return ERROR_FAILURE_RECOVERY if role == "error_recovery" else ERROR_WRONG_TOOL
    if pred.get("target_id") != label.get("target_id"):
        return ERROR_FAILURE_RECOVERY if role == "error_recovery" else ERROR_WRONG_TARGET
    if (pred.get("arguments") or {}) != (label.get("arguments") or {}):
        return ERROR_FAILURE_RECOVERY if role == "error_recovery" else ERROR_WRONG_ARGS
    return "other"


def _meta(example: DatasetExample) -> dict[str, Any]:
    return (example.context.get("_meta") or {})


def evaluate_split(
    model: Any,
    examples: list[DatasetExample],
    batch_size: int = 128,
) -> dict[str, Any]:
    """模型批量解码 → 逐步对比。返回 {"metrics", "steps"}。"""
    steps: list[dict[str, Any]] = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        preds = model.decode_batch([e.context for e in chunk])
        for pred, example in zip(preds, chunk):
            meta = _meta(example)
            m = decision_metrics(pred, example.label, example.context)
            steps.append({
                "episode_id": meta.get("episode_id", example.scenario_id),
                "step": meta.get("step", 0),
                "task": meta.get("task_goal", ""),
                "difficulty": meta.get("difficulty", ""),
                "role": meta.get("train_role", ""),
                "expected": example.label,
                "predicted": pred,
                "world_summary": world_summary(example.context),
                "context_summary": context_summary(example.context),
                **m,
                "error_type": classify_error(pred, example.label, meta.get("train_role", "")),
            })
    return {"metrics": aggregate_steps(steps), "steps": steps}


def evaluate_policy_stepwise(policy: Any, examples: list[DatasetExample]) -> dict[str, Any]:
    """基线策略(逐样本 decide)→ 与 evaluate_split 同口径。"""
    steps: list[dict[str, Any]] = []
    for example in examples:
        pred = policy.decide(example.context)
        if hasattr(pred, "model_dump"):
            pred = pred.model_dump(mode="json")
        meta = _meta(example)
        m = decision_metrics(pred, example.label, example.context)
        steps.append({
            "episode_id": meta.get("episode_id", example.scenario_id),
            "step": meta.get("step", 0),
            "task": meta.get("task_goal", ""),
            "difficulty": meta.get("difficulty", ""),
            "role": meta.get("train_role", ""),
            "expected": example.label,
            "predicted": pred,
            "world_summary": world_summary(example.context),
            "context_summary": context_summary(example.context),
            **m,
            "error_type": classify_error(pred, example.label, meta.get("train_role", "")),
        })
    return {"metrics": aggregate_steps(steps), "steps": steps}


def aggregate_steps(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """全局 + 分层指标。"""

    def agg(subset: list[dict[str, Any]]) -> dict[str, float]:
        n = len(subset)
        if n == 0:
            return {}
        r = lambda k: round(sum(int(s[k]) for s in subset) / n, 4)  # noqa: E731
        return {
            "steps": n,
            "action_accuracy": r("action_ok"),
            "target_accuracy": r("target_ok"),
            "argument_accuracy": r("args_ok"),
            "exact_decision_accuracy": r("exact_ok"),
            "invalid_action_rate": r("invalid"),
        }

    by_task: dict[str, dict] = defaultdict(list)
    by_difficulty: dict[str, dict] = defaultdict(list)
    by_role: dict[str, dict] = defaultdict(list)
    errors: Counter[str] = Counter()
    for s in steps:
        by_task[s["task"]].append(s)
        by_difficulty[s["difficulty"]].append(s)
        by_role[s["role"]].append(s)
        if s.get("error_type"):
            errors[s["error_type"]] += 1
    return {
        "overall": agg(steps),
        "by_task": {k: agg(v) for k, v in sorted(by_task.items())},
        "by_difficulty": {k: agg(v) for k, v in sorted(by_difficulty.items())},
        "by_role": {k: agg(v) for k, v in sorted(by_role.items())},
        "error_counts": dict(errors),
        "error_rate": round(sum(errors.values()) / max(1, len(steps)), 4),
    }


def sample_steps(steps: list[dict[str, Any]], n_correct: int, n_wrong: int, seed: int = 7) -> list[dict[str, Any]]:
    """误差分析抽样:正确/错误各抽 n 条(结构化字段,不含隐式推理)。"""
    rng = random.Random(seed)
    correct = [s for s in steps if s["exact_ok"]]
    wrong = [s for s in steps if not s["exact_ok"]]
    picked = rng.sample(correct, min(n_correct, len(correct))) + rng.sample(wrong, min(n_wrong, len(wrong)))
    out = []
    for s in picked:
        out.append({
            "episode_id": s["episode_id"],
            "step": s["step"],
            "task": s["task"],
            "difficulty": s["difficulty"],
            "world_summary": s.get("world_summary", ""),
            "context_summary": s.get("context_summary", ""),
            "expected_decision": s["expected"],
            "predicted_decision": s["predicted"],
            "error_type": s.get("error_type"),
            "exact_ok": s["exact_ok"],
        })
    return out


def world_summary(context: dict[str, Any]) -> str:
    """世界摘要:主机名 + 实体类型计数(结构化,不含隐藏事实)。"""
    entities = (context.get("state") or {}).get("entities") or []
    types: Counter[str] = Counter(e.get("type", "?") for e in entities)
    host = ""
    for e in entities:
        if e.get("type") == "machine":
            host = str((e.get("attributes") or {}).get("hostname", ""))
    return f"host={host}; entities=" + ",".join(f"{t}:{n}" for t, n in sorted(types.items()))


def context_summary(context: dict[str, Any]) -> str:
    """上下文摘要:任务参数 + 历史工具序列。"""
    task = context.get("task") or {}
    hist = context.get("history") or []
    tools = [((h.get("action") or h.get("decision") or {}).get("tool_id") or "finish")
             + ("" if ((h.get("action") or h.get("decision") or {}).get("action_type") == "tool_call") else "(finish)")
             for h in hist]
    return f"task={task.get('goal')}; params={task.get('parameters')}; history={tools}"
