"""Teacher Agreement(Phase 10 §十五):量化两个教师在相同 DecisionContext 上的一致程度。

用途:LLM Teacher 接入后,先不直接用它造标签,而是测量它与 Rule Teacher
(以及后续与已训练学生模型)的一致性 —— 一致性高才说明 LLM 示范可信,
可批量入训练集;不一致的样本标记为"待复核",进入人工审核队列
(与 `EnsembleTeacher.last_disagreement` 同一思路)。

输出指标(逐字段):
    action_agreement / tool_agreement / target_agreement / args_agreement / exact_agreement
以及不一致样本的抽样(便于人工看分歧点)。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from ldm.core.schemas.decision import Decision
from ldm.evaluation.decision_canonical import summarize_steps


def _as_decision(d: Any) -> dict[str, Any]:
    if isinstance(d, Decision):
        return d.model_dump()
    if isinstance(d, dict):
        return d
    raise TypeError(f"unsupported decision type: {type(d)}")


def classify_disagreement(a: dict[str, Any], b: dict[str, Any]) -> str:
    """给一次不一致**归因**,区分"工具选错"与"参数/目标约定不一致"。

    动机:严格逐字段比较会把"同一工具、只是参数写法不同"也算成分歧,从而低估
    教师可用性。实测(2026-09-20,StepFun step-5-preview)发现 LLM 常把任务参数
    冗余复述进 arguments(如 FIND_PORT_OWNER 时带 port=4000)、或把 target_id 指向
    machine 实体,而 ground-truth 教师在首步留空 —— 这类"分歧"不需要换教师,
    只需要统一约定。归因后才能决定:是修提示词/约定,还是换教师。
    """
    a, b = _as_decision(a), _as_decision(b)
    if a.get("action_type") != b.get("action_type"):
        return "action_mismatch"
    # 注意:action_type 都是 finish 时,`compare_decisions` 仍会比较 target/args
    # (两者通常为 null/{},但也可能带值),因此**不能**直接归为 other —— 否则会把
    # "完全一致"的 finish 步误计入分歧,导致 none 计数与 exact_agreement 对不上。
    if a.get("action_type") == "finish":
        target_ok = (a.get("target_id") or None) == (b.get("target_id") or None)
        args_ok = (a.get("arguments") or {}) == (b.get("arguments") or {})
        if target_ok and args_ok:
            return "none"
        return "finish_field_mismatch"
    if a.get("tool_id") != b.get("tool_id"):
        return "tool_mismatch"
    target_ok = (a.get("target_id") or None) == (b.get("target_id") or None)
    args_ok = (a.get("arguments") or {}) == (b.get("arguments") or {})
    if target_ok and args_ok:
        return "none"
    if not target_ok and not args_ok:
        return "target_and_args"
    return "target_only" if not target_ok else "args_only"


def compare_decisions(a: dict[str, Any], b: dict[str, Any]) -> dict[str, bool]:
    """逐字段一致判定。"""
    a, b = _as_decision(a), _as_decision(b)
    return {
        "action_ok": a.get("action_type") == b.get("action_type"),
        "tool_ok": (a.get("tool_id") if a.get("action_type") == "tool_call" else None)
        == (b.get("tool_id") if b.get("action_type") == "tool_call" else None),
        "target_ok": (a.get("target_id") or None) == (b.get("target_id") or None),
        "args_ok": (a.get("arguments") or {}) == (b.get("arguments") or {}),
        "exact_ok": (a.get("action_type") == b.get("action_type")
                     and (a.get("tool_id") if a.get("action_type") == "tool_call" else None)
                     == (b.get("tool_id") if b.get("action_type") == "tool_call" else None)
                     and (a.get("target_id") or None) == (b.get("target_id") or None)
                     and (a.get("arguments") or {}) == (b.get("arguments") or {})),
    }


def run_teacher_agreement(
    teacher_a,
    teacher_b,
    examples: Iterable[Any],
    limit: int = 200,
    sample_disagreements: int = 20,
    per_task: bool = True,
    reference_from_label: bool = False,
    record_steps: bool = True,
) -> dict[str, Any]:
    """在 examples(带 .context 的 DatasetExample 或裸 context dict)上跑两个教师。

    返回一致性汇总 + 不一致样本抽样;若教师暴露 `last_degraded`,同时统计降级率。

    reference_from_label=True 时,**基准 A 直接取样本自带的 label**(即产出该数据集的
    可信教师的原始决策),而不是调用 teacher_a。理由:`ldm` 自带的 RuleTeacher 包装的是
    demo 级 RuleBasedModel,只覆盖 9 个 goal 中的 3 个(READ_FILE/FIND_FILE/LIST_DIRECTORY),
    对 FIND_PROCESS_PORT、TRACE_PROCESS 等一律返回 finish/unknown_goal —— 用它当基准会把
    "基准教师不会做这个任务"误报成"两个教师不一致"。而数据集 label 来自 dataset_generator
    的 ground-truth 教师,覆盖全部 goal,才是有意义的参照。
    """
    counts = {"action": 0, "tool": 0, "target": 0, "args": 0, "exact": 0, "total": 0}
    # 排除降级步的同一组计数:降级步的"LLM 决策"其实是 fallback(规则教师)的决策,
    # 把它算进一致性会把"LLM 调用失败"和"LLM 真分歧"混成一个数。
    clean = {"exact": 0, "total": 0}
    by_task: dict[str, dict[str, int]] = {}
    disagreements: list[dict[str, Any]] = []
    # 分歧归因计数(仅统计**非降级**步,降级步的分歧来自 fallback 教师,归因无意义)
    kinds: dict[str, int] = {}
    steps: list[dict[str, Any]] = []
    # 三层一致性(Phase 10.5 Teacher Alignment)的输入:始终累积,与 record_steps 无关。
    # 理由:即便调用方不要逐步明细,也应在同一次运行里拿到 exact/semantic/wrong 三层判定。
    pairs: list[dict[str, Any]] = []
    degraded = 0
    used = 0

    for ex in examples:
        if used >= limit:
            break
        context = ex.context if hasattr(ex, "context") else ex
        goal = str((context.get("task") or {}).get("goal", ""))
        if reference_from_label:
            label = getattr(ex, "label", None)
            if label is None:
                continue
            da = label
        else:
            da = teacher_a.decide(context)
        db = teacher_b.decide(context)
        degraded_here = bool(getattr(teacher_b, "last_degraded", False))
        if degraded_here:
            degraded += 1
        cmp = compare_decisions(da, db)
        da_d, db_d = _as_decision(da), _as_decision(db)
        pairs.append({"goal": goal, "degraded": degraded_here, "a": da_d, "b": db_d})
        used += 1
        counts["total"] += 1
        for key, field in (("action", "action_ok"), ("tool", "tool_ok"),
                           ("target", "target_ok"), ("args", "args_ok"), ("exact", "exact_ok")):
            counts[key] += int(cmp[field])
        if not degraded_here:
            clean["total"] += 1
            clean["exact"] += int(cmp["exact_ok"])
            kind = classify_disagreement(da, db)
            kinds[kind] = kinds.get(kind, 0) + 1
        if record_steps:
            # 逐步留存决策对:便于日后**离线重算归因**(不必再花 LLM 额度)
            steps.append({
                "episode_id": str(getattr(ex, "scenario_id", "")),
                "goal": goal,
                "degraded": degraded_here,
                "exact_ok": bool(cmp["exact_ok"]),
                "kind": classify_disagreement(da, db) if not degraded_here else "degraded",
                "a": _as_decision(da),
                "b": _as_decision(db),
            })
        if per_task:
            slot = by_task.setdefault(goal, {"total": 0, "exact": 0, "clean_total": 0, "clean_exact": 0})
            slot["total"] += 1
            slot["exact"] += int(cmp["exact_ok"])
            if not degraded_here:
                slot["clean_total"] += 1
                slot["clean_exact"] += int(cmp["exact_ok"])
        if not cmp["exact_ok"] and len(disagreements) < sample_disagreements:
            disagreements.append({
                "goal": goal,
                "a": _as_decision(da),
                "b": _as_decision(db),
                "degraded": degraded_here,
                "fields": cmp,
            })

    def ratio(k: str) -> float | None:
        return round(counts[k] / counts["total"], 4) if counts["total"] else None

    return {
        "total": counts["total"],
        "reference": "dataset_label" if reference_from_label else "teacher_a",
        "action_agreement": ratio("action"),
        "tool_agreement": ratio("tool"),
        "target_agreement": ratio("target"),
        "args_agreement": ratio("args"),
        "exact_agreement": ratio("exact"),
        "llm_degraded_steps": degraded,
        "llm_degraded_rate": round(degraded / counts["total"], 4) if counts["total"] else None,
        # 排除降级步的口径:这才是"LLM 真实决策"与基准的一致性(降级步不算 LLM 的决策)
        "non_degraded_total": clean["total"],
        "exact_agreement_non_degraded": (round(clean["exact"] / clean["total"], 4)
                                         if clean["total"] else None),
        # 非降级步的分歧归因:tool_mismatch=真选错工具;args_only/target_only/target_and_args
        # =同一工具但参数/目标写法不一致(约定问题,不必换教师);none=无分歧
        "disagreement_kinds_non_degraded": dict(sorted(kinds.items())),
        # Phase 10.5:三层一致性(exact / semantic / wrong)+ 契约违规统计。
        # 与 `exact_agreement_non_degraded` 的口径一致(仅非降级步),但把"形式差异"与
        # "会被契约拒绝的非法决策"分开 —— 后者在本环境等于执行失败,不能算可接受。
        "alignment": summarize_steps(pairs),
        "steps": steps,
        "per_task_exact": {t: {"total": v["total"], "exact_rate": round(v["exact"] / v["total"], 4),
                               "non_degraded_total": v["clean_total"],
                               "exact_rate_non_degraded": (round(v["clean_exact"] / v["clean_total"], 4)
                                                           if v["clean_total"] else None)}
                           for t, v in sorted(by_task.items())},
        "disagreement_samples": disagreements,
    }


def recompute_alignment(report: dict[str, Any]) -> dict[str, Any]:
    """对已有 §十五 报告的 `steps` **离线重算**三层一致性。

    动机:LLM 教师调用要花额度且结果已落盘(`steps` 里存了每步 a/b 决策)。
    判定规则(工具契约)更新后,应能原地重算指标,而不是再跑一遍教师。
    """
    steps = report.get("steps") or []
    if not steps:
        raise ValueError("report 里没有 steps;需以 record_steps=True 重跑 teacher-agreement")
    out = dict(report)
    out["alignment"] = summarize_steps(steps)
    return out


def write_agreement_report(result: dict[str, Any], path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
