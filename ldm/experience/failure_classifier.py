"""Experience Layer — 失败分类闸门(Phase 11 §4)。

**这是整个 Experience Layer 的生死点**:只有"真实策略失败"才配进 Memory。
把"没走 synthetic GT 内部规程"当成失败,会让经验层学到
"必须遍历 decoy"这类**只在合成集成立的任意约定**,搬到真实机器必然失效。

## 判据(可实测,非估计)

对一个失败 episode,按优先级:

1. `LABEL_AMBIGUITY` —— GT 没给出可判定的答案目标(`gt_answer` 无 target)。
   无从判断对错 → 只进 candidate,不入 Memory。

2. `SYNTHETIC_PROTOCOL_MISMATCH` —— **答案实体曾出现在模型自己的输入里**
   (`state.entities`,即 `seen_entity_ids`)。模型已经拿到了信息,缺的只是
   GT 额外要求的 `confirm`/`answer` 动作。这是 **synthetic evaluation protocol**,
   不是可迁移策略 → **排除**。

   这正是用户裁定的 `dead_end_inspect` 情形:owner 能从 `network.sockets`
   观测直接读出(GT 链里那一步的 note 就是 `discover`),GT 仍要求逐个
   `inspect` 候选(note=`dead_end`)。

3. `TOOL_FAILURE` —— 答案从未出现,且轨迹里有工具级失败(`success=False`,
   含注入的 fault)。失败与故障恢复纠缠 → **单独统计,不挖**。

4. `REAL_FAILURE` —— 答案从未出现,且无工具失败。模型的**搜索/选择策略**
   本身失败 → **可迁移,进 Memory**。

> ⚠️ 边界(不夸大):第 2 条是 counterfactual 的**结构化代理**,不是重放仿真。
> 它回答的是"模型当时是否已持有答案信息",等价于"若放宽 GT 的确认规程,
> 该轨迹是否成立"。但"持有信息却没认出来"这种**识别能力缺口**会被归到第 2 类
> 而排除掉 —— 这是保守方向的误判(宁可漏挖,不可挖错),已在报告中标注。
"""

from __future__ import annotations

from typing import Any, Literal

ExperienceType = Literal[
    "REAL_FAILURE",
    "SYNTHETIC_PROTOCOL_MISMATCH",
    "TOOL_FAILURE",
    "LABEL_AMBIGUITY",
]

# GT 链里属于"证据"的 note(与 rollout.gt_evidence 一致)
EVIDENCE_NOTES = ("answer", "confirm")


def _answer_targets(record: dict[str, Any]) -> list[str]:
    """GT 答案涉及的目标实体 id(兼容 target / targets 两种写法)。"""
    ans = record.get("gt_answer") or {}
    out: list[str] = []
    if ans.get("target"):
        out.append(str(ans["target"]))
    for t in ans.get("targets") or []:
        if t and str(t) not in out:
            out.append(str(t))
    return out


def _missing_evidence(record: dict[str, Any]) -> list[list[str | None]]:
    """哪些证据步没被成功覆盖。"""
    steps = record.get("steps") or []
    missing: list[list[str | None]] = []
    for tool_id, target_id in (record.get("evidence") or []):
        ok = False
        for rec in steps:
            dec, obs = rec.get("decision") or {}, rec.get("observation") or {}
            if dec.get("tool_id") != tool_id or not obs.get("success"):
                continue
            if target_id is not None and dec.get("target_id") != target_id:
                continue
            ok = True
            break
        if not ok:
            missing.append([tool_id, target_id])
    return missing


def classify_failure(record: dict[str, Any]) -> dict[str, Any]:
    """单条失败轨迹 → 分类结果。"""
    seen = set(record.get("seen_entity_ids") or [])
    targets = _answer_targets(record)
    answer_seen = bool(targets) and any(t in seen for t in targets)

    had_tool_error = any(
        not (rec.get("observation") or {}).get("success")
        for rec in (record.get("steps") or [])
    )
    missing = _missing_evidence(record)

    if not targets:
        etype: ExperienceType = "LABEL_AMBIGUITY"
        reason = "gt_answer_has_no_target"
        portable = False
    elif answer_seen:
        etype = "SYNTHETIC_PROTOCOL_MISMATCH"
        reason = "answer_entity_already_visible_in_model_input"
        portable = False
    elif had_tool_error:
        etype = "TOOL_FAILURE"
        reason = "tool_error_on_path_answer_never_seen"
        portable = False
    else:
        etype = "REAL_FAILURE"
        reason = "search_strategy_failed_answer_never_seen"
        portable = True

    return {
        "episode_id": record.get("episode_id"),
        "goal": record.get("goal"),
        "difficulty": record.get("difficulty"),
        "type": etype,
        "reason": reason,
        "portable": portable,
        "answer_seen": answer_seen,
        "answer_targets": targets,
        "had_tool_error": had_tool_error,
        "missing_evidence": missing,
        "stop_reason": record.get("stop_reason"),
        "n_steps": len(record.get("steps") or []),
        "parameters": record.get("parameters") or {},
    }


def classify_all(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [classify_failure(r) for r in records]


def summarize(classified: list[dict[str, Any]]) -> dict[str, Any]:
    """分类计数 + 按 goal 的分布(供报告)。"""
    by_type: dict[str, int] = {}
    by_goal: dict[str, dict[str, int]] = {}
    for c in classified:
        by_type[c["type"]] = by_type.get(c["type"], 0) + 1
        g = by_goal.setdefault(str(c["goal"]), {})
        g[c["type"]] = g.get(c["type"], 0) + 1
    return {"total": len(classified), "by_type": by_type, "by_goal": by_goal}


def protocol_notes(gt_chain: list[dict[str, Any]]) -> list[str]:
    """GT 链里**非证据**的 note(诊断用):这些是规程/导航步,不是答案。

    注意 `dead_end` 会出现在这里 —— 生成器自己把 decoy 显式标成了 dead_end。
    """
    return [str(s.get("note")) for s in gt_chain if s.get("note") not in (*EVIDENCE_NOTES, "finish")]
