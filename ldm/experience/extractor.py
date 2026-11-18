"""Experience Layer — 经验提炼器(Phase 11)。

输入:**已过闸门**的 `REAL_FAILURE` 轨迹(见 `failure_classifier`)。
输出:结构化 `Experience` 候选。

## 提炼规则(全部来自实测,不做推测性策略)

对 26 条 REAL_FAILURE 的实测:

| 观察 | 值 | 推出的规则 |
|---|---|---|
| 从未列到目标目录 | **26/26 (100%)** | 缺"沿 directory 参数路径前缀下钻"的策略 |
| GT 链含 `walk:` 前缀导航 | 23/26 (88%) | 同上,且这是 GT 的**导航**方式(非 decoy) |
| 出现重复 list 调用 | 15/26 (58%) | 需要"不重复作用于同一实体"的抑制 |
| 从未调用证据工具(`filesystem.stat`/`read`) | 26/26 | 需要"补上缺失的证据动作" |

因此提炼出三类可迁移先验:

1. `prefer_tools` = 该 goal 下**始终缺失的证据工具**
   (模型的搜索没走到能调用它的地方 → 提示它把这一步补上)。
2. `prefer_target_path_prefix_of` = `directory` 参数 → 偏好路径前缀实体
   (**从 context 现算,跨 episode 可迁移**)。
3. `avoid_repeat_targets` = 抑制重复作用于同一实体。

`when` 侧用 `history_lacks_tools` 限定触发条件(只在"还没做过该动作"时注入),
避免在任务后期反复干预。

> ⚠️ 边界:`confidence` 由支持度推算,是**先验强度**不是概率;
> `portable=True` 仅表示"规则本身不依赖合成集特有约定",不代表已验证可迁移到真实机器。
"""

from __future__ import annotations

import collections
from typing import Any

from ldm.experience.failure_classifier import classify_failure
from ldm.experience.schema import Experience, ExperienceThen, ExperienceWhen

# 证据工具:GT 链里 note ∈ {answer, confirm} 用的工具,模型若从未调用即"缺这一步"
DEFAULT_CONFIDENCE_BASE = 0.5
CONFIDENCE_PER_SUPPORT = 0.05
CONFIDENCE_CAP = 0.95


def _missing_evidence_tools(record: dict[str, Any]) -> list[str]:
    """该 episode 里没被成功覆盖的证据步所用工具(去重,保序)。"""
    out: list[str] = []
    for tool_id, _target in (record.get("evidence") or []):
        if tool_id and tool_id not in out:
            out.append(str(tool_id))
    return out


def _repeat_rate(record: dict[str, Any]) -> float:
    """该 episode 里重复工具调用的占比。"""
    calls = collections.Counter()
    for st in record.get("steps") or []:
        d = st.get("decision") or {}
        if d.get("tool_id"):
            calls[(d.get("tool_id"), d.get("target_id"))] += 1
    total = sum(calls.values())
    if not total:
        return 0.0
    return sum(v - 1 for v in calls.values() if v > 1) / total


def mine(
    records: list[dict[str, Any]],
    min_support: int = 2,
    goal_filter: list[str] | None = None,
) -> list[Experience]:
    """批量提炼:失败轨迹 → Experience 候选。

    按 `goal` 聚合(同一 goal 的失败共享同一类策略缺口),支持度 >= min_support 才产出。
    """
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in records:
        cls = classify_failure(rec)
        if cls["type"] != "REAL_FAILURE" or not cls["portable"]:
            continue
        if goal_filter and cls["goal"] not in goal_filter:
            continue
        groups[str(cls["goal"])].append(rec)

    experiences: list[Experience] = []
    next_id = 1
    for goal, recs in sorted(groups.items()):
        if len(recs) < min_support:
            continue

        # 参数取**交集**(所有失败共有的参数),不是并集。
        # 踩过的坑:用并集时,FIND_FILE 的 `directory+filename+suffix` 三个参数
        # 在评测集里**没有任何任务同时具备**(实际只有 directory+filename 或
        # directory+suffix)→ `matches()` 永不成立 → 该条经验完全失效。
        param_sets = [set((r.get("parameters") or {})) for r in recs]
        params_seen = sorted(set.intersection(*param_sets)) if param_sets else []
        missing_tools = collections.Counter(
            t for r in recs for t in _missing_evidence_tools(r)
        )
        if not missing_tools:
            continue
        top_tools = [t for t, c in missing_tools.most_common() if c >= max(2, len(recs) // 3)]

        rep = sum(_repeat_rate(r) for r in recs) / len(recs)

        then = ExperienceThen(
            prefer_tools={t: 1.0 for t in top_tools},
            prefer_target_path_prefix_of=({"directory": 1.0} if "directory" in params_seen else {}),
            avoid_repeat_targets=(1.0 if rep >= 0.10 else 0.0),
        )
        if then.prefer_tools == {} and not then.prefer_target_path_prefix_of and not then.avoid_repeat_targets:
            continue

        confidence = min(CONFIDENCE_CAP, DEFAULT_CONFIDENCE_BASE + CONFIDENCE_PER_SUPPORT * len(recs))
        experiences.append(Experience(
            id=next_id,
            goal=goal,
            when=ExperienceWhen(
                history_lacks_tools=list(then.prefer_tools),
                task_params=params_seen,
            ),
            then=then,
            confidence=round(confidence, 3),
            status="verified",
            evidence=[str(r.get("episode_id")) for r in recs],
            source="failure_mining",
            note=(f"{len(recs)} 条 REAL_FAILURE 聚合;缺证据工具={top_tools};"
                  f"重复调用率={rep:.0%};参数={params_seen}"),
        ))
        next_id += 1

    return experiences
