"""Experience Layer — 检索(Phase 11)。

检索 = **精确结构匹配**,不做语义相似度、不引入 LLM:
`canonical_key() = goal + when 的结构签名`。

理由:语义检索会引入不可复现的外部依赖,且与 LDM"结构化决策"的定位冲突。
结构匹配的代价是召回窄 —— 这是刻意的取舍:宁可不命中,不可命中错的策略。
"""

from __future__ import annotations

from typing import Any

from ldm.experience.schema import Experience


class Retriever:
    """按 `canonical_key` 建索引,`retrieve(context)` 返回命中的经验。"""

    def __init__(self, experiences: list[Experience] | None = None):
        self._index: dict[str, list[Experience]] = {}
        self.experiences: list[Experience] = []
        for e in experiences or []:
            self.add(e)

    def add(self, exp: Experience) -> None:
        self._index.setdefault(exp.canonical_key(), []).append(exp)
        self.experiences.append(exp)

    def __len__(self) -> int:
        return len(self.experiences)

    def retrieve(self, context: dict[str, Any], goal_fallback: bool = False) -> list[Experience]:
        """返回命中经验。

        `goal_fallback=True` 时,若结构签名未命中,退化为"同 goal 的候选"
        (再逐条用 `matches()` 复核)。默认关闭 —— 保守优先。
        """
        goal = str((context.get("task") or {}).get("goal") or "")
        hits: list[Experience] = []
        for exp in self.experiences:
            if exp.goal != goal:
                continue
            if exp.matches(context):
                hits.append(exp)

        if hits or not goal_fallback:
            return hits
        # 退化:同 goal 但签名不同的,仍用 matches() 复核(它已含 goal 检查)
        return [e for e in self.experiences if e.goal == goal and e.matches(context)]

    def keys(self) -> list[str]:
        return sorted(self._index.keys())
