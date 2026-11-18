"""Experience Layer — 条件注入器(Phase 11)。

**为什么需要它**:`compile_all(experiences)` 会把所有经验合并成一个偏置,
无条件注入到每一步 —— 那就等于**废掉了 `when` 门控**。而 `when` 正是这层的核心机制:
经验只在"结构前提成立"时生效。

早先的 `exp_experience_ab.py` 就犯了这个错:全局注入,导致 RANDOM 腿连
FIND_CONFIG 都被带偏(40→33)。本模块把注入改成**逐 context 检索后条件生效**。

用法:
    inj = Injector(experiences, strength=6.0)
    rollout_with_trace(policy, episode, bias=inj.bias_for)   # 传可调用对象
"""

from __future__ import annotations

import dataclasses
from typing import Any

from ldm.experience.compile import BiasPair, compile_all
from ldm.experience.retriever import Retriever
from ldm.experience.schema import Experience


class Injector:
    """按 context 检索经验 → 编译偏置。无命中则返回 None(等价于 OFF)。"""

    def __init__(
        self,
        experiences: list[Experience],
        strength: float = 1.0,
        shuffle_targets: bool = False,
        goal_fallback: bool = False,
    ):
        self.retriever = Retriever(experiences)
        self.strength = float(strength)
        self.shuffle_targets = bool(shuffle_targets)
        self.goal_fallback = goal_fallback
        self.hits = 0
        self.calls = 0

    def __len__(self) -> int:
        return len(self.retriever)

    def bias_for(self, context: dict[str, Any]) -> BiasPair | None:
        """可调用对象,直接交给 `rollout_with_trace(bias=...)`。"""
        self.calls += 1
        hits = self.retriever.retrieve(context, goal_fallback=self.goal_fallback)
        if not hits:
            return None
        self.hits += 1
        bias = compile_all(hits, strength=self.strength)
        if self.shuffle_targets:
            bias = dataclasses.replace(bias, shuffle_targets=True)
        return None if bias.is_empty() else bias

    def stats(self) -> dict[str, Any]:
        return {"calls": self.calls, "hits": self.hits,
                "hit_rate": round(self.hits / self.calls, 4) if self.calls else 0.0,
                "n_experiences": len(self.retriever)}
