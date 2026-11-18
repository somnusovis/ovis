"""Experience → logits 偏置的编译(Phase 11 §3)。

纯函数,不依赖 torch。产出加到 `TorchDecisionModel.decode_batch` 的两个注入点:

- `action_bias`   → 加在 action logits(索引 0 = finish,其后按 tools 顺序)
- `target_bias_for(context, entities)` → 逐实体偏置,加在 target logits 上

**关键**:target 偏置不能是静态字典 —— 实测发现主导失败模式是"目录导航错误"
(26/26 从未列到目标目录),而正确策略是"沿 `directory` 参数的路径前缀逐级下钻"。
这必须**从 context 现算**(依赖 task 参数与实体 path 属性),否则无法跨 episode 迁移。

因此 `BiasPair.target_bias_for()` 是一个**规则求值器**,不是查表。
权重全程冻结,偏置纯后处理 → 不需要重训。
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Any

from ldm.experience.schema import Experience


@dataclass
class BiasPair:
    """一次注入的偏置规则集合。"""

    action_bias: dict[str, float] = field(default_factory=dict)
    """tool_id → Δlogit。特殊键 "finish" 表示 finish 动作。"""

    target_type_bias: dict[str, float] = field(default_factory=dict)
    """实体 type → Δlogit。"""

    target_path_prefix_of: dict[str, float] = field(default_factory=dict)
    """任务参数名 → Δlogit(实体 path 是该参数值的路径前缀时)。"""

    avoid_repeat_targets: float = 0.0
    """已在 history 中被作用过的实体 → −Δlogit。"""

    shuffle_targets: bool = False
    """**RANDOM 对照腿专用**:把求值出的逐实体偏置打乱后注入。

    保留**完全相同的幅度分布**,只随机化"落到哪个实体上"。
    用于排除"任何扰动都能提分"—— 例如压掉 finish 本身就缓解 premature_finish,
    与经验内容无关。判定必须 `ON > OFF` **且** `ON > RANDOM`。
    """

    def is_empty(self) -> bool:
        return (not self.action_bias and not self.target_type_bias
                and not self.target_path_prefix_of and not self.avoid_repeat_targets)

    def merged_with(self, other: "BiasPair") -> "BiasPair":
        out = BiasPair(dict(self.action_bias), dict(self.target_type_bias),
                       dict(self.target_path_prefix_of), self.avoid_repeat_targets,
                       self.shuffle_targets)
        for k, v in other.action_bias.items():
            out.action_bias[k] = out.action_bias.get(k, 0.0) + v
        for k, v in other.target_type_bias.items():
            out.target_type_bias[k] = out.target_type_bias.get(k, 0.0) + v
        for k, v in other.target_path_prefix_of.items():
            out.target_path_prefix_of[k] = out.target_path_prefix_of.get(k, 0.0) + v
        out.avoid_repeat_targets += other.avoid_repeat_targets
        return out

    # -- 规则求值 -----------------------------------------------------------

    def target_bias_for(self, context: dict[str, Any], entities: list[dict[str, Any]]) -> list[float]:
        """逐实体偏置(与 entities 对齐)。"""
        out = [0.0] * len(entities)
        params = (context.get("task") or {}).get("parameters") or {}

        if self.target_type_bias:
            for i, e in enumerate(entities):
                t = str(e.get("type") or "")
                if t in self.target_type_bias:
                    out[i] += self.target_type_bias[t]

        if self.target_path_prefix_of:
            for param, w in self.target_path_prefix_of.items():
                val = str(params.get(param) or "")
                if not val:
                    continue
                for i, e in enumerate(entities):
                    p = str((e.get("attributes") or {}).get("path") or "")
                    if p and _is_path_prefix(p, val):
                        out[i] += w

        if self.avoid_repeat_targets:
            used = _history_targets(context.get("history") or [])
            for i, e in enumerate(entities):
                if str(e.get("id")) in used:
                    out[i] -= self.avoid_repeat_targets

        if self.shuffle_targets and len(out) > 1:
            out = _shuffle(out, context)

        return out


def _shuffle(values: list[float], context: dict[str, Any]) -> list[float]:
    """确定性打乱(同 context → 同结果,保证实验可复现)。"""
    key = repr([(context.get("task") or {}).get("goal"),
                sorted(((context.get("task") or {}).get("parameters") or {}).items()),
                len(values)])
    seed = int.from_bytes(hashlib.md5(key.encode("utf-8")).digest()[:8], "big")
    out = list(values)
    random.Random(seed).shuffle(out)
    return out


def _is_path_prefix(prefix: str, path: str) -> bool:
    """`prefix` 是否为 `path` 的目录前缀(含相等)。"""
    if not prefix or not path:
        return False
    if prefix == path:
        return True
    base = prefix if prefix.endswith("/") else prefix + "/"
    return path.startswith(base)


def _history_targets(history: list[Any]) -> set[str]:
    out: set[str] = set()
    for entry in history:
        if not isinstance(entry, dict):
            continue
        action = entry.get("action") or entry.get("decision") or {}
        if isinstance(action, dict) and action.get("target_id"):
            out.add(str(action["target_id"]))
    return out


def compile_experience(exp: Experience, scale: float = 1.0) -> BiasPair:
    """单条经验 → 偏置。`scale` 通常传 confidence 或外部强度系数。

    只编译 `status` 为 verified / testing 的经验;candidate / deprecated 不注入。
    """
    if exp.status not in ("verified", "testing"):
        return BiasPair()

    s = float(scale)
    action: dict[str, float] = {}
    for tool, w in exp.then.prefer_tools.items():
        action[tool] = action.get(tool, 0.0) + s * float(w)
    for tool, w in exp.then.avoid_tools.items():
        action[tool] = action.get(tool, 0.0) - s * float(w)

    target_type: dict[str, float] = {}
    for etype, w in exp.then.prefer_target_types.items():
        target_type[etype] = target_type.get(etype, 0.0) + s * float(w)

    path_prefix: dict[str, float] = {}
    for param, w in exp.then.prefer_target_path_prefix_of.items():
        path_prefix[param] = path_prefix.get(param, 0.0) + s * float(w)

    return BiasPair(action_bias=action, target_type_bias=target_type,
                    target_path_prefix_of=path_prefix,
                    avoid_repeat_targets=s * float(exp.then.avoid_repeat_targets))


def compile_all(
    experiences: list[Experience],
    scale_by_confidence: bool = True,
    strength: float = 1.0,
) -> BiasPair:
    """多条经验合并。默认按 confidence 缩放,再用 `strength` 统一放大/缩小。"""
    out = BiasPair()
    for exp in experiences:
        scale = (exp.confidence if scale_by_confidence else 1.0) * strength
        out = out.merged_with(compile_experience(exp, scale=scale))
    return out
