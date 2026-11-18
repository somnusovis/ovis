"""信息压缩(方案 6 节 Compression / Budget):限制上下文体积,按优先级裁剪。"""

from __future__ import annotations

import json
from typing import Any


def truncate_history(history: list[dict[str, Any]], max_steps: int = 5) -> list[dict[str, Any]]:
    """只保留最近 N 步决策结果,避免上下文膨胀。"""
    return list(history[-max_steps:])


def compress_list(entries: list[Any], max_items: int) -> list[Any]:
    """列表截断并附截断标记。"""
    if len(entries) <= max_items:
        return list(entries)
    return list(entries[:max_items]) + ["...(truncated)"]


def json_size(obj: Any) -> int:
    """估算序列化后的字符数(预算单位:字符;~4 字符 ≈ 1 token)。"""
    try:
        return len(json.dumps(obj, ensure_ascii=True, default=str))
    except (TypeError, ValueError):
        return len(str(obj))


def enforce_budget(context: dict[str, Any], budget_chars: int = 4096) -> dict[str, Any]:
    """总体字符数超限时渐进裁剪,保证预算内信息最大化。

    优先级:先裁 state 中的大列表(批量数据),再裁 history(决策关键信息);
    最低保留 task 与 tools。history 是模型判断下一步的依据,最后才动它。
    """
    ctx = dict(context)
    rounds = 0
    while json_size(ctx) > budget_chars and rounds < 40:
        rounds += 1
        state = dict(ctx.get("state") or {})
        list_items = [(k, v) for k, v in state.items() if isinstance(v, list) and v]
        if list_items:
            key, value = max(list_items, key=lambda kv: json_size(kv[1]))
            if len(value) > 1:
                state[key] = value[: len(value) // 2]
            else:
                state[key] = []
            state["_truncated"] = True
            ctx["state"] = state
            continue
        if ctx.get("history"):
            ctx["history"] = ctx["history"][: len(ctx["history"]) // 2]
            continue
        state["_budget_exceeded"] = True
        ctx["state"] = state
        break
    return ctx
