"""环境事件。

## 与 `ldm.core.schemas.world_state.EnvironmentEvent` 的关系（**重要，计划写错过**）

计划 §9.4 写的是"与现有 `EnvironmentEvent` 保持兼容"。**实测做不到**：

```python
class EnvironmentEvent(BaseModel):
    event_type: str          # "startup" | "post_tool" | "periodic"
    state: WorldState        # ← 强制要求一个完整 WorldState 作为 payload
    timestamp: datetime
```

它是为"周期性采集真机快照"设计的，payload 必须是一整个 `WorldState`。
而软环境要发的是 `FOOD_SPAWNED` / `PROCESS_KILLED` 这类**细粒度世界事件**，
既不是采集事件，也不该携带整份 WorldState。

所以本模块定义轻量的 `SoftEvent`，**兼容口径是"命名约定一致"，不是"同一个类"**。
需要发标准采集事件时（Phase 2b 起），另外构造 `EnvironmentEvent` 即可，两条路不冲突。
"""

from __future__ import annotations

from typing import Any

from soft_environment.state import SoftWorldState

# 计划 §9.4 的事件清单。Phase 2a 只产生前 7 类；
# ORGANISM_* / REPRODUCTION 是 Phase 3+ 才会发的，先把常量定死避免以后改名。
EVENT_TYPES: frozenset[str] = frozenset({
    "FOOD_SPAWNED",
    "FOOD_EXPIRED",
    "PROCESS_CREATED",
    "PROCESS_KILLED",
    "RESOURCE_SHORTAGE",
    "CPU_PRESSURE_RISE",
    "CPU_PRESSURE_DROP",
    "ENVIRONMENT_DISTURBANCE",
    "ORGANISM_BORN",
    "ORGANISM_DIED",
    "REPRODUCTION",
    # ---- Phase 4-B（用户裁定 2）----
    # 怀疑度触顶。**这不是死因** —— 它是环境威胁：宿主已经盯上这个个体了。
    # 名字刻意沿用旧的死因名 `DETECTED`，好让"它从死因降级为事件"这件事一眼可见。
    "ORGANISM_DETECTED",
})


def make_event(tick: int, event_type: str, **payload: Any) -> dict[str, Any]:
    """构造一条事件。`event_type` 必须是 `EVENT_TYPES` 里的名字。

    这里**不写 `seq`** —— 序号由 `append_event()` 在真正入队时盖，
    因为"发出"的定义是"被追加到状态里"，不是"被构造出来"。
    """
    if event_type not in EVENT_TYPES:
        raise ValueError(f"未知事件类型: {event_type}；合法取值见 EVENT_TYPES")
    return {"tick": tick, "event": event_type, **payload}


def append_event(state: SoftWorldState, event: dict[str, Any],
                 max_events: int) -> bool:
    """把事件追加到状态里，维持**有界队列**。

    达到上限时**丢弃最旧的一条**（FIFO），而不是拒绝新事件 ——
    环境监控里"最新发生了什么"比"最早发生了什么"重要。
    返回 True 表示发生了丢弃。

    这里刻意不写日志文件：写盘由 `simulation/engine.py` 负责。
    状态对象保持纯数据，快照才能干净。

    ## `seq` 是干什么的（**修过一个真 bug**）

    每条事件入队时盖上 `seq = state.event_seq + 1`，并递增 `state.event_seq`。

    为什么必须有它：落盘游标一度用 `len(state.events)`。
    但这是**有界 FIFO** —— 队列填满后 pop 一条再 append，**长度不再增长**，
    于是 `state.events[游标:]` 恒为空，**`events.jsonl` 静默停止记录**。

    实测：`max_events=200` 跑 3000 tick，日志只有 200 行，最后一条停在 tick 394，
    之后 2600 个 tick 的事件全丢。而队列越长越难发现 —— 默认 10000，
    意味着长跑实验的日志会在某个点之后完全失真。

    `event_seq` **单调递增、永不回退**，所以它做游标永远可靠。
    """
    seq = state.event_seq + 1
    event["seq"] = seq
    state.event_seq = seq

    dropped = False
    if len(state.events) >= max_events:
        state.events.pop(0)
        dropped = True
    state.events.append(event)
    return dropped


def event_log_bytes(events: list[dict[str, Any]]) -> int:
    """事件列表序列化后的字节数（用于日志体积估算，不写盘）。"""
    import json

    return len(json.dumps(events, ensure_ascii=False, separators=(",", ":"))
               .encode("utf-8"))


__all__ = ["EVENT_TYPES", "append_event", "event_log_bytes", "make_event"]
