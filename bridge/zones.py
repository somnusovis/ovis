"""Zone 实体投影（Phase 3.4.1）：让 `organism.move` 的 target 能被 `Validator` 解析。

## 为什么需要这个模块

`ldm.executor.Validator._check_target` 的做法是：

```
Decision.target_id = "location:zone_03"
        ↓
StateManager.get_entity("location:zone_03")
        ↓
None → INVALID_TARGET          ← 3.2 结束时就是这样
```

`food:` / `sandbox_process:` / `organism:` 都由 `entity_adapter` 写进状态库，
但 **zone 不是软环境对象** —— 它只是 `SoftEnvConfig.locations` 里的一个字符串标签，
所以没有任何人把它投影成 `Entity`。`organism.move` 因此永远过不了校验。

本模块补上这一环：**把 zone 投影成 `Entity` 并 upsert 进状态库**。

## ID 约定（不重新发明）

`bridge/sensor.py` 在 3.2 里已经用了 `f"location:{zone}"`，
本模块**沿用同一个格式**，并且现在是它的**唯一真相源** ——
`sensor.visible_entities()` 改为 import 本模块，不再自己拼字符串。
有测试锁住 `sensor → adapter → Validator` 全链一致。

## 为什么 zone 实体不带 `current` 标记

3.2 的 `visible_entities()` 曾经给 zone 实体加 `"current": bool`。
3.4 去掉了，理由：

1. **它是"观察者相对"的属性**，不是实体自身的属性。多个个体看同一个 zone
   会给出不同的 `current`，而状态库里一个 id 只能有一份 Entity；
   要是每 tick 按每个个体重写，就成了每 tick N 次 upsert 的churn。
2. **信息没丢** —— `observation["self"]["location"]` 已经说了"我在哪个 zone"。
3. 一份表示 > 一个 token 的信号量。

## 与 `entity_adapter` 的关系

`entity_adapter` 不能 import `bridge`（依赖铁律），所以它管
`food` / `sandbox_process` / `organism`；zone 只在这里。
两者都往同一个 `StateManager` 里 upsert，互不覆盖（id 前缀不同）。
"""

from __future__ import annotations

from typing import Iterable, Sequence

from ldm.world.entity import Entity
from ldm.world.manager import StateManager

LOCATION_TYPE = "location"


def zone_entity_id(zone: str) -> str:
    """`"zone_03"` → `"location:zone_03"`。**全仓库唯一的拼法。**"""
    return f"{LOCATION_TYPE}:{zone}"


def zone_of_entity_id(entity_id: str) -> str | None:
    """`"location:zone_03"` → `"zone_03"`；不是 zone 实体返回 None。"""
    prefix = f"{LOCATION_TYPE}:"
    return entity_id[len(prefix):] if entity_id.startswith(prefix) else None


def zone_entity(zone: str) -> Entity:
    """`zone` → `Entity`。`attributes` 只含 zone 名（无观察者相对字段，见模块 docstring）。"""
    return Entity(id=zone_entity_id(zone), type=LOCATION_TYPE,
                  attributes={"zone": zone})


def zone_entities(zones: Iterable[str]) -> dict[str, Entity]:
    """`zone 名` → `{entity_id: Entity}`，顺序固定（dict 插入序）。"""
    out: dict[str, Entity] = {}
    for zone in zones:
        e = zone_entity(zone)
        out[e.id] = e
    return out


def sync_zones(zones: Iterable[str], manager: StateManager) -> int:
    """把 zone upsert 进状态库，返回写入数量。

    只 upsert，不删除 —— 与 `entity_adapter.sync` 的语义一致
    （实体保留在库里以便追溯；清理策略未定）。
    """
    n = 0
    for e in zone_entities(zones).values():
        manager.upsert_entity(e)
        n += 1
    return n


def zone_entity_dicts(zones: Sequence[str]) -> list[dict]:
    """数据集格式的 zone 实体列表（给 `DecisionContext.state.entities` 用）。"""
    return [zone_entity(z).model_dump() for z in zones]


__all__ = [
    "LOCATION_TYPE",
    "sync_zones",
    "zone_entities",
    "zone_entity",
    "zone_entity_dicts",
    "zone_entity_id",
    "zone_of_entity_id",
]
