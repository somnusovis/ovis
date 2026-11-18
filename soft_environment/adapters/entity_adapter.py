"""SoftWorldState → `ldm.world.Entity` 的**单向**适配。

## 方向纪律（Phase 2a-3 裁定）

```
SoftEnvironment  →  WorldState Entity Adapter  →  ldm.world.Entity
```

**Entity 是协议 / 状态表示，不反过来控制环境逻辑。**
本模块只读 `SoftWorldState`，绝不修改它；`Entity` 也不持有对 `Food` /
`SandboxProcess` / `OrganismRecord` 的引用 —— 它们是快照副本。

这样 `ldm.executor.validator.Validator` 才能继续复用：
它的 `_check_target` 会调 `StateManager.get_entity(target_id)`，
找不到就返回 `INVALID_TARGET`。所以软环境对象**必须**先落进状态库，
生物的动作目标（`food:000017`）才校验得过。

## 为什么用 `upsert_entity` 而不是 `sync_world_state`

`StateManager.sync_world_state` 是给"真机采集快照"用的：它按
`_SYNC_MANAGED_TYPES` 计算 added/removed 并**删除**不在新快照里的实体。
我们的 `food` / `sandbox_process` / `organism` 不在那个白名单里，
所以走 `sync_world_state` 既不合语义、也没有删除能力。
正确路径是逐个 `upsert_entity`。

## ID 约定

```
Food.id     = "food_000017"        → Entity.id = "food:000017"
Process.id  = "proc_000003"        → Entity.id = "sandbox_process:000003"
Organism.id = "org_000001"         → Entity.id = "organism:org_000001"   ← 例外
```

`food` / `sandbox_process` 是 `<type>:<计数器部分>`（去掉冗余的类型前缀）。
**`organism` 刻意用完整 id**（Phase 3 定案）：organism 的 id 会原样出现在
`Decision.target_id` 与 `life_trace` 里，保持一个身份字符串贯穿整条生物路径。

⚠️ Phase 3 的**权威** organism 投影在 `bridge/organism.py`（那边可以 import `life`）。
本模块的 organism 分支是**兼容路径**（`soft_environment` 不能 import `bridge`，
所以这里必然有一份重复实现）。两者必须给出**逐字节相同**的 Entity ——
有测试锁着（`bridge/tests/test_organism.py::test_two_entity_paths_agree`）。
"""

from __future__ import annotations

from typing import Any

from ldm.world.entity import Entity
from ldm.world.manager import StateManager
from soft_environment.state import Food, OrganismRecord, SandboxProcess, SoftWorldState

FOOD_TYPE = "food"
PROCESS_TYPE = "sandbox_process"
ORGANISM_TYPE = "organism"


def _counter_part(obj_id: str) -> str:
    """`"food_000017"` → `"000017"`。没有下划线时原样返回。"""
    return obj_id.split("_", 1)[1] if "_" in obj_id else obj_id


def entity_id(kind: str, obj_id: str) -> str:
    return f"{kind}:{_counter_part(obj_id)}"


def food_entity(food: Food) -> Entity:
    return Entity(
        id=entity_id(FOOD_TYPE, food.id),
        type=FOOD_TYPE,
        attributes={
            "energy": food.energy,
            "location": food.location,
            "spawn_tick": food.spawn_tick,
            "expires_at": food.expires_at,
        },
    )


def process_entity(proc: SandboxProcess) -> Entity:
    return Entity(
        id=entity_id(PROCESS_TYPE, proc.id),
        type=PROCESS_TYPE,
        attributes={
            "cpu_cost": proc.cpu_cost,
            "memory_cost": proc.memory_cost,
            "location": proc.location,
            "spawn_tick": proc.spawn_tick,
            "expires_at": proc.expires_at,
        },
    )


def organism_entity(org: OrganismRecord) -> Entity:
    """`OrganismRecord` → `Entity`。**ID 用完整 id**（见模块 docstring 的例外说明）。

    attributes 必须与 `bridge/organism.py::organism_entity` 逐字节一致。
    """
    return Entity(
        id=f"{ORGANISM_TYPE}:{org.id}",
        type=ORGANISM_TYPE,
        attributes={
            "generation": org.generation,
            "energy": org.energy,
            "health": org.health,
            "stress": org.stress,
            "hunger": org.hunger,
            "age": org.age,
            "location": org.location,
            "posture": org.posture,
            "alive": org.alive,
        },
    )


def world_entities(state: SoftWorldState) -> dict[str, Entity]:
    """把**存活**对象映射为 Entity。顺序固定（dict 插入序）。"""
    out: dict[str, Entity] = {}
    for food in state.resources.values():
        if food.alive:
            e = food_entity(food)
            out[e.id] = e
    for proc in state.sandbox_processes.values():
        if proc.alive:
            e = process_entity(proc)
            out[e.id] = e
    for org in state.organisms.values():
        if org.alive:
            e = organism_entity(org)
            out[e.id] = e
    return out


def sync(state: SoftWorldState, manager: StateManager) -> dict[str, int]:
    """把当前存活对象写入状态库。返回按类型统计的数量。

    只做 upsert，不做删除 —— 回收（`alive=False`）由软环境自己负责，
    实体保留在库里以便追溯。清理策略留到 Phase 2b。
    """
    counts: dict[str, int] = {FOOD_TYPE: 0, PROCESS_TYPE: 0, ORGANISM_TYPE: 0}
    for e in world_entities(state).values():
        manager.upsert_entity(e)
        counts[e.type] = counts.get(e.type, 0) + 1
    return counts


def validate_targets(state: SoftWorldState, target_ids: list[str]) -> list[str]:
    """预检：哪些 target_id 不在当前世界状态里。

    用于在把决策送进 Validator 之前给出更可读的诊断（Validator 只会返回
    一个 `INVALID_TARGET`，不告诉你到底缺哪个）。
    """
    known = set(world_entities(state))
    return [t for t in target_ids if t not in known]


def entity_type_counts(state: SoftWorldState) -> dict[str, int]:
    return {
        FOOD_TYPE: len(state.alive_food()),
        PROCESS_TYPE: len(state.alive_processes()),
        ORGANISM_TYPE: len(state.alive_organisms()),
    }


__all__ = [
    "FOOD_TYPE",
    "ORGANISM_TYPE",
    "PROCESS_TYPE",
    "entity_id",
    "entity_type_counts",
    "food_entity",
    "organism_entity",
    "process_entity",
    "sync",
    "validate_targets",
    "world_entities",
]
