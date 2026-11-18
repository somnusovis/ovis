"""`life.OrganismState` ↔ 软环境 / `ldm.world.Entity` 的适配层（Phase 3.1）。

## 三条方向纪律

```
life.OrganismState  ──▶  OrganismRecord  ──▶  ldm.world.Entity
     权威语义                 存储形式               协议投影
```

1. **`life.OrganismState` 是权威语义** —— 它定义"一个生物是什么"。
   `life/` 冻结复用，本阶段**不重写**它。
2. **`OrganismRecord` 是无损存储形式**。为什么不直接存 `OrganismState`：
   依赖铁律规定 `soft_environment` 不得 import `life`（子进程测试锁着），
   而快照必须覆盖生物状态（否则 restore 后继续跑就不一致）。
   所以由本模块做**字段等价的双向转换**。
3. **`Entity` 只是投影**，进状态库的唯一目的是让
   `ldm.executor.Validator._check_target` 能解析 `Decision.target_id`。
   `Entity.attributes` 是**快照副本**，不持有对 record 的引用，
   **绝不反过来驱动生物** —— Entity 不是第二真相源。

## ID 约定

```
OrganismRecord.id = "org_000001"   →   Entity.id = "organism:org_000001"
```

⚠️ 与 `food:` / `sandbox_process:` 的 `<type>:<计数器>` 约定**刻意不同**：
organism 用**完整 id**。理由：organism 的 id 会原样出现在 `Decision.target_id`
与 `life_trace` 里，保持**一个身份字符串贯穿整条生物路径**，少一次转换、少一处歧义。

`soft_environment/adapters/entity_adapter.py::organism_entity` 是另一条路径
（那条不能 import 本模块），两条**必须给出同一个字符串** —— 有测试锁着
（`bridge/tests/test_organism.py::test_two_entity_paths_agree`）。

## 为什么不在这里做状态推进

状态推进用 `life.Organism.step(st, behavior, host)`（冻结的既有实现），
调用点在 `bridge/actions.py`。本模块只负责**搬运**，不负责**演化**。
"""

from __future__ import annotations

from typing import Any, Iterable

from life.config import OrganismConfig
from life.organism import OrganismState
from ldm.world.entity import Entity
from ldm.world.manager import StateManager
from soft_environment.state import OrganismRecord, SoftWorldState

ORGANISM_TYPE = "organism"

# 与 `life.OrganismConfig` 的默认值保持一致。
# 软环境侧要用它算派生量 `hunger`，但 `soft_environment` 不能 import `life`，
# 所以派生量由本模块（bridge）负责写。
DEFAULT_ENERGY_MAX: float = OrganismConfig().energy_max
DEFAULT_HEALTH_MAX: float = OrganismConfig().health_max


# --------------------------------------------------------------------------
# ID
# --------------------------------------------------------------------------
def organism_entity_id(organism_id: str) -> str:
    """`"org_000001"` → `"organism:org_000001"`（完整 id，不剥计数器前缀）。"""
    return f"{ORGANISM_TYPE}:{organism_id}"


def organism_id_from_entity_id(entity_id: str) -> str | None:
    """`"organism:org_000001"` → `"org_000001"`；不是 organism 实体返回 None。"""
    prefix = f"{ORGANISM_TYPE}:"
    return entity_id[len(prefix):] if entity_id.startswith(prefix) else None


# --------------------------------------------------------------------------
# 状态搬运：Record ↔ life.OrganismState
# --------------------------------------------------------------------------
def to_life_state(rec: OrganismRecord) -> OrganismState:
    """`OrganismRecord` → `life.OrganismState`。

    **只读投影，不修改 `rec`。** 每次调用产出一个新的 `OrganismState`
    （它就是"当前这一刻的生物"，由 bridge 每 tick 物化一次）。

    ⚠️ **`rec.suspicion` 刻意不在这里** —— 它对应 `life.HostState.suspicion`
    （宿主对个体的怀疑度），不是 `life.OrganismState` 的字段。
    推进它的是 `bridge/host.py::update_suspicion`（3.3）。
    本函数与 `write_back` 都不碰它，这是对的，不是漏了。
    """
    return OrganismState(
        energy=rec.energy,
        health=rec.health,
        risk=rec.stress,                 # ← 唯一的改名
        knowledge=rec.knowledge,
        adaptation=rec.adaptation,
        age=rec.age,
        copies=rec.copies,
        posture=rec.posture,
        alive=rec.alive,
        death_cause=rec.death_cause,
        last_energy_delta=rec.last_energy_delta,
        last_suspicion_delta=rec.last_suspicion_delta,
    )


def write_back(rec: OrganismRecord, st: OrganismState,
               energy_max: float = DEFAULT_ENERGY_MAX) -> OrganismRecord:
    """把推进后的 `life.OrganismState` 写回 `OrganismRecord`。

    **就地更新并返回同一个 `rec`**（调用方通常已经持有它）。
    `hunger` 是派生量，在这里算 —— 因为软环境侧算不了（不能 import `life`）。
    """
    rec.energy = st.energy
    rec.health = st.health
    rec.stress = st.risk                  # ← 唯一的改名
    rec.hunger = hunger_of(st.energy, energy_max)
    rec.age = st.age
    rec.alive = st.alive
    rec.death_cause = st.death_cause
    rec.knowledge = st.knowledge
    rec.adaptation = st.adaptation
    rec.copies = st.copies
    rec.posture = st.posture
    rec.last_energy_delta = st.last_energy_delta
    rec.last_suspicion_delta = st.last_suspicion_delta
    return rec


def hunger_of(energy: float, energy_max: float = DEFAULT_ENERGY_MAX) -> float:
    """`1 - energy / energy_max`，夹到 [0,1]，4 位小数。"""
    if energy_max <= 0:
        return 0.0
    return round(max(0.0, min(1.0, 1.0 - energy / energy_max)), 4)


# --------------------------------------------------------------------------
# 投影：Record → Entity
# --------------------------------------------------------------------------
def organism_entity(rec: OrganismRecord) -> Entity:
    """**投影**：`OrganismRecord` → `ldm.world.Entity`（`attributes` 是快照副本）。"""
    return Entity(
        id=organism_entity_id(rec.id),
        type=ORGANISM_TYPE,
        attributes={
            "generation": rec.generation,
            "energy": rec.energy,
            "health": rec.health,
            "stress": rec.stress,
            "hunger": rec.hunger,
            "age": rec.age,
            "location": rec.location,
            "posture": rec.posture,
            "alive": rec.alive,
        },
    )


def entities(records: Iterable[OrganismRecord]) -> dict[str, Entity]:
    """存活个体 → `{entity_id: Entity}`，顺序固定（dict 插入序）。"""
    out: dict[str, Entity] = {}
    for rec in records:
        if rec.alive:
            e = organism_entity(rec)
            out[e.id] = e
    return out


def entities_from_state(state: SoftWorldState) -> dict[str, Entity]:
    """直接从 `SoftWorldState` 取存活个体并投影。只读。"""
    return entities(state.organisms.values())


def sync(records: Iterable[OrganismRecord], manager: StateManager) -> int:
    """把存活个体 upsert 进状态库，返回写入数量。**只 upsert，不删除。**

    与 `soft_environment.adapters.entity_adapter.sync` 的分工：
    那边管 `food` / `sandbox_process`（以及兼容路径下的 organism），
    本函数是 Phase 3 生物路径的**权威写法**。两者写出的 Entity 必须一致。
    """
    n = 0
    for e in entities(records).values():
        manager.upsert_entity(e)
        n += 1
    return n


def snapshot_view(rec: OrganismRecord) -> dict[str, Any]:
    """给 `life_trace` / 调试用的可读视图（**只读**，不含引用）。"""
    return {
        "energy": rec.energy,
        "health": rec.health,
        "stress": rec.stress,
        "hunger": rec.hunger,
        "age": rec.age,
        "knowledge": rec.knowledge,
        "adaptation": rec.adaptation,
        "copies": rec.copies,
        "posture": rec.posture,
        "alive": rec.alive,
        "death_cause": rec.death_cause,
        "location": rec.location,
    }


__all__ = [
    "DEFAULT_ENERGY_MAX",
    "DEFAULT_HEALTH_MAX",
    "ORGANISM_TYPE",
    "entities",
    "entities_from_state",
    "hunger_of",
    "organism_entity",
    "organism_entity_id",
    "organism_id_from_entity_id",
    "snapshot_view",
    "sync",
    "to_life_state",
    "write_back",
]
