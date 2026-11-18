"""Phase 3.1 测试：`life.OrganismState` ↔ `OrganismRecord` ↔ `Entity`。

要锁住的三件事：

1. **无损**：`OrganismRecord` 与 `life.OrganismState` 字段一一对应，
   往返转换不丢信息（唯一的改名是 `risk` ↔ `stress`）。
2. **单向**：投影只读，不改输入；Entity 是快照副本，不是第二真相源。
3. **两条 Entity 路径一致**：`bridge/organism.py`（权威）与
   `soft_environment/adapters/entity_adapter.py`（兼容路径，不能 import bridge）
   必须给出逐字节相同的 Entity —— 否则 Validator 会按不同 id 判定同一生物。
"""

from __future__ import annotations

from life.organism import OrganismState
from soft_environment.adapters import entity_adapter as ea
from soft_environment.config import NO_ORGANISM_FINGERPRINT, SoftEnvConfig
from soft_environment.environment import SoftEnvironment
from soft_environment.state import OrganismRecord

from bridge import organism as bo

# Phase 3 之前（Q10 后）记录的 **无 organism 场景** 基线指纹。
# 这是用户确认的正确口径："Phase 3 不得改变无 organism 场景的既有基线"。
# 有 organism 的场景指纹**必然**会变（生物状态变多了），那是正常现象。
#
# 值来自 `soft_environment.config`（单一真相源）；2026-09-22 裁定 4
# 把 `abundance_feedback` 默认改成 OFF，锚点随世界规则版本变更。


def rec(**kw) -> OrganismRecord:
    base = dict(id="org_000001", generation=0, energy=62.0, health=100.0,
                stress=0.35, hunger=0.38, age=7, location="zone_03",
                knowledge=0.21, adaptation=0.05, copies=2, posture="aggressive",
                alive=True, death_cause=None,
                last_energy_delta=-0.4, last_suspicion_delta=0.01)
    base.update(kw)
    return OrganismRecord(**base)


# ==========================================================================
# 一、无损往返
# ==========================================================================
def test_roundtrip_is_lossless() -> None:
    """`OrganismRecord → OrganismState → OrganismRecord` 不丢信息。"""
    src = rec()
    st = bo.to_life_state(src)
    dst = bo.write_back(rec(), st)

    for field in ("energy", "health", "stress", "age", "knowledge", "adaptation",
                  "copies", "posture", "alive", "death_cause",
                  "last_energy_delta", "last_suspicion_delta"):
        assert getattr(dst, field) == getattr(src, field), f"{field} 往返丢失"


def test_every_life_field_is_mapped() -> None:
    """**防漏字段**：`life.OrganismState` 的每个字段都必须被映射到。

    如果 `life` 以后加了新字段，这条会挂 —— 那正是提醒你补映射。
    """
    life_fields = set(OrganismState.__dataclass_fields__)
    mapped = {"energy", "health", "risk", "knowledge", "adaptation", "age",
              "copies", "posture", "alive", "death_cause",
              "last_energy_delta", "last_suspicion_delta"}
    assert life_fields == mapped, (
        f"life.OrganismState 字段变了，未映射：{life_fields - mapped}")


def test_risk_stress_is_the_only_rename() -> None:
    """唯一的改名：`OrganismState.risk` ↔ `OrganismRecord.stress`。"""
    st = bo.to_life_state(rec(stress=0.77))
    assert st.risk == 0.77
    back = bo.write_back(rec(stress=0.0), st)
    assert back.stress == 0.77


def test_hunger_is_derived_from_energy() -> None:
    assert bo.hunger_of(62.0, 100.0) == 0.38
    assert bo.hunger_of(100.0, 100.0) == 0.0
    assert bo.hunger_of(0.0, 100.0) == 1.0
    assert bo.hunger_of(-5.0, 100.0) == 1.0          # 夹到上界
    assert bo.hunger_of(999.0, 100.0) == 0.0         # 夹到下界
    assert bo.hunger_of(10.0, 0.0) == 0.0            # 除零保护


def test_write_back_recomputes_hunger() -> None:
    st = OrganismState(energy=20.0)
    out = bo.write_back(rec(hunger=0.0), st)
    assert out.hunger == 0.8


# ==========================================================================
# 二、单向投影
# ==========================================================================
def test_to_life_state_does_not_mutate_input() -> None:
    src = rec()
    before = src.to_dict()
    bo.to_life_state(src)
    assert src.to_dict() == before


def test_to_life_state_returns_a_fresh_object() -> None:
    src = rec()
    a = bo.to_life_state(src)
    b = bo.to_life_state(src)
    assert a is not b
    a.energy = -999.0
    assert src.energy == 62.0, "改投影不得回写源记录"


def test_entity_is_a_snapshot_copy() -> None:
    """Entity 属性是快照副本 —— 改 record 不该影响已经建好的 Entity。"""
    src = rec()
    ent = bo.organism_entity(src)
    src.energy = 999.0
    assert ent.attributes["energy"] == 62.0


def test_entities_from_state_is_read_only() -> None:
    env = SoftEnvironment.start(SoftEnvConfig(seed=1, population=2,
                                              initial_food=5, initial_processes=3))
    env.run(5)
    before = env.fingerprint()
    bo.entities_from_state(env.state)
    assert env.fingerprint() == before


# ==========================================================================
# 三、ID 约定
# ==========================================================================
def test_entity_id_uses_the_full_organism_id() -> None:
    assert bo.organism_entity_id("org_000001") == "organism:org_000001"
    assert bo.organism_entity(rec()).id == "organism:org_000001"


# ==========================================================================
# 四、跨层常量一致性：软环境写的生物初值必须等于 life 侧的初值
# ==========================================================================
def test_newborn_stress_matches_the_life_side_risk_start() -> None:
    """`DEFAULT_ORGANISM_RISK_START` == `life.OrganismConfig().risk_start`。

    跨层字面量的一致性测试**放在 bridge** —— `soft_environment/tests/` 全域
    禁止 import `life`（`test_environment.py::test_soft_environment_does_not_import_life`
    扫的是整个目录树的 `*.py`，包括 tests），与 `SUSPICION_MAX` 同一套路。

    为什么必须有这条锁：`_create_organism` 把出生 `stress` 填成这个常量，
    而 `to_life_state` 是 `risk=rec.stress` —— 两边一旦漂开，
    `risk_start` 会**静默**重新变成死参数（世界照跑，只是暴露度起点不对）。
    """
    from life.config import OrganismConfig
    from soft_environment.config import DEFAULT_ORGANISM_RISK_START

    assert DEFAULT_ORGANISM_RISK_START == OrganismConfig().risk_start


def test_the_organism_seed_is_the_life_side_start_end_to_end() -> None:
    """端到端：真环境里出生的个体，物化成 `life.OrganismState` 后 `risk == risk_start`。

    锁的是**接线**，不只是两个常量相等：中间任何一环（`_create_organism`
    的赋值 / `to_life_state` 的改名）写错都会让这条失败。
    """
    from life.config import OrganismConfig

    env = SoftEnvironment.start(SoftEnvConfig(seed=0, population=1,
                                              initial_food=5, initial_processes=3))
    org = next(iter(env.state.organisms.values()))
    assert bo.to_life_state(org).risk == OrganismConfig().risk_start


def test_entity_id_roundtrip() -> None:
    assert bo.organism_id_from_entity_id("organism:org_000042") == "org_000042"
    assert bo.organism_id_from_entity_id("food:000042") is None
    assert bo.organism_id_from_entity_id("organism") is None


def test_two_entity_paths_agree() -> None:
    """**关键不变量**：bridge（权威）与 soft_environment（兼容路径）投影一致。

    两边是重复实现（`soft_environment` 不能 import `bridge`），
    所以必须用测试钉住，否则会静默漂移 —— 那会让 Validator 按不同 id
    判定同一个生物。
    """
    src = rec()
    a = bo.organism_entity(src)
    b = ea.organism_entity(src)
    assert a.id == b.id, f"两条路径的 id 不一致：{a.id} vs {b.id}"
    assert a.type == b.type
    assert a.attributes == b.attributes, (
        f"两条路径的 attributes 不一致：\n{a.attributes}\n{b.attributes}")


def test_two_entity_paths_agree_on_a_live_world() -> None:
    env = SoftEnvironment.start(SoftEnvConfig(seed=1, population=2,
                                              initial_food=5, initial_processes=3))
    env.run(5)
    mine = bo.entities_from_state(env.state)
    theirs = {k: v for k, v in ea.world_entities(env.state).items()
              if v.type == ea.ORGANISM_TYPE}
    assert set(mine) == set(theirs)
    for k in mine:
        assert mine[k].attributes == theirs[k].attributes


# ==========================================================================
# 四、Phase 3 不得改变"无 organism 场景"的基线
# ==========================================================================
def test_extending_organism_record_does_not_touch_no_organism_baseline() -> None:
    """**用户确认的验收口径**（不是"population=1 指纹不变"）。

    扩展 `OrganismRecord` 会改 `to_dict()`，从而改**有 organism** 场景的指纹 ——
    那正常。但 population=0 时 `_create_organism` 从不被调用，
    所以这条基线必须纹丝不动。
    """
    env = SoftEnvironment.start(SoftEnvConfig(
        seed=0, population=0, initial_food=16, initial_processes=8))
    env.run(1000)
    assert env.state.organisms == {}
    assert env.fingerprint()[:16] == NO_ORGANISM_FINGERPRINT


def test_organism_less_world_has_no_organism_entities() -> None:
    env = SoftEnvironment.start(SoftEnvConfig(seed=0, population=0))
    env.run(10)
    assert bo.entities_from_state(env.state) == {}
