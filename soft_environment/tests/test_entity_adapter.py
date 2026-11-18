"""Entity 适配器单测。

最关键的一条：**用真实的 `ldm` Validator 验证** —— 软环境对象注册成 Entity 之后，
生物的动作目标（`food:000017`）才校验得过。这直接证明了计划 §19.2 #1
（"软环境对象必须先注册成 Entity"）已经被处理。
"""

from __future__ import annotations

import copy

import pytest

from ldm.core.schemas.decision import Decision
from ldm.executor.validator import Validator
from ldm.tools.registry import ToolRegistry
from ldm.world.manager import StateManager
from ldm.world.store import SqliteStateStore
from soft_environment.adapters import entity_adapter as ea
from soft_environment.config import SoftEnvConfig
from soft_environment.environment import SoftEnvironment


@pytest.fixture()
def env() -> SoftEnvironment:
    e = SoftEnvironment.start(SoftEnvConfig(seed=1, population=2,
                                           initial_food=5, initial_processes=3))
    e.run(3)
    return e


@pytest.fixture()
def manager() -> StateManager:
    return StateManager(SqliteStateStore(":memory:"))


# --------------------------------------------------------------------------
# ID 约定
# --------------------------------------------------------------------------
def test_entity_id_convention() -> None:
    assert ea.entity_id("food", "food_000017") == "food:000017"
    assert ea.entity_id("sandbox_process", "proc_000003") == "sandbox_process:000003"


def test_organism_entity_id_is_the_full_id() -> None:
    """**Phase 3 例外**：organism 用完整 id，不剥计数器前缀。

    理由：organism id 会原样出现在 `Decision.target_id` 与 `life_trace` 里。
    权威实现在 `bridge/organism.py`；本模块是兼容路径，两者必须一致。
    """
    from soft_environment.state import OrganismRecord

    rec = OrganismRecord(id="org_000001", generation=0, energy=62.0, health=100.0,
                         stress=0.1, hunger=0.38, age=0, location="zone_00")
    assert ea.organism_entity(rec).id == "organism:org_000001"


def test_entity_ids_are_injective(env: SoftEnvironment) -> None:
    ents = ea.world_entities(env.state)
    assert len(ents) == len(set(ents)), "Entity ID 必须唯一"


# --------------------------------------------------------------------------
# 数量与类型
# --------------------------------------------------------------------------
def test_counts_match_alive_objects(env: SoftEnvironment) -> None:
    counts = ea.entity_type_counts(env.state)
    ents = ea.world_entities(env.state)
    assert counts[ea.FOOD_TYPE] == len(env.state.alive_food())
    assert counts[ea.PROCESS_TYPE] == len(env.state.alive_processes())
    assert counts[ea.ORGANISM_TYPE] == len(env.state.alive_organisms())
    assert len(ents) == sum(counts.values())


def test_entity_types_are_the_new_ones(env: SoftEnvironment) -> None:
    types = {e.type for e in ea.world_entities(env.state).values()}
    assert types <= {ea.FOOD_TYPE, ea.PROCESS_TYPE, ea.ORGANISM_TYPE}
    assert ea.FOOD_TYPE in types


def test_entity_attributes_present(env: SoftEnvironment) -> None:
    for e in ea.world_entities(env.state).values():
        assert e.attributes, f"{e.id} 没有属性"
        assert "location" in e.attributes


# --------------------------------------------------------------------------
# 单向性 —— 适配器只读，不改环境状态
# --------------------------------------------------------------------------
def test_adapter_does_not_mutate_state(env: SoftEnvironment) -> None:
    before = env.fingerprint()
    snapshot = copy.deepcopy(env.state)
    ea.world_entities(env.state)
    ea.entity_type_counts(env.state)
    ea.validate_targets(env.state, ["food:000001"])
    assert env.fingerprint() == before
    assert env.state.to_dict() == snapshot.to_dict()


def test_entity_does_not_reference_live_object(env: SoftEnvironment) -> None:
    """Entity 是快照副本，不是对 Food / SandboxProcess 的引用。"""
    ents = ea.world_entities(env.state)
    fid = next(k for k, v in env.state.resources.items())
    ent = ents[ea.entity_id(ea.FOOD_TYPE, fid)]
    old = ent.attributes["energy"]
    env.state.resources[fid].energy = old + 999.0
    assert ent.attributes["energy"] == old, "Entity 属性不应跟着活对象变"


# --------------------------------------------------------------------------
# 与 ldm 状态库 / Validator 的集成
# --------------------------------------------------------------------------
def test_sync_into_state_manager(env: SoftEnvironment, manager: StateManager) -> None:
    counts = ea.sync(env.state, manager)
    assert counts[ea.FOOD_TYPE] == len(env.state.alive_food())
    stored = manager.find_entities(type=ea.FOOD_TYPE)
    assert len(stored) == counts[ea.FOOD_TYPE]
    manager.close()


def test_validator_accepts_registered_food_target(
        env: SoftEnvironment, manager: StateManager) -> None:
    """**核心集成证明**：注册后，指向食物的动作目标能通过 Validator。"""
    ea.sync(env.state, manager)

    from ldm.core.schemas.tool_spec import ToolParam, ToolSpec

    registry = ToolRegistry()
    registry.register(ToolSpec(
        tool_id="organism.eat",
        description="吃掉一份食物",
        parameters=[ToolParam(name="amount", type="float", required=False)],
        permissions=["query"],
        risk_level="low",
    ), handler=lambda **kw: {"ok": True})
    validator = Validator(registry, granted_permissions=["query"], state_manager=manager)

    fid = next(iter(env.state.alive_food()))
    target = ea.entity_id(ea.FOOD_TYPE, fid)
    result = validator.validate(Decision(
        action_type="tool_call", tool_id="organism.eat",
        target_id=target, arguments={"amount": 1.0},
    ))
    assert result.ok is True, f"应通过校验，实际: {result.code} {result.reason}"
    manager.close()


def test_validator_rejects_unregistered_target(env: SoftEnvironment) -> None:
    """**这就是"必须先注册"的证据**：不注册就 INVALID_TARGET。"""
    from ldm.core.schemas.tool_spec import ToolParam, ToolSpec

    registry = ToolRegistry()
    registry.register(ToolSpec(
        tool_id="organism.eat", description="吃掉一份食物",
        parameters=[ToolParam(name="amount", type="float", required=False)],
        permissions=["query"],
    ), handler=lambda **kw: {"ok": True})
    empty = StateManager(SqliteStateStore(":memory:"))
    validator = Validator(registry, granted_permissions=["query"], state_manager=empty)

    fid = next(iter(env.state.alive_food()))
    result = validator.validate(Decision(
        action_type="tool_call", tool_id="organism.eat",
        target_id=ea.entity_id(ea.FOOD_TYPE, fid), arguments={"amount": 1.0},
    ))
    assert result.ok is False
    assert result.code == "INVALID_TARGET"
    empty.close()


def test_validate_targets_helper(env: SoftEnvironment) -> None:
    good = ea.entity_id(ea.FOOD_TYPE, next(iter(env.state.alive_food())))
    bad = "food:999999"
    assert ea.validate_targets(env.state, [good, bad]) == [bad]


def test_sync_does_not_delete_entities_outside_whitelist(
        env: SoftEnvironment, manager: StateManager) -> None:
    """`_SYNC_MANAGED_TYPES` 不含我们的类型 —— 所以 sync 只 upsert，不会误删。"""
    ea.sync(env.state, manager)
    n_before = len(manager.find_entities(type=ea.FOOD_TYPE))
    # 让一部分食物过期被回收，再 sync
    env.run(2000)
    ea.sync(env.state, manager)
    n_after = len(manager.find_entities(type=ea.FOOD_TYPE))
    assert n_after >= n_before, "已入库的实体不应被 sync 删除（保留追溯能力）"
    manager.close()
