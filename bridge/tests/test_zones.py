"""Phase 3.4.1 测试：Zone Entity（让 `organism.move` 的 target 能被 `Validator` 解析）。

要锁住的三件事：

1. **ID 格式唯一**：`location:<zone>`，全仓库**只有 `bridge/zones.py`** 拼这个前缀。
   "不要重新发明 ID" 不能靠自觉 —— 有一条源码级测试禁止别处用 f-string 重建它。
2. **无观察者相对字段**：zone 实体**不带** `current`。它属于 Observation，
   不属于 Entity（多个个体看同一个 zone 会给出不同的 `current`，
   而状态库里一个 id 只能有一份 Entity）。
3. **全链一致（测试层 B）**：`sensor.visible_entities()` 产出的 zone id
   必须能被 `StateManager` 解析、被 `Validator` 认账 ——
   否则 `organism.move` 永远 `INVALID_TARGET`。
"""

from __future__ import annotations

from pathlib import Path

import pytest

import bridge
from ldm.core.schemas.decision import Decision
from ldm.executor.executor import ToolExecutor
from ldm.executor.validator import Validator
from ldm.world.entity import Entity
from ldm.world.manager import StateManager
from ldm.world.store import SqliteStateStore
from soft_environment.config import DEFAULT_LOCATIONS, SoftEnvConfig
from soft_environment.state import Food, OrganismRecord, SoftWorldState

from bridge import actions as act
from bridge import sensor as sn
from bridge import zones

# ==========================================================================
# 夹具
# ==========================================================================
def rec(**kw) -> OrganismRecord:
    base = dict(id="org_000001", generation=0, energy=62.0, health=100.0,
                stress=0.35, hunger=0.38, age=7, location="zone_03")
    base.update(kw)
    return OrganismRecord(**base)


def world_with_food(here: str = "zone_03") -> SoftWorldState:
    st = SoftWorldState(seed=0)
    st.tick = 128
    st.resources["food_000001"] = Food("food_000001", 11.0, here, 0, 900)
    st.counters.update({"food": 1, "proc": 0, "org": 1})
    return st


def manager() -> StateManager:
    return StateManager(SqliteStateStore(":memory:"))


# ==========================================================================
# 一、ID 格式
# ==========================================================================
def test_zone_entity_id_format_is_locked() -> None:
    """格式是 `location:<zone>` —— 3.2 的 sensor 已经在用，3.4 沿用，不改。"""
    assert zones.zone_entity_id("zone_03") == "location:zone_03"
    assert zones.zone_entity_id("zone_00") == "location:zone_00"


def test_zone_of_entity_id_round_trips() -> None:
    for z in DEFAULT_LOCATIONS:
        assert zones.zone_of_entity_id(zones.zone_entity_id(z)) == z


def test_zone_of_entity_id_rejects_other_types() -> None:
    for other in ("food:000017", "sandbox_process:000003",
                  "organism:org_000001", "zone_03", ""):
        assert zones.zone_of_entity_id(other) is None, other


def test_no_module_rebuilds_the_zone_id_prefix() -> None:
    """**源码级锁**：除 `zones.py` 外，`bridge/` 里不得用 f-string 重新拼前缀。

    只查 f-string 构造（`f"location:` / `f'location:`）——
    docstring 里的 `"location:zone_03"` 是示例，不是代码，不算违规。
    """
    offenders: list[str] = []
    pkg = Path(bridge.__file__).parent
    for path in sorted(pkg.glob("*.py")):
        if path.name == "zones.py":
            continue
        for lineno, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), 1):
            if 'f"location:' in line or "f'location:" in line:
                offenders.append(f"{path.name}:{lineno}")
    assert not offenders, f"这些地方重新拼了 zone id 前缀：{offenders}"


# ==========================================================================
# 二、Entity 形状
# ==========================================================================
def test_zone_entity_carries_only_the_zone_name() -> None:
    """**不带 `current`** —— 观察者相对的属性不进状态库（见模块 docstring）。"""
    e = zones.zone_entity("zone_03")
    assert e.id == "location:zone_03"
    assert e.type == zones.LOCATION_TYPE
    assert e.attributes == {"zone": "zone_03"}
    assert "current" not in e.attributes


def test_zone_entities_preserve_order() -> None:
    got = list(zones.zone_entities(["zone_02", "zone_00", "zone_01"]))
    assert got == ["location:zone_02", "location:zone_00", "location:zone_01"]


def test_zone_entity_dicts_are_dataset_shaped() -> None:
    """`DecisionContext.state.entities` 的格式（dict，不是 Entity 对象）。"""
    assert zones.zone_entity_dicts(["zone_00"]) == [{
        "id": "location:zone_00", "type": "location",
        "attributes": {"zone": "zone_00"},
    }]


def test_zone_entity_is_json_safe() -> None:
    import json

    json.dumps(zones.zone_entity_dicts(DEFAULT_LOCATIONS))


# ==========================================================================
# 三、写进状态库
# ==========================================================================
def test_sync_zones_writes_into_the_state_manager() -> None:
    mgr = manager()
    n = zones.sync_zones(["zone_00", "zone_01"], mgr)
    assert n == 2
    assert mgr.get_entity("location:zone_00") is not None
    assert mgr.get_entity("location:zone_01").attributes == {"zone": "zone_01"}
    mgr.close()


def test_sync_zones_is_idempotent() -> None:
    mgr = manager()
    zones.sync_zones(["zone_00"], mgr)
    zones.sync_zones(["zone_00"], mgr)
    assert mgr.get_entity("location:zone_00") is not None
    mgr.close()


def test_sync_zones_does_not_touch_other_entity_types() -> None:
    mgr = manager()
    from soft_environment.adapters.entity_adapter import food_entity

    mgr.upsert_entity(food_entity(Food("food_000001", 5.0, "zone_00", 0, 900)))
    zones.sync_zones(["zone_00"], mgr)
    assert mgr.get_entity("food:000001") is not None
    mgr.close()


# ==========================================================================
# 四、测试层 B：sensor → adapter → StateManager → Validator 全链
# ==========================================================================
def test_sensor_and_zones_agree_on_the_id() -> None:
    """sensor 产出的 zone 实体必须与 `zones` 逐字相同 —— 没有第二处拼法。"""
    st = world_with_food()
    org = rec()
    obs = sn.observe(st, org, radius=1, locations=DEFAULT_LOCATIONS)
    got = [e for e in sn.visible_entities(st, obs) if e["type"] == "location"]
    want = [zones.zone_entity(z).model_dump() for z in obs.nearby.locations]
    assert got == want
    assert len(got) == 3            # radius=1 的环邻域


def test_sensor_zone_ids_are_resolvable_by_the_state_manager() -> None:
    """3.4.1 要解决的硬问题：sensor 给的 zone id 必须真的存在于状态库里。"""
    st = world_with_food()
    org = rec()
    obs = sn.observe(st, org, radius=1, locations=DEFAULT_LOCATIONS)
    loc_ids = [e["id"] for e in sn.visible_entities(st, obs)
               if e["type"] == "location"]
    assert loc_ids

    mgr = manager()
    zones.sync_zones(obs.nearby.locations, mgr)
    for lid in loc_ids:
        assert mgr.get_entity(lid) is not None, f"{lid} 不在状态库里"
    mgr.close()


def test_move_target_from_the_sensor_passes_the_validator() -> None:
    """**全链**：视野里的 zone → Entity → StateManager → `Validator` 放行。

    这是 `organism.move` 在 3.4 之前永远过不去的那一关。
    """
    st = world_with_food()
    org = rec()
    obs = sn.observe(st, org, radius=1, locations=DEFAULT_LOCATIONS)

    mgr = manager()
    # 把**视野里的实体**照 loop 的做法 upsert（这里显式写出来，不借 loop）
    for e in sn.visible_entities(st, obs):
        mgr.upsert_entity(Entity(**e))
    zones.sync_zones(obs.nearby.locations, mgr)

    binding = act.ActorBinding(state=st, organism_id=org.id, cfg=SoftEnvConfig(),
                               sensor_radius=1)
    registry = act.build_registry(binding)
    validator = Validator(registry, act.ORGANISM_PERMISSIONS, mgr)

    # 挑一个**不是当前所在**的 zone 作为目标
    other = [z for z in obs.nearby.locations if z != org.location][0]
    target = zones.zone_entity_id(other)
    assert mgr.get_entity(target) is not None, "前置条件：zone 必须先入库"

    decision = Decision(
        action_type="tool_call", tool_id="organism.move", target_id=target,
        arguments=act.instantiate_arguments("organism.move", target, st))
    verdict = validator.validate(decision)
    assert verdict.ok, verdict.model_dump()
    mgr.close()


def test_move_target_outside_the_view_is_invalid_target() -> None:
    """没入库的 zone → `INVALID_TARGET`。视野是硬的，不是装饰。"""
    st = world_with_food()
    org = rec()
    obs = sn.observe(st, org, radius=1, locations=DEFAULT_LOCATIONS)

    mgr = manager()
    zones.sync_zones(obs.nearby.locations, mgr)      # 只同步视野内的
    far = [z for z in DEFAULT_LOCATIONS if z not in obs.nearby.locations][0]

    binding = act.ActorBinding(state=st, organism_id=org.id, cfg=SoftEnvConfig(),
                               sensor_radius=1)
    validator = Validator(act.build_registry(binding), act.ORGANISM_PERMISSIONS, mgr)
    decision = Decision(action_type="tool_call", tool_id="organism.move",
                        target_id=zones.zone_entity_id(far),
                        arguments={"target": zones.zone_entity_id(far)})
    verdict = validator.validate(decision)
    assert verdict.code == "INVALID_TARGET", verdict.model_dump()
    mgr.close()


def test_zones_do_not_collide_with_entity_adapter() -> None:
    """`entity_adapter` 不产出 zone；`zones` 不产出 food/proc —— 互不覆盖。"""
    from soft_environment.adapters import entity_adapter as ea

    st = world_with_food()
    adapter_ids = set(ea.world_entities(st))
    zone_ids = set(zones.zone_entities(DEFAULT_LOCATIONS))
    assert not (adapter_ids & zone_ids)
    assert all(i.startswith("location:") for i in zone_ids)
    assert not any(i.startswith("location:") for i in adapter_ids)


def test_tool_executor_can_reach_the_move_handler() -> None:
    """走真 `ToolExecutor`（不是直接调 handler）—— 保证 `handler(**arguments)` 对得上。"""
    st = world_with_food()
    org = rec()
    st.organisms[org.id] = org                   # 行动者必须在世界里，否则 resolve_actor 返回 None
    obs = sn.observe(st, org, radius=1, locations=DEFAULT_LOCATIONS)
    mgr = manager()
    for e in sn.visible_entities(st, obs):
        mgr.upsert_entity(Entity(**e))

    binding = act.ActorBinding(state=st, organism_id=org.id, cfg=SoftEnvConfig(),
                               sensor_radius=1)
    registry = act.build_registry(binding)
    executor = ToolExecutor(registry)

    other = [z for z in obs.nearby.locations if z != org.location][0]
    target = zones.zone_entity_id(other)
    decision = Decision(action_type="tool_call", tool_id="organism.move",
                        target_id=target,
                        arguments=act.instantiate_arguments("organism.move", target, st))
    observation = executor.execute(decision)
    assert observation.success, observation.error
    assert observation.data["moved_to"] == other
    assert org.location == other                 # 效果真的落到了世界状态里
    mgr.close()


# ==========================================================================
# 五、不该出现的东西
# ==========================================================================
def test_zones_module_does_not_import_soft_environment() -> None:
    """`zones.py` 只依赖 `ldm.world` —— 它不碰世界状态，纯投影。"""
    src = (Path(bridge.__file__).parent / "zones.py").read_text(encoding="utf-8")
    assert "import soft_environment" not in src
    assert "from soft_environment" not in src


def test_zone_type_is_a_free_string_but_consistent() -> None:
    """`Entity.type` 不校验（`ENTITY_TYPES` 只是文档）—— 但我们的取值要稳定。"""
    assert zones.LOCATION_TYPE == "location"
    assert zones.zone_entity("zone_00").type == zones.LOCATION_TYPE


@pytest.mark.parametrize("zone", DEFAULT_LOCATIONS)
def test_every_default_zone_round_trips(zone: str) -> None:
    assert zones.zone_of_entity_id(zones.zone_entity_id(zone)) == zone
