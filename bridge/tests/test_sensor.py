"""Phase 3.2 测试：软环境 → 生物可观测信号 → `DecisionContext`。

要锁住的四件事：

1. **形状**：`to_dict()` 与计划 §9.5 逐键一致（`self` / `environment` / `nearby`），
   且 `DecisionContext` 是**数据集格式**（`state.entities` 是 list）——
   因为 `entities_from_state()` 优先读它，训练数据就是这个形状。
2. **视野受限**：`nearby` 只含同 zone 的对象；**实体列表只能由视野产出**。
   "不要把整个 `SoftWorldState` 塞给 Brain" 是一条可测的不变量，不是口号。
3. **只读 + 确定性**：观测不改状态、不消耗 RNG（指纹不变）、同输入同输出。
4. **id 一致**：观测/实体里的目标 id 与 `entity_adapter` 给 `Validator` 的 id 相同。
"""

from __future__ import annotations

import json

from ldm.model.encoding import build_sample_features, entities_from_state
from soft_environment.adapters import entity_adapter as ea
from soft_environment.config import (DEFAULT_LOCATIONS, NO_ORGANISM_FINGERPRINT,
                                     SoftEnvConfig)
from soft_environment.environment import SoftEnvironment
from soft_environment.state import Food, OrganismRecord, SandboxProcess, SoftWorldState

from bridge import sensor as sn

# ==========================================================================
# 夹具
# ==========================================================================
def rec(**kw) -> OrganismRecord:
    base = dict(id="org_000001", generation=0, energy=62.0, health=100.0,
                stress=0.35, hunger=0.38, age=7, location="zone_03")
    base.update(kw)
    return OrganismRecord(**base)


def handcrafted_world(here: str = "zone_03") -> SoftWorldState:
    """手工搭一个**每个 zone 都有东西**的世界 —— 用来证明视野真的在筛。

    不跑 tick：只关心筛选逻辑，不关心演化。
    """
    st = SoftWorldState(seed=0)
    st.tick = 128
    # zone_03（本地）：2 食物 + 1 进程
    st.resources["food_000001"] = Food("food_000001", 11.0, here, 0, 900)
    st.resources["food_000002"] = Food("food_000002", 22.0, here, 0, 900)
    st.sandbox_processes["proc_000001"] = SandboxProcess("proc_000001", 3.0, 2.0, here, 0, 900)
    # zone_00（远处）：1 食物 + 2 进程 —— 都不该出现在视野里
    st.resources["food_000003"] = Food("food_000003", 33.0, "zone_00", 0, 900)
    st.sandbox_processes["proc_000002"] = SandboxProcess("proc_000002", 5.0, 1.0, "zone_00", 0, 900)
    st.sandbox_processes["proc_000003"] = SandboxProcess("proc_000003", 7.0, 3.0, "zone_00", 0, 900)
    st.counters.update({"food": 3, "proc": 3, "org": 1})
    return st


def live_world(seed: int = 0, ticks: int = 30, population: int = 1) -> SoftEnvironment:
    env = SoftEnvironment.start(SoftEnvConfig(seed=seed, population=population,
                                              initial_food=16, initial_processes=8))
    env.run(ticks)
    return env


# ==========================================================================
# 一、形状对齐计划 §9.5
# ==========================================================================
def test_top_level_shape_matches_the_plan() -> None:
    obs = sn.observe(handcrafted_world(), rec())
    d = obs.to_dict()
    assert set(d) == {"self", "environment", "nearby"}


def test_self_block_is_exactly_six_fields() -> None:
    d = sn.observe(handcrafted_world(), rec()).to_dict()
    assert set(d["self"]) == {"energy", "health", "hunger", "stress", "age", "location"}
    assert d["self"]["location"] == "zone_03"
    assert d["self"]["age"] == 7


def test_environment_block_is_exactly_seven_fields() -> None:
    d = sn.observe(handcrafted_world(), rec()).to_dict()
    assert set(d["environment"]) == {
        "cpu_pressure", "memory_pressure", "resource_pressure", "level",
        "food_count", "process_count", "tick",
    }


def test_nearby_block_is_exactly_four_fields() -> None:
    """`nearby` **只给计数**，不给 id 列表 —— id 属于 `state.entities`。"""
    d = sn.observe(handcrafted_world(), rec()).to_dict()
    assert set(d["nearby"]) == {
        "food_count", "process_count", "location_count", "food_energy",
    }


def test_observation_is_json_serializable() -> None:
    env = live_world()
    org = next(iter(env.state.organisms.values()))
    obs = sn.observe(env.state, org)
    json.dumps(obs.to_dict(), ensure_ascii=False)          # 不抛即可


def test_observation_is_immutable() -> None:
    obs = sn.observe(handcrafted_world(), rec())
    for target, attr, value in ((obs, "nearby", None),
                                (obs.self_view, "energy", 0.0),
                                (obs.environment, "tick", -1)):
        try:
            setattr(target, attr, value)
        except Exception:                                   # noqa: BLE001
            continue
        raise AssertionError(f"{type(target).__name__}.{attr} 可写，应冻结")


# ==========================================================================
# 二、视野受限（"不要把整个 SoftWorldState 塞给 Brain"）
# ==========================================================================
def test_nearby_only_contains_the_same_zone() -> None:
    st = handcrafted_world()
    obs = sn.observe(st, rec())
    assert obs.nearby.food == ("food:000001", "food:000002")
    assert obs.nearby.sandbox_process == ("sandbox_process:000001",)
    assert obs.nearby.location_count == 1


def test_global_counts_are_larger_than_nearby_counts() -> None:
    """一对刻意的不对称：知道"世界上有多少"，只知道"身边有几个"。"""
    obs = sn.observe(handcrafted_world(), rec())
    assert obs.environment.food_count == 3        # 全局 3 份
    assert obs.nearby.food_count == 2             # 身边 2 份
    assert obs.environment.process_count == 3
    assert obs.nearby.process_count == 1


def test_nearby_food_energy_sums_only_visible_food() -> None:
    obs = sn.observe(handcrafted_world(), rec())
    assert obs.nearby.food_energy == 33.0         # 11 + 22，不含 zone_00 的 33


def test_dead_objects_are_not_visible() -> None:
    st = handcrafted_world()
    st.resources["food_000001"].alive = False
    st.sandbox_processes["proc_000001"].alive = False
    obs = sn.observe(st, rec())
    assert obs.nearby.food == ("food:000002",)
    assert obs.nearby.sandbox_process == ()


def test_context_carries_no_world_containers() -> None:
    """**核心不变量**：context 里不得出现世界的容器字段。

    只要 `state` 里出现 `resources` / `sandbox_processes` / `organisms`，
    就说明有人把整个 `SoftWorldState` 泄进 Brain 了。
    """
    env = live_world(ticks=40)
    org = next(iter(env.state.organisms.values()))
    obs = sn.observe(env.state, org)
    ctx = sn.to_decision_context(obs, sn.visible_entities(env.state, obs),
                                 tools=["organism.search"])
    assert set(ctx["state"]) == {"entities", "relations", "observation"}
    for forbidden in ("resources", "sandbox_processes", "organisms", "events",
                      "pressure", "counters", "reclaimed", "event_seq",
                      # Phase 4-A / 4-B 新增的世界状态字段，同样不得泄漏
                      "measured", "measured_cursor"):
        assert forbidden not in ctx["state"], f"泄漏了世界字段 {forbidden}"


def test_entity_count_is_far_below_world_object_count() -> None:
    env = live_world(ticks=120)
    st = env.state
    org = next(iter(st.organisms.values()))
    obs = sn.observe(st, org)
    ents = sn.visible_entities(st, obs)
    world_objects = (len(st.alive_food()) + len(st.alive_processes())
                     + len(st.alive_organisms()))
    assert len(ents) < world_objects, (
        f"视野实体数 {len(ents)} 不小于世界对象数 {world_objects} —— 视野没起作用")


def test_entities_exclude_the_organism_itself() -> None:
    """自身状态在 `observation["self"]` 里，实体列表里不该再出现 organism。"""
    env = live_world(population=3, ticks=20)
    org = next(iter(env.state.organisms.values()))
    obs = sn.observe(env.state, org)
    types = {e["type"] for e in sn.visible_entities(env.state, obs)}
    assert "organism" not in types


# ==========================================================================
# 三、视野半径
# ==========================================================================
def test_radius_zero_is_the_default_and_means_same_zone() -> None:
    assert sn.visible_locations("zone_03", DEFAULT_LOCATIONS, 0) == ("zone_03",)
    assert sn.visible_locations("zone_03", None, 0) == ("zone_03",)


def test_radius_widens_the_view_on_the_ring() -> None:
    assert sn.visible_locations("zone_03", DEFAULT_LOCATIONS, 1) == (
        "zone_02", "zone_03", "zone_04")
    assert len(sn.visible_locations("zone_03", DEFAULT_LOCATIONS, 2)) == 5


def test_radius_beyond_the_ring_returns_every_zone_without_duplicates() -> None:
    """8 个 zone 的环，半径 4 就已经覆盖全表 —— 不能出现取模重复。"""
    for r in (4, 5, 99):
        v = sn.visible_locations("zone_03", DEFAULT_LOCATIONS, r)
        assert v == tuple(DEFAULT_LOCATIONS), f"radius={r} 结果异常：{v}"
        assert len(set(v)) == len(v)


def test_positive_radius_requires_explicit_locations() -> None:
    """刻意不做"静默退回同 zone"—— 那会让"视野受限"变成看不见的空操作。"""
    try:
        sn.visible_locations("zone_03", None, 2)
    except ValueError:
        return
    raise AssertionError("radius>0 且无 locations 应当报 ValueError")


def test_unknown_location_falls_back_to_itself() -> None:
    assert sn.visible_locations("zone_99", DEFAULT_LOCATIONS, 2) == ("zone_99",)
    assert sn.visible_locations("zone_03", (), 2) == ("zone_03",)


def test_wider_radius_sees_more_objects() -> None:
    st = handcrafted_world()
    near = sn.observe(st, rec(), radius=0)
    wide = sn.observe(st, rec(), radius=4, locations=DEFAULT_LOCATIONS)
    assert wide.nearby.food_count > near.nearby.food_count
    assert wide.nearby.process_count > near.nearby.process_count


# ==========================================================================
# 四、只读 + 确定性
# ==========================================================================
def test_observe_does_not_change_the_fingerprint() -> None:
    """观测**不得**消耗 RNG、不得改状态 —— 指纹必须纹丝不动。"""
    env = live_world(ticks=50)
    before = env.fingerprint()
    for org in env.state.organisms.values():
        obs = sn.observe(env.state, org)
        sn.visible_entities(env.state, obs)
        sn.to_decision_context(obs, sn.visible_entities(env.state, obs),
                               tools=["organism.search"])
    assert env.fingerprint() == before


def test_observe_is_deterministic() -> None:
    st = handcrafted_world()
    a = sn.observe(st, rec()).to_dict()
    b = sn.observe(st, rec()).to_dict()
    assert a == b
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_observe_does_not_mutate_the_record() -> None:
    src = rec()
    before = src.to_dict()
    sn.observe(handcrafted_world(), src)
    assert src.to_dict() == before


def test_two_organisms_in_different_zones_get_different_views() -> None:
    st = handcrafted_world()
    a = sn.observe(st, rec(id="org_000001", location="zone_03"))
    b = sn.observe(st, rec(id="org_000002", location="zone_00"))
    assert a.nearby.food == ("food:000001", "food:000002")
    assert b.nearby.food == ("food:000003",)
    assert a.self_view.location != b.self_view.location


# ==========================================================================
# 五、id 与 Validator 一致 + LDM 能吃
# ==========================================================================
def test_visible_entity_ids_match_the_adapter() -> None:
    """观测给的目标 id 必须就是 `entity_adapter` 写进状态库的那个 id。

    `location:` 除外 —— 它不是软环境对象，由 `bridge/zones.py` 合成
    （3.4.1 之后那里是 `location:` ID 的**唯一真相源**）。
    zone 那一半由下一条测试与 `test_zones.py` 负责。
    """
    env = live_world(ticks=40)
    org = next(iter(env.state.organisms.values()))
    obs = sn.observe(env.state, org)
    mine = {e["id"] for e in sn.visible_entities(env.state, obs)
            if e["type"] != sn.LOCATION_TYPE}
    theirs = set(ea.world_entities(env.state))
    assert mine, "视野里应当至少有食物或进程"
    assert mine <= theirs, f"观测里的 id 不在状态库实体里：{mine - theirs}"


def test_location_entities_come_from_the_zones_module() -> None:
    """**3.4.1 接上了**：zone 实体由 `bridge/zones.py` 产出，sensor 不再自己拼。

    这条测试在 3.2 结束时记的是"已知缺口"（当时 zone 只有 sensor 认识）。
    3.4 之后它改成断言**契约成立**：sensor 给的 zone 实体 == `zones` 给的。
    """
    from bridge import zones

    st = handcrafted_world()
    obs = sn.observe(st, rec())
    locs = [e for e in sn.visible_entities(st, obs) if e["type"] == sn.LOCATION_TYPE]
    assert locs == [zones.zone_entity("zone_03").model_dump()]
    assert locs[0]["id"] == zones.zone_entity_id("zone_03")


def test_zone_entities_are_not_produced_by_the_adapter_but_are_resolvable() -> None:
    """`entity_adapter` 不管 zone（它不能 import `bridge`）——
    写入状态库由 `zones.sync_zones` 负责，所以它仍然能被 `Validator` 解析。
    """
    from ldm.world.manager import StateManager
    from ldm.world.store import SqliteStateStore

    from bridge import zones

    st = handcrafted_world()
    obs = sn.observe(st, rec())
    loc_ids = {e["id"] for e in sn.visible_entities(st, obs)
               if e["type"] == sn.LOCATION_TYPE}
    assert loc_ids == {"location:zone_03"}
    assert not (loc_ids & set(ea.world_entities(st)))       # adapter 确实不管

    mgr = StateManager(SqliteStateStore(":memory:"))
    zones.sync_zones(obs.nearby.locations, mgr)
    for lid in loc_ids:
        assert mgr.get_entity(lid) is not None, f"{lid} 同步后仍不可解析"
    mgr.close()


def test_visible_food_entity_attributes_match_the_adapter() -> None:
    st = handcrafted_world()
    obs = sn.observe(st, rec())
    mine = {e["id"]: e for e in sn.visible_entities(st, obs)}
    assert mine["food:000001"]["attributes"] == ea.food_entity(
        st.resources["food_000001"]).model_dump()["attributes"]


def test_location_entity_is_synthesized() -> None:
    """`location` 是软环境里唯一没有 Entity 的类型，由 `bridge/zones.py` 合成。

    ⚠️ **不带 `current`** —— 观察者相对的属性不进状态库（3.4.1 的裁定）。
    "我在哪个 zone" 已经在 `observation["self"]["location"]` 里了。
    """
    from bridge import zones

    st = handcrafted_world()
    obs = sn.observe(st, rec())
    locs = [e for e in sn.visible_entities(st, obs) if e["type"] == sn.LOCATION_TYPE]
    assert locs == [zones.zone_entity("zone_03").model_dump()]
    assert "current" not in locs[0]["attributes"]


def test_context_is_the_dataset_format() -> None:
    """`state.entities` 必须是 list —— `entities_from_state()` 靠它区分格式。"""
    env = live_world(ticks=40)
    org = next(iter(env.state.organisms.values()))
    obs = sn.observe(env.state, org)
    ents = sn.visible_entities(env.state, obs)
    ctx = sn.to_decision_context(obs, ents, tools=["organism.search"])
    assert isinstance(ctx["state"]["entities"], list)
    assert entities_from_state(ctx["state"], 64) == ents


def test_encoding_layer_accepts_the_context() -> None:
    """LDM 的编码层能直接吃这个 context（位置序列 = task + self + hist + entity）。

    `self` 位置是 Phase 4-A 加的：规则教师的决策树**只依赖自身状态**
    （`bridge/loop.py::survive_policy` 读 hunger / health / stress / location），
    自身状态不进输入 → BC 在数学上不可能学会它（实测停在多数类基线 0.622）。
    """
    env = live_world(ticks=40)
    org = next(iter(env.state.organisms.values()))
    obs = sn.observe(env.state, org)
    ents = sn.visible_entities(env.state, obs)
    ctx = sn.to_decision_context(obs, ents, tools=["organism.search"],
                                 history=[sn.history_entry(0, None, None)])
    feats = build_sample_features(ctx)
    assert len(feats["entity_ids"]) == len(ents)
    assert len(feats["entity_positions"]) == len(ents)
    # 位置序列 = 1 个 task + 1 个 self + 1 条 hist + n 个 entity
    kinds = [p["kind"] for p in feats["positions"]]
    assert kinds[:3] == ["task", "self", "hist"]
    assert len(feats["positions"]) == 3 + len(ents)
    # self 是**上下文位置**，不能进 entity_positions（否则 TargetHead 会去"吃自己"）
    assert 1 not in feats["entity_positions"]


def test_history_entry_shape_matches_the_encoder() -> None:
    """`_hist_positions` 读的键必须都在。"""
    e = sn.history_entry(3, {"action_type": "tool_call", "tool_id": "organism.eat",
                             "target_id": "food:000001", "arguments": {"k": 1}},
                         {"tool_id": "organism.eat", "success": True,
                          "error": None, "error_type": None, "data": {"gain": 3.0}})
    assert e["step"] == 3
    assert set(e["action"]) == {"action_type", "tool_id", "target_id", "arguments"}
    assert set(e["observation"]) == {"tool_id", "success", "error", "error_type", "data"}
    assert e["action"]["target_id"] == "food:000001"


def test_empty_history_is_allowed() -> None:
    env = live_world(ticks=10)
    org = next(iter(env.state.organisms.values()))
    obs = sn.observe(env.state, org)
    ctx = sn.to_decision_context(obs, [], tools=[])
    assert ctx["history"] == []
    assert ctx["tools"] == []
    assert ctx["task"]["goal"] == sn.DEFAULT_GOAL


# ==========================================================================
# 六、Phase 3 不得改变"无 organism 场景"的基线（沿用 3.1 的口径）
# ==========================================================================
# 值来自 `soft_environment.config`（单一真相源）；2026-09-22 裁定 4
# 把 `abundance_feedback` 默认改成 OFF，锚点随世界规则版本变更。


def test_sensor_does_not_touch_the_no_organism_baseline() -> None:
    env = SoftEnvironment.start(SoftEnvConfig(
        seed=0, population=0, initial_food=16, initial_processes=8))
    env.run(1000)
    assert env.state.organisms == {}
    assert env.fingerprint()[:16] == NO_ORGANISM_FINGERPRINT
