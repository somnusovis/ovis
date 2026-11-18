"""`bridge/needs.py` —— 迁移需求判定的测试（Phase 4-B / R4）。

## 这一层为什么必须有测试

用户 2026-09-22 的硬要求：

> **两个 predicate 必须独立测试。**

因为 R4 最容易被做错的方式，就是让两个分支互相兜底 ——
"资源分支不触发没关系，暴露分支总会触发" —— 于是两个都不对，却看不出问题。
所以下面**分别**给两个谓词构造"该真"与"该假"的场景，并额外钉住：

1. **阈值 0.55 不许被悄悄挪动**（`test_the_exposure_threshold_is_still_the_original_0_55`）
   —— 用户明确禁止"为了让 `move` 出现就把 0.55 改成 0.10"。
2. **"不可持续"≠ `food == 0`** 的旋钮真的有效（`min_autonomy_ticks`）。
3. **防抖**：他处没有食物时**不许**迁（否则是"迁移挨饿"）。
4. **零依赖的口径不许漂**：字面量与 `life` / `soft_environment` 的常量一致。
"""

from __future__ import annotations

from typing import Any

import pytest

from bridge import needs as nd

ACT_ORGANISM_TOOLS = ("organism.search", "organism.move",
                      "organism.eat", "organism.rest")


# --------------------------------------------------------------------------
# 合成 context
# --------------------------------------------------------------------------
def ctx(*, here: str = "zone_00", hunger: float = 0.6, stress: float = 0.0,
        zones: tuple[str, ...] = ("zone_00", "zone_01", "zone_02"),
        foods: tuple[tuple[str, float], ...] = (),
        legacy: bool = False) -> dict[str, Any]:
    """合成一个 organism context。

    `foods` = `((zone, energy), ...)`；`legacy=True` 时**不带 `observation`**
    （模拟 Phase 3 之前的数据集形状）。
    """
    entities: list[dict[str, Any]] = [
        {"id": f"location:{zone}", "type": "location",
         "attributes": {"zone": zone}, "relations": []}
        for zone in zones
    ]
    entities += [
        {"id": f"food:{i:06d}", "type": "food",
         "attributes": {"location": zone, "energy": energy}, "relations": []}
        for i, (zone, energy) in enumerate(foods)
    ]
    state: dict[str, Any] = {"entities": entities, "relations": []}
    if not legacy:
        state["observation"] = {
            "self": {"energy": 50.0, "health": 90.0, "hunger": hunger,
                     "stress": stress, "age": 3, "location": here},
            "environment": {"cpu_pressure": 0.1, "memory_pressure": 0.1,
                            "resource_pressure": 0.2, "level": "NORMAL",
                            "food_count": len(foods), "process_count": 0, "tick": 7},
            "nearby": {"food_count": len(foods), "process_count": 0,
                       "location_count": len(zones),
                       "food_energy": sum(e for _, e in foods)},
        }
    return {"task": {"goal": "SURVIVE", "parameters": {}},
            "state": state, "tools": list(ACT_ORGANISM_TOOLS), "history": []}


# --------------------------------------------------------------------------
# 跨层一致性：零依赖的字面量不许漂
# --------------------------------------------------------------------------
def test_food_and_location_literals_match_the_canonical_constants() -> None:
    """`needs.py` 刻意用字面量换零依赖 —— 那这两个字面量必须与真相源同值。"""
    from bridge import zones as zn
    from soft_environment.adapters.entity_adapter import FOOD_TYPE

    assert nd._FOOD_TYPE == FOOD_TYPE
    assert nd._LOCATION_TYPE == zn.LOCATION_TYPE


def test_burn_per_tick_matches_the_life_side_convention() -> None:
    """`burn_per_tick` 的口径 = `metabolism` + 最省行为 `idle` 的代价。

    改了 `life/config.py` 里的代谢或 `idle` 规格，这条会红 —— 这是有意的：
    "不可持续"的物理刻度必须跟着 `life` 走，不能各算一份。
    """
    from life.config import BEHAVIOR_SPECS, OrganismConfig

    expected = OrganismConfig().metabolism + abs(BEHAVIOR_SPECS["idle"].energy)
    assert nd.DEFAULT_MOVE_NEED.burn_per_tick == pytest.approx(expected)


def test_the_default_margin_stays_below_one_food_quantum() -> None:
    """默认口径的语义锁：**本地只要还有一个可吃的食物，就不算"不可持续"**。

    这不是审美问题。`survive_policy` 里 `eat` 优先于 `move` ——
    本地有食物时生物会先吃，所以资源型迁移只在"本地确实无可吃食物"时才有意义。

    一旦默认余量跨进食物能量区间（`food_energy_range = (10, 30)`）**之内**，
    "迁不迁"就取决于那个食物随机抽到多少能量 → 行为随 seed 漂移
    （实测余量 40 → 19.2 能量，每 seed 迁移 `[84,3,4,5,0,35,75,27]`）。

    改了 `life` 的代谢、食物的能量区间、或这个默认余量，本测试都会红 ——
    那是一次**有意的裁定**，不是一次调参。
    """
    from soft_environment.config import SpawnConfig

    margin = (nd.DEFAULT_MOVE_NEED.min_autonomy_ticks
              * nd.DEFAULT_MOVE_NEED.burn_per_tick)
    smallest_food = SpawnConfig().food_energy_range[0]
    assert margin < smallest_food, (
        f"默认余量 {margin} 能量 >= 最小食物 {smallest_food} 能量 → "
        f"判定跨在食物量子之内，行为会随 seed 漂移")


# --------------------------------------------------------------------------
# zone_energy：纯投影
# --------------------------------------------------------------------------
def test_zone_energy_splits_local_from_elsewhere() -> None:
    c = ctx(foods=(("zone_00", 12.0), ("zone_01", 30.0), ("zone_02", 5.0)))
    ze = nd.zone_energy(c)
    assert ze.here_energy == pytest.approx(12.0)
    assert ze.elsewhere_energy == pytest.approx(35.0)
    assert ze.here_food == 1
    assert ze.elsewhere_food == 2
    assert ze.other_zones == ("zone_01", "zone_02")
    assert ze.other_zones_with_food == ("zone_01", "zone_02")


def test_other_zones_is_reachability_not_food_presence() -> None:
    """**本模块最初的真实 bug 的回归锁。**

    "可达"（视野内有别的 zone）与"有收益"（那个 zone 里有食物）是两件事。
    合成一个字段会让"视野内有别的 zone、但都没食物"时
    暴露分支**误判为无处可逃**。
    """
    c = ctx(stress=0.9, foods=(("zone_00", 20.0),))
    ze = nd.zone_energy(c)
    assert ze.other_zones == ("zone_01", "zone_02"), "可达集合与食物无关"
    assert ze.other_zones_with_food == (), "没有任何别的 zone 有食物"
    assert ze.elsewhere_energy == 0.0
    # 有地方可去 → 暴露分支成立；去了没得吃 → 资源分支不成立
    assert nd.need_move_exposure(c) is True
    assert nd.need_move_resource(c) is False


def test_zone_energy_ignores_food_in_a_zone_outside_the_view() -> None:
    """视野外的 zone 不算"迁移可达" —— 否则会算出看得见但去不了的目标。"""
    c = ctx(zones=("zone_00", "zone_01"),
            foods=(("zone_00", 1.0), ("zone_07", 99.0)))
    ze = nd.zone_energy(c)
    assert ze.here_energy == pytest.approx(1.0)
    assert ze.elsewhere_energy == pytest.approx(0.0)
    assert ze.other_zones == ("zone_01",), "zone_07 不在视野里，不可达"
    assert ze.other_zones_with_food == ()


def test_food_is_never_counted_as_elsewhere_without_a_known_position() -> None:
    """`here is None`（旧数据集形状）→ 全零。

    否则 `zone_00` 的食物会因为"`location != None`"被误判成**他处**，
    凭空产生一个迁移理由 —— 这是本模块第二个真实 bug。
    """
    legacy = ctx(legacy=True, hunger=0.9, foods=(("zone_00", 9.0), ("zone_01", 4.0)))
    ze = nd.zone_energy(legacy)
    assert ze.here_energy == 0.0
    assert ze.elsewhere_energy == 0.0
    assert ze.other_zones == ()
    assert nd.need_move_resource(legacy) is False
    assert nd.need_move_exposure(legacy) is False
    assert nd.should_move(legacy) is False


def test_zone_energy_is_all_zero_without_an_observation() -> None:
    """旧数据集形状（没有 `observation`）→ 全零，不抛。"""
    ze = nd.zone_energy(ctx(legacy=True, foods=(("zone_00", 9.0),)))
    assert ze.here_energy == pytest.approx(0.0)
    assert ze.elsewhere_energy == pytest.approx(0.0)
    assert ze.other_zones == ()


def test_zone_energy_does_not_mutate_the_context() -> None:
    c = ctx(foods=(("zone_00", 3.0), ("zone_01", 4.0)))
    before = repr(c)
    nd.zone_energy(c)
    nd.need_move_resource(c)
    nd.need_move_exposure(c)
    nd.move_target(c, reason="resource")
    assert repr(c) == before


def test_autonomy_ticks_uses_the_burn_rate() -> None:
    ze = nd.zone_energy(ctx(foods=(("zone_00", 4.8),)))
    assert ze.autonomy_ticks(0.48) == pytest.approx(10.0)
    assert ze.autonomy_ticks(0.0) == 0.0


# --------------------------------------------------------------------------
# 分支 A：资源压力（独立）
# --------------------------------------------------------------------------
def test_resource_need_is_false_when_the_local_zone_is_stocked() -> None:
    """资源充足 → 不因资源原因迁。"""
    c = ctx(hunger=0.6, foods=(("zone_00", 20.0), ("zone_01", 20.0)))
    assert nd.need_move_resource(c) is False


def test_resource_need_is_true_when_local_is_depleted_and_elsewhere_has_food() -> None:
    c = ctx(hunger=0.6, foods=(("zone_01", 20.0),))
    assert nd.need_move_resource(c) is True


def test_resource_need_is_false_when_there_is_no_food_elsewhere() -> None:
    """**防抖**：本地空了、他处也空 → 迁过去也是挨饿，不许迁。"""
    c = ctx(hunger=0.6, foods=(("zone_00", 0.0),))
    assert nd.need_move_resource(c) is False


def test_resource_need_is_false_when_satiated() -> None:
    """吃饱了不乱走（`hunger_floor` 的作用）。"""
    c = ctx(hunger=0.0, foods=(("zone_01", 20.0),))
    assert nd.need_move_resource(c) is False
    assert nd.need_move_resource(c, nd.MoveNeedConfig(hunger_floor=0.0)) is False


def test_hunger_floor_raises_the_bar() -> None:
    c = ctx(hunger=0.3, foods=(("zone_01", 20.0),))
    assert nd.need_move_resource(c) is True
    assert nd.need_move_resource(c, nd.MoveNeedConfig(hunger_floor=0.45)) is False


def test_min_autonomy_ticks_turns_food_zero_into_unsustainability() -> None:
    """用户要求："重点是**不可持续**，而不是简单写 `food == 0`"。

    本地还剩 1 个食物（4.8 能量 = 10 个 tick 的存粮）：
    - 余量 0 → 本地"有食物" → 不迁
    - 余量 20 → 存粮撑不到 20 tick → **不可持续** → 迁
    """
    c = ctx(hunger=0.6, foods=(("zone_00", 4.8), ("zone_01", 20.0)))
    assert nd.need_move_resource(c, nd.MoveNeedConfig(min_autonomy_ticks=0)) is False
    assert nd.need_move_resource(c, nd.MoveNeedConfig(min_autonomy_ticks=20)) is True


def test_resource_need_is_false_when_no_other_zone_is_visible() -> None:
    c = ctx(zones=("zone_00",), hunger=0.6, foods=())
    assert nd.need_move_resource(c) is False


def test_resource_need_survives_a_legacy_context() -> None:
    assert nd.need_move_resource(ctx(legacy=True)) is False


# --------------------------------------------------------------------------
# 分支 B：暴露压力（独立）
# --------------------------------------------------------------------------
def test_the_exposure_threshold_is_still_the_original_0_55() -> None:
    """**钉住 0.55。**

    用户 2026-09-22 明确禁止"为了让 `move` 出现就把 0.55 改成 0.10"。
    改这个数字必须先改这条测试 —— 那是一次**有意的裁定**，不是一次调参。
    """
    assert nd.MoveNeedConfig().exposure_threshold == 0.55
    assert nd.DEFAULT_MOVE_NEED.exposure_threshold == 0.55


def test_exposure_need_is_false_at_the_measured_ceiling() -> None:
    """实测自然运行的 `stress` 上界（= 出生值，只有衰减通道）→ 分支 B 必须为假。

    Phase 4-B 修 `risk_start` 前上界是 0.149（出生值 = 世界压力）；
    修完抬到 0.35（出生值 = `life` 侧初值），**仍 < 0.55** ——
    因为缺的是**增长通道**，不是数值。两个上界都锁住。
    """
    for ceiling in (0.149, 0.35):
        c = ctx(stress=ceiling, foods=(("zone_00", 20.0), ("zone_01", 20.0)))
        assert nd.need_move_exposure(c) is False, ceiling


def test_exposure_need_fires_just_above_the_threshold() -> None:
    """0.55 本身不触发（`<=`），0.56 触发 —— 边界是闭的。"""
    c = ctx(stress=0.55, foods=(("zone_01", 20.0),))
    assert nd.need_move_exposure(c) is False
    c2 = ctx(stress=0.56, foods=(("zone_01", 20.0),))
    assert nd.need_move_exposure(c2) is True


def test_exposure_need_is_false_when_there_is_nowhere_to_go() -> None:
    c = ctx(zones=("zone_00",), stress=0.9)
    assert nd.need_move_exposure(c) is False


def test_exposure_need_does_not_depend_on_food() -> None:
    """分支 B 是"暴露"不是"资源" —— 视野内一个食物都没有也该能逃。"""
    c = ctx(stress=0.9, foods=())
    assert nd.need_move_exposure(c) is True
    assert nd.need_move_resource(c) is False


def test_exposure_need_survives_a_legacy_context() -> None:
    assert nd.need_move_exposure(ctx(legacy=True)) is False


# --------------------------------------------------------------------------
# 两个谓词的独立性
# --------------------------------------------------------------------------
def test_the_two_predicates_are_independently_decidable() -> None:
    """**R4 最容易做错的方式**：让一个分支替另一个兜底。

    两个方向都要能单独成立：

    ```
    资源真 / 暴露假     本地空 + 他处有食 + stress 低
    资源假 / 暴露真     本地有食 + stress 高
    ```
    """
    resource_only = ctx(hunger=0.6, stress=0.0, foods=(("zone_01", 20.0),))
    assert nd.need_move_resource(resource_only) is True
    assert nd.need_move_exposure(resource_only) is False

    exposure_only = ctx(stress=0.9, foods=(("zone_00", 20.0), ("zone_01", 5.0)))
    assert nd.need_move_resource(exposure_only) is False
    assert nd.need_move_exposure(exposure_only) is True

    neither = ctx(hunger=0.6, stress=0.0, foods=(("zone_00", 20.0),))
    assert nd.need_move_resource(neither) is False
    assert nd.need_move_exposure(neither) is False


@pytest.mark.parametrize("stress,hunger,foods,expected", [
    (0.0, 0.6, (("zone_01", 20.0),), "resource"),
    (0.9, 0.6, (("zone_00", 20.0),), "exposure"),
    (0.0, 0.6, (("zone_00", 20.0),), None),
    (0.0, 0.0, (), None),
])
def test_move_need_reports_the_right_reason(stress: float, hunger: float,
                                           foods: tuple[tuple[str, float], ...],
                                           expected: str | None) -> None:
    assert nd.move_need(ctx(stress=stress, hunger=hunger, foods=foods)) == expected


def test_should_move_is_exactly_move_need_is_not_none() -> None:
    """两个入口必须恒等 —— 否则会出现"该迁但没迁"的静默分歧。"""
    cases = [
        ctx(stress=0.0, hunger=0.6, foods=(("zone_01", 20.0),)),
        ctx(stress=0.9, hunger=0.6, foods=(("zone_00", 20.0),)),
        ctx(stress=0.9, hunger=0.6, foods=(("zone_01", 20.0),)),
        ctx(stress=0.0, hunger=0.0, foods=()),
        ctx(legacy=True),
    ]
    for c in cases:
        assert nd.should_move(c) == (nd.move_need(c) is not None)


def test_move_need_prefers_resource_when_both_fire() -> None:
    c = ctx(stress=0.9, hunger=0.6, foods=(("zone_01", 20.0),))
    assert nd.move_need(c) == nd.REASON_RESOURCE


# --------------------------------------------------------------------------
# 目标选择
# --------------------------------------------------------------------------
def test_move_target_for_resource_reason_prefers_the_richest_zone() -> None:
    """"迁移**觅食**"必须去有食物的地方 —— 否则等于白走。"""
    c = ctx(foods=(("zone_01", 5.0), ("zone_02", 30.0)))
    assert nd.move_target(c, reason=nd.REASON_RESOURCE) == "location:zone_02"


def test_move_target_ties_are_broken_by_entity_order() -> None:
    c = ctx(foods=(("zone_01", 7.0), ("zone_02", 7.0)))
    assert nd.move_target(c, reason=nd.REASON_RESOURCE) == "location:zone_01"


def test_move_target_for_exposure_reason_is_the_first_other_zone() -> None:
    """暴露分支只是"离开这里"，不挑地方 —— 保持原规则。"""
    c = ctx(stress=0.9, foods=(("zone_02", 30.0),))
    assert nd.move_target(c, reason=nd.REASON_EXPOSURE) == "location:zone_01"


def test_move_target_is_none_without_another_zone() -> None:
    c = ctx(zones=("zone_00",))
    assert nd.move_target(c, reason=nd.REASON_RESOURCE) is None
    assert nd.move_target(c, reason=nd.REASON_EXPOSURE) is None


def test_move_target_never_returns_the_current_zone() -> None:
    c = ctx(here="zone_01", foods=(("zone_01", 99.0), ("zone_00", 1.0)))
    for reason in (nd.REASON_RESOURCE, nd.REASON_EXPOSURE, None):
        assert nd.move_target(c, reason=reason) != "location:zone_01"


def test_move_target_is_deterministic() -> None:
    c = ctx(foods=(("zone_01", 5.0), ("zone_02", 5.0)))
    got = {nd.move_target(c, reason=nd.REASON_RESOURCE) for _ in range(20)}
    assert got == {"location:zone_01"}


# --------------------------------------------------------------------------
# 真实 context
# --------------------------------------------------------------------------
def test_a_real_bridge_context_supports_both_predicates() -> None:
    """真闭环产出的 context 能直接喂给两个谓词（不是只有合成形状能跑）。"""
    from soft_environment.config import SoftEnvConfig
    from soft_environment.environment import SoftEnvironment

    from bridge import sensor as sn

    env = SoftEnvironment.start(SoftEnvConfig(seed=0, population=1,
                                              initial_food=16,
                                              initial_processes=8))
    organism_id = next(iter(env.state.organisms))
    rec = env.state.organisms[organism_id]
    obs = sn.observe(env.state, rec, radius=1, locations=env.cfg.locations)
    context = sn.to_decision_context(obs, sn.visible_entities(env.state, obs),
                                     tools=list(ACT_ORGANISM_TOOLS))

    energy = nd.zone_energy(context)
    assert energy.here_food >= 0
    assert energy.elsewhere_food >= 0
    assert isinstance(nd.need_move_resource(context), bool)
    assert isinstance(nd.need_move_exposure(context), bool)
    # 真实世界里 radius=1 → 至少能看到一个别的 zone → 迁移目标存在
    assert energy.other_zones, "视野里应该有别的 zone"
    assert nd.move_target(context, reason=nd.REASON_RESOURCE) is not None


def test_the_real_context_exposes_no_per_zone_breakdown() -> None:
    """**为什么 per-zone 能量必须从 `state.entities` 算，而不是从 `nearby`。**

    `NearbyView.to_dict()` 刻意只给计数（`sensor.py`：id 属于 `state.entities`），
    所以 `nearby` 里**没有** zone 名，也没有按 zone 分的能量。
    这条测试把该约定钉住 —— 将来有人往 `nearby` 加字段时会先看到它。
    """
    from soft_environment.config import SoftEnvConfig
    from soft_environment.environment import SoftEnvironment

    from bridge import sensor as sn

    env = SoftEnvironment.start(SoftEnvConfig(seed=0, population=1,
                                              initial_food=16,
                                              initial_processes=8))
    organism_id = next(iter(env.state.organisms))
    rec = env.state.organisms[organism_id]
    obs = sn.observe(env.state, rec, radius=1, locations=env.cfg.locations)
    nearby = obs.to_dict()["nearby"]

    assert "locations" not in nearby
    assert set(nearby) == {"food_count", "process_count", "location_count",
                           "food_energy"}
    # 而 zone 名在 entities 里 —— 那才是唯一真相源
    context = sn.to_decision_context(obs, sn.visible_entities(env.state, obs),
                                     tools=list(ACT_ORGANISM_TOOLS))
    zone_entities = [e for e in context["state"]["entities"]
                     if e["type"] == "location"]
    assert zone_entities
