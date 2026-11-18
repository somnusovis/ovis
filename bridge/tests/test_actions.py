"""Phase 3.4.2 / 3.4.3 测试：Action Adapter。

**测试层 A（单模块）**

```
Action  → correct tool          （注册表里正好 4 个，reproduce 未注册）
Target  → correct entity        （INVALID_TARGET 判据）
Bad args → INVALID_PARAMS       （缺 target / 多给参数）
无权限  → PERMISSION_DENIED
```

**测试层 D（回归）** 在 `test_loop.py`（`population=0` 锚点 / `life/` CLEAN / Q10 restore）。

另外锁住 3.4.3 的一条硬规则：**suspicion 必须用真值 monitor 更新**，
不能用 jittered monitor —— 否则同一个世界仅仅因为"看见世界时的噪声"不同，
就会改变生物的真实生命周期。
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from ldm.core.schemas.decision import Decision
from ldm.executor.executor import ToolExecutor
from ldm.executor.validator import Validator
from ldm.tools.registry import ToolRegistry
from ldm.world.entity import Entity
from ldm.world.manager import StateManager
from ldm.world.store import SqliteStateStore
from life.config import BEHAVIOR_SPECS, OrganismConfig
from soft_environment.adapters.entity_adapter import FOOD_TYPE, entity_id
from soft_environment.config import SoftEnvConfig
from soft_environment.environment import SoftEnvironment

from bridge import actions as act
from bridge import host as bh
from bridge import organism as bo
from bridge import sensor as sn
from bridge import zones

# ==========================================================================
# 夹具
# ==========================================================================
CFG = dict(seed=0, population=1, initial_food=16, initial_processes=8)
ORG_CFG = OrganismConfig()


def world(seed: int = 0, ticks: int = 0) -> SoftEnvironment:
    env = SoftEnvironment.start(SoftEnvConfig(**{**CFG, "seed": seed}))
    if ticks:
        env.run(ticks)
    return env


@dataclass
class Rig:
    """把 `Validator` / `Executor` 按 `loop` 的方式接起来的最小装置。"""

    env: SoftEnvironment
    binding: act.ActorBinding
    manager: StateManager
    registry: ToolRegistry
    validator: Validator
    executor: ToolExecutor

    @property
    def rec(self):
        return self.env.state.organisms[self.binding.organism_id]

    def sync_view(self):
        """把**视野内**实体 + 视野内 zone + 自己 upsert 进状态库（与 loop 同序）。"""
        obs = sn.observe(self.env.state, self.rec,
                         radius=self.binding.sensor_radius,
                         locations=self.env.cfg.locations)
        for e in sn.visible_entities(self.env.state, obs):
            self.manager.upsert_entity(Entity(**e))
        zones.sync_zones(obs.nearby.locations, self.manager)
        self.manager.upsert_entity(bo.organism_entity(self.rec))
        return obs

    def decision(self, tool_id: str, target_id: str | None = None) -> Decision:
        return Decision(
            action_type="tool_call", tool_id=tool_id, target_id=target_id,
            arguments=act.instantiate_arguments(tool_id, target_id, self.env.state))

    def run(self, tool_id: str, target_id: str | None = None):
        d = self.decision(tool_id, target_id)
        verdict = self.validator.validate(d)
        observation = self.executor.execute(d) if verdict.ok else None
        return verdict, observation

    def close(self) -> None:
        self.manager.close()


def rig(env: SoftEnvironment, grants=act.ORGANISM_PERMISSIONS,
        radius: int = 1) -> Rig:
    oid = next(iter(env.state.organisms))
    binding = act.ActorBinding(state=env.state, organism_id=oid,
                               cfg=env.cfg, sensor_radius=radius)
    manager = StateManager(SqliteStateStore(":memory:"))
    registry = act.build_registry(binding)
    return Rig(env=env, binding=binding, manager=manager, registry=registry,
               validator=Validator(registry, grants, manager),
               executor=ToolExecutor(registry))


# ==========================================================================
# 一、注册表与规格（3.4.2）
# ==========================================================================
def test_registry_registers_exactly_the_four_enabled_tools() -> None:
    r = rig(world())
    assert {s.tool_id for s in r.registry.list_tools()} == set(act.ORGANISM_TOOLS)
    assert act.ORGANISM_TOOLS == ("organism.search", "organism.move",
                                  "organism.eat", "organism.rest")
    r.close()


def test_reproduce_has_a_spec_but_is_not_registered() -> None:
    """协议形状先定死，闸门后开 —— 启用时不用返工。"""
    assert "organism.reproduce" in act.TOOL_SPECS
    assert "organism.reproduce" in act.DISABLED_TOOLS
    assert "organism.reproduce" not in act.ORGANISM_TOOLS


def test_reproduce_is_tool_not_found() -> None:
    r = rig(world())
    r.sync_view()
    verdict, _ = r.run("organism.reproduce")
    assert verdict.code == "TOOL_NOT_FOUND", verdict.model_dump()
    r.close()


def test_unknown_tool_is_tool_not_found() -> None:
    r = rig(world())
    verdict, _ = r.run("organism.teleport")
    assert verdict.code == "TOOL_NOT_FOUND"
    r.close()


def test_every_enabled_action_maps_to_a_life_behavior() -> None:
    from life.config import BEHAVIOR_SPECS

    assert set(act.ACTION_TO_LIFE_BEHAVIOR) == set(act.ORGANISM_TOOLS)
    for tool_id, behavior in act.ACTION_TO_LIFE_BEHAVIOR.items():
        assert behavior in BEHAVIOR_SPECS, f"{tool_id} → 不存在的行为 {behavior}"
    assert act.FALLBACK_BEHAVIOR in BEHAVIOR_SPECS


def test_only_move_and_eat_declare_a_target_parameter() -> None:
    """`search` / `rest` 没有 target —— 所以 `instantiate_arguments` 必须给空 dict。"""
    with_target = {tid for tid, spec in act.TOOL_SPECS.items()
                   if any(p.name == "target" for p in spec.parameters)}
    assert with_target == {"organism.move", "organism.eat"}


def test_organism_act_is_a_whitelisted_permission() -> None:
    """**回归锁**（踩过的坑）。

    `normalize_permissions()` 会**静默丢弃**不在 `ALL_PERMISSIONS` 里的标签。
    第一次实现时 `"organism.act"` 没进白名单 → `granted` 变空集 →
    4 个动作**全部** `PERMISSION_DENIED`，而且没有任何报错提示。
    """
    from ldm.tools.capability import ALL_PERMISSIONS, normalize_permissions

    assert act.PERMISSION_ACT in ALL_PERMISSIONS
    assert normalize_permissions(act.ORGANISM_PERMISSIONS) == {act.PERMISSION_ACT}


def test_target_type_mapping_only_gained_organism_entries() -> None:
    """**纯加法锁**：`TARGET_TYPE_BY_TOOL` 的旧 4 条一字未动。"""
    from ldm.model.decision_model import TARGET_TYPE_BY_TOOL

    assert TARGET_TYPE_BY_TOOL["filesystem.list"] == ("directory",)
    assert TARGET_TYPE_BY_TOOL["filesystem.stat"] == ("file", "directory")
    assert TARGET_TYPE_BY_TOOL["filesystem.read"] == ("file",)
    assert TARGET_TYPE_BY_TOOL["process.inspect"] == ("process",)
    assert TARGET_TYPE_BY_TOOL["organism.move"] == ("location",)
    assert TARGET_TYPE_BY_TOOL["organism.eat"] == ("food",)
    # 刻意不列 ⇒ decode_batch 里 allowed = [] ⇒ target 掩成全空
    for t in ("organism.search", "organism.rest", "organism.reproduce"):
        assert t not in TARGET_TYPE_BY_TOOL, t


def test_the_two_target_type_tables_agree_on_every_organism_tool() -> None:
    """**跨层一致性锁**：两张同名 `TARGET_TYPE_BY_TOOL` 必须给出同一答案。

    ```
    ldm/model/decision_model.py   ← 解码掩码（模型**能给**什么 target）
    bridge/actions.py             ← 校验白名单（世界**接受**什么 target）
    ```

    两边**没有 import 关系**（`ldm` 不许反向依赖 `bridge`），所以只能靠测试锁住。

    ⚠️ 两边的"无 target"写法是**相反**的，这是最容易踩的地方：

    ```
    LDM 侧：**省略键**   → TARGET_TYPE_BY_TOOL.get(tool) is None → allowed = [] → 不给 target
    bridge 侧：**显式 ()** → spec.target_types == []              → Validator 不查类型
    ```

    漂移的后果（两种都**静默**）：

    ```
    LDM 侧漏一条  → 模型永远不给这个工具选 target → target_id=None
                    → move/eat 直接 ToolError → 回退 idle → **能力凭空消失**
    bridge 侧漏一条 → Validator 不查类型 → 非法类型目标穿过校验，
                    在 handler 里才变成 success=False
                    → 把 3.4「缺口 1」的修复悄悄退回两层
    ```

    所以两边都要"同一个工具、同一组类型"，且**都不许只改一边**。
    """
    from ldm.model.decision_model import TARGET_TYPE_BY_TOOL as LDM_TYPES

    ldm_side = {t: tuple(LDM_TYPES.get(t, ())) for t in act.ORGANISM_TOOLS}
    bridge_side = {t: tuple(act.TARGET_TYPE_BY_TOOL[t]) for t in act.ORGANISM_TOOLS}

    assert ldm_side == bridge_side, (
        "两张 TARGET_TYPE_BY_TOOL 漂移了 —— 解码与校验对不上。\n"
        f"  LDM 侧（省略键 = 无 target）: {ldm_side}\n"
        f"  bridge 侧（() = 无 target）: {bridge_side}")
    # 顺带钉住"确实有工具是带 target 的"，否则上面那条可能退化成 4 个空元组比较
    assert any(bridge_side.values()), "没有任何 organism 工具声明 target 类型了"
    assert "organism.move" in bridge_side and "organism.eat" in bridge_side


# ==========================================================================
# 二、参数实例化（`handler(**arguments)` 拿不到 target_id）
# ==========================================================================
def test_instantiate_arguments_maps_target_id_to_target() -> None:
    env = world()
    assert act.instantiate_arguments("organism.eat", "food:000017", env.state) == {
        "target": "food:000017"}
    assert act.instantiate_arguments("organism.move", "location:zone_03",
                                     env.state) == {"target": "location:zone_03"}


def test_instantiate_arguments_is_empty_for_tools_without_a_target_param() -> None:
    env = world()
    for tid in ("organism.search", "organism.rest"):
        assert act.instantiate_arguments(tid, "food:000017", env.state) == {}, tid


def test_instantiate_arguments_ignores_unknown_tool_and_missing_target() -> None:
    env = world()
    assert act.instantiate_arguments("organism.reproduce", "x:1", env.state) == {}
    assert act.instantiate_arguments("organism.eat", None, env.state) == {}
    assert act.instantiate_arguments("organism.eat", "", env.state) == {}


def test_undeclared_argument_is_rejected() -> None:
    """多给一个键就是错 —— `Validator._check_params` 拒绝未声明的参数。"""
    r = rig(world())
    d = Decision(action_type="tool_call", tool_id="organism.rest",
                 arguments={"target": "food:000001"})
    verdict = r.validator.validate(d)
    assert verdict.code == "INVALID_PARAMS", verdict.model_dump()
    assert "undeclared" in verdict.reason
    r.close()


def test_missing_required_target_is_invalid_params() -> None:
    r = rig(world())
    d = Decision(action_type="tool_call", tool_id="organism.move", arguments={})
    verdict = r.validator.validate(d)
    assert verdict.code == "INVALID_PARAMS", verdict.model_dump()
    assert "missing required argument 'target'" in verdict.reason
    r.close()


def test_wrong_argument_type_is_invalid_params() -> None:
    r = rig(world())
    d = Decision(action_type="tool_call", tool_id="organism.eat",
                 arguments={"target": 17})
    verdict = r.validator.validate(d)
    assert verdict.code == "INVALID_PARAMS", verdict.model_dump()
    r.close()


# ==========================================================================
# 三、动作效果（真的穿过 Executor）
# ==========================================================================
def test_search_raises_knowledge_and_costs_energy() -> None:
    r = rig(world(ticks=5))
    r.sync_view()
    rec = r.rec
    e0, k0 = rec.energy, rec.knowledge
    verdict, obs = r.run("organism.search")
    assert verdict.ok and obs.success, obs.error
    assert obs.data["life_behavior"] == "adapt"
    assert rec.knowledge > k0
    assert rec.energy < e0
    assert obs.data["activity"] == pytest.approx(0.5)
    r.close()


def test_rest_maps_to_idle_not_recover() -> None:
    """**裁定 3**：`REST → life.idle`，不再映射 `recover`。

    `recover` 是"消耗资源换健康"（+1.90 health / -1.60 energy），**不是休息**。

    但语义要写准：`life.idle` 自带 `+0.10 health` —— 所以 REST **仍会产生轻微
    health 增益**。这不是 bug，是既有 `life` 规则（本次不解冻 `life/`）。

    见 `bridge/actions.py` 模块 docstring 与计划 §21.10。
    """
    r = rig(world(ticks=5))
    r.sync_view()
    rec = r.rec
    rec.health = 50.0
    e0 = rec.energy
    verdict, obs = r.run("organism.rest")
    assert verdict.ok and obs.success, obs.error

    assert obs.data["life_behavior"] == "idle"          # 不再是 recover
    assert rec.health > 50.0                            # 仍有轻微增益
    assert rec.health - 50.0 < 0.5                      # 但**不是** recover 的大补（+1.90）
    assert e0 - rec.energy < 1.5                        # 能量代价也远小于 recover（-1.60）
    assert obs.data["activity"] == pytest.approx(0.10)  # idle 是最低活动
    r.close()


def test_no_enabled_action_maps_to_recover_any_more() -> None:
    """裁定 3 之后，`recover` 在 Digital Organism 里**没有动作入口**。

    它没有消失（`life` 里还在，`BEHAVIOR_SPECS` 里还是 +1.90），
    只是不再被任何 organism 动作触发 —— 与 `change_strategy` 同一处境。
    以后真要治疗，新增 `RECOVER` 动作，**不复用 `REST`**（用户原话）。
    """
    assert "recover" not in act.ACTION_TO_LIFE_BEHAVIOR.values()
    assert act.ACTION_TO_LIFE_BEHAVIOR["organism.rest"] == "idle"
    assert "recover" in BEHAVIOR_SPECS, "life 里应当还在 —— 我们没动 life/"


def test_move_changes_location_and_reports_it() -> None:
    r = rig(world(ticks=5))
    obs = r.sync_view()
    rec = r.rec
    before = rec.location
    other = [z for z in obs.nearby.locations if z != before][0]
    verdict, result = r.run("organism.move", zones.zone_entity_id(other))
    assert verdict.ok and result.success, result.error
    assert result.data["life_behavior"] == "hide"
    assert result.data["moved_to"] == other
    assert rec.location == other
    r.close()


def test_move_does_not_change_the_world_beyond_the_organism() -> None:
    r = rig(world(ticks=5))
    obs = r.sync_view()
    st = r.env.state
    food_before = dict(st.resources)
    proc_before = dict(st.sandbox_processes)
    other = [z for z in obs.nearby.locations if z != r.rec.location][0]
    r.run("organism.move", zones.zone_entity_id(other))
    assert st.resources == food_before
    assert st.sandbox_processes == proc_before
    r.close()


def test_eat_removes_the_food_and_gains_its_energy() -> None:
    r = rig(world(ticks=5))
    obs = r.sync_view()
    rec = r.rec
    target = obs.nearby.food[0]
    obj_id = f"{FOOD_TYPE}_{target.split(':', 1)[1]}"
    food = r.env.state.resources[obj_id]
    before_energy, before_count = rec.energy, len(r.env.state.resources)

    verdict, result = r.run("organism.eat", target)
    assert verdict.ok and result.success, result.error
    assert result.data["life_behavior"] == "consume"
    assert result.data["food_id"] == obj_id
    assert result.data["food_energy"] == food.energy
    # 计划 §3 C5：能量增量 = food.energy - metabolism
    assert result.data["energy_delta"] == pytest.approx(
        round(food.energy - ORG_CFG.metabolism, 4))
    assert rec.energy == pytest.approx(before_energy + food.energy - ORG_CFG.metabolism)
    assert obj_id not in r.env.state.resources          # 真的从世界移除了
    assert len(r.env.state.resources) == before_count - 1
    assert r.env.state.reclaimed["food_eaten"] == 1
    r.close()


def test_eat_recomputes_hunger() -> None:
    r = rig(world(ticks=5))
    obs = r.sync_view()
    rec = r.rec
    h0 = rec.hunger
    r.run("organism.eat", obs.nearby.food[0])
    assert rec.hunger < h0
    assert rec.hunger == bo.hunger_of(rec.energy)
    r.close()


def test_eat_clamps_energy_at_the_max() -> None:
    r = rig(world(ticks=5))
    obs = r.sync_view()
    rec = r.rec
    rec.energy = ORG_CFG.energy_max - 0.5
    target = max(obs.nearby.food,
                 key=lambda f: r.env.state.resources[
                     f"{FOOD_TYPE}_{f.split(':', 1)[1]}"].energy)
    verdict, result = r.run("organism.eat", target)
    assert verdict.ok and result.success
    assert rec.energy == pytest.approx(ORG_CFG.energy_max)
    r.close()


def test_action_effect_carries_the_life_behavior() -> None:
    """效果的形状固定：`life_behavior` / `activity` / `energy_delta` 三件套。"""
    for tool_id in ("organism.search", "organism.rest"):
        r = rig(world(ticks=5))
        r.sync_view()
        _, obs = r.run(tool_id)
        assert obs.success
        assert {"life_behavior", "activity", "energy_delta"} <= set(obs.data)
        assert obs.data["life_behavior"] == act.ACTION_TO_LIFE_BEHAVIOR[tool_id]
        r.close()


# ==========================================================================
# 四、拒绝路径
# ==========================================================================
def test_move_to_a_zone_outside_the_view_is_rejected() -> None:
    """zone 存在、类型也对，但不在视野里 → **handler** 层拦下。

    `Validator` 管**存在性 + 目标类型**；"在不在视野里"是策略/世界的运行时约束，
    留在 handler。三层各管一段，见 `test_move_with_a_non_location_target_is_invalid_target`。
    """
    r = rig(world(ticks=5))
    obs = r.sync_view()
    far = [z for z in r.env.cfg.locations if z not in obs.nearby.locations][0]
    r.manager.upsert_entity(zones.zone_entity(far))       # 故意让它"存在"
    verdict, result = r.run("organism.move", zones.zone_entity_id(far))
    assert verdict.ok, "存在性检查应当放行"
    assert not result.success
    assert "not in view" in result.error
    assert r.rec.location != far, "被拒绝的动作不得改状态"
    r.close()


def test_move_with_a_non_location_target_is_invalid_target() -> None:
    """**3.4 验收补口**：类型不符的目标由 `Validator` 直接判 `INVALID_TARGET`。

    以前是"存在性放行 → handler 才发现类型错"，模型拿到的是 `success=False`
    + 一句自然语言 error —— 对训练/评测没有结构化反馈。
    现在 `ToolSpec.target_types=["location"]` 让校验在**执行之前**拦下。
    """
    r = rig(world(ticks=5))
    obs = r.sync_view()
    food_target = obs.nearby.food[0]
    verdict, result = r.run("organism.move", food_target)
    assert not verdict.ok
    assert verdict.code == "INVALID_TARGET"
    assert "expects target type" in verdict.reason
    assert result is None, "校验没过就不该进 Executor"
    r.close()


def test_eat_with_a_non_food_target_is_invalid_target() -> None:
    r = rig(world(ticks=5))
    obs = r.sync_view()
    here = zones.zone_entity_id(r.rec.location)
    verdict, result = r.run("organism.eat", here)
    assert not verdict.ok
    assert verdict.code == "INVALID_TARGET"
    assert "expects target type" in verdict.reason
    assert result is None
    r.close()


def test_every_organism_tool_declares_its_target_type() -> None:
    """`TARGET_TYPE_BY_TOOL` 必须**覆盖每个** organism 工具，且与 `ToolSpec` 一致。

    漏一个 → 那个工具的类型校验就悄悄退回到 handler 层（静默失败）。
    """
    from ldm.world.entity import Entity  # noqa: F401  （仅为可读性，实际用字符串）

    assert set(act.TARGET_TYPE_BY_TOOL) == set(act.TOOL_SPECS)
    for tid, types in act.TARGET_TYPE_BY_TOOL.items():
        spec = act.TOOL_SPECS[tid]
        assert list(types) == spec.target_types, tid
        # 声明了 target 参数的工具必须**至少**约束一种类型，否则约束形同虚设
        declares_target = any(p.name == "target" for p in spec.parameters)
        assert declares_target == bool(types), (
            f"{tid}: with_target={declares_target} 与 target_types={types} 不自洽")


def test_target_types_match_the_real_entity_types() -> None:
    """声明的类型必须是状态库里真实存在的类型（写错字符串 = 静默失效）。"""
    from soft_environment.adapters.entity_adapter import FOOD_TYPE, ORGANISM_TYPE, PROCESS_TYPE

    known = {FOOD_TYPE, PROCESS_TYPE, ORGANISM_TYPE, zones.LOCATION_TYPE}
    for tid, types in act.TARGET_TYPE_BY_TOOL.items():
        assert set(types) <= known, f"{tid} 声明了不存在的实体类型 {set(types) - known}"


def test_eat_a_food_outside_the_view_is_rejected() -> None:
    r = rig(world(ticks=5))
    obs = r.sync_view()
    visible = set(obs.nearby.food)
    outside = next(fid for fid in r.env.state.resources
                   if entity_id(FOOD_TYPE, fid) not in visible)
    target = entity_id(FOOD_TYPE, outside)
    r.manager.upsert_entity(Entity(**{
        "id": target, "type": FOOD_TYPE, "attributes": {}}))
    verdict, result = r.run("organism.eat", target)
    assert verdict.ok
    assert not result.success
    assert "not in view" in result.error
    r.close()


def test_missing_food_is_invalid_target() -> None:
    r = rig(world(ticks=5))
    r.sync_view()
    verdict, _ = r.run("organism.eat", "food:999999")
    assert verdict.code == "INVALID_TARGET", verdict.model_dump()
    r.close()


def test_permission_denied_without_the_organism_act_grant() -> None:
    r = rig(world(ticks=5), grants=())
    r.sync_view()
    verdict, _ = r.run("organism.search")
    assert verdict.code == "PERMISSION_DENIED", verdict.model_dump()
    assert "organism.act" in verdict.reason
    r.close()


def test_a_dead_organism_cannot_act() -> None:
    r = rig(world(ticks=5))
    r.sync_view()
    r.rec.alive = False
    verdict, result = r.run("organism.search")
    assert verdict.ok, "存活与否不在 Validator 的检查清单里"
    assert not result.success
    assert "not alive" in result.error
    r.close()


def test_resolve_actor_returns_none_for_a_missing_organism() -> None:
    env = world()
    b = act.ActorBinding(state=env.state, organism_id="org_999999", cfg=env.cfg)
    assert act.resolve_actor(b) is None


def test_fallback_is_life_idle() -> None:
    r = rig(world(ticks=5))
    r.sync_view()
    rec = r.rec
    e0 = rec.energy
    effect = act.apply_fallback(r.binding)
    assert effect["life_behavior"] == "idle"
    assert effect["fallback"] is True
    assert rec.energy < e0
    r.close()


def test_fallback_on_a_dead_organism_is_a_noop() -> None:
    r = rig(world(ticks=5))
    r.rec.alive = False
    assert act.apply_fallback(r.binding)["skipped"] == "dead"
    r.close()


# ==========================================================================
# 五、3.4.3：suspicion 用真值 monitor
# ==========================================================================
def test_suspicion_uses_the_truth_monitor_not_the_jittered_one() -> None:
    """**3.4.3 的硬规则**。

    ```
    真实环境 ──▶ truth monitor ──▶ suspicion 更新
    真实环境 ──▶ jitter        ──▶ 只进 Observation
    ```

    这条测试有两半：前半证明用的是真值，后半证明"用 jittered 会不一样"——
    否则这个断言是空转的（jitter 恰好为 0 时它也会过）。
    """
    env = world(ticks=5)
    b = act.ActorBinding(state=env.state, organism_id=next(iter(env.state.organisms)),
                         cfg=env.cfg)
    rec = env.state.organisms[b.organism_id]
    s0 = rec.suspicion
    activity = 0.5

    truth = bh.truth_host_state(env.state, rec, cfg=env.cfg)
    jittered = bh.project_host_state(env.state, rec, cfg=env.cfg,
                                     jitter_amplitude=bh.DEFAULT_JITTER_AMPLITUDE)
    assert truth.monitor != jittered.monitor, "前置条件：jitter 必须真的非零"

    got = act.advance_suspicion(env.state, rec, cfg=env.cfg, activity=activity)
    expected = bh.update_suspicion(
        s0, monitor=truth.monitor, activity=activity, risk=rec.stress,
        evasion=rec.adaptation * ORG_CFG.adaptation_evasion)
    wrong = bh.update_suspicion(
        s0, monitor=jittered.monitor, activity=activity, risk=rec.stress,
        evasion=rec.adaptation * ORG_CFG.adaptation_evasion)

    assert got == pytest.approx(expected)
    assert got != pytest.approx(wrong), "用了 jittered monitor —— 违反 3.4.3"
    assert rec.suspicion == got, "advance_suspicion 必须写回 rec"


def test_suspicion_update_uses_the_life_formula() -> None:
    """逐字对应 `life/host.py::HostSim.step` 的那三行（去掉 regime / 重启）。"""
    from life.host import clamp

    s0, monitor, activity, risk, evasion = 0.3, 0.5, 0.8, 0.2, 0.1
    k, decay = OrganismConfig().detect_k, OrganismConfig().detect_decay
    effective = monitor * (1.0 - evasion)
    manual = clamp(s0 + effective * (activity + risk) * k
                   - (1.0 - effective) * decay, 0.0, 1.5)
    got = bh.update_suspicion(s0, monitor=monitor, activity=activity,
                              risk=risk, evasion=evasion)
    assert got == pytest.approx(manual)


def test_suspicion_is_clamped_to_the_life_upper_bound() -> None:
    got = bh.update_suspicion(1.49, monitor=1.0, activity=1.0, risk=1.0)
    assert got == pytest.approx(bh.SUSPICION_MAX)


# ==========================================================================
# 裁定 2：死亡判定（Phase 4-B）
# ==========================================================================
def _live_rec(env: SoftEnvironment):
    """取世界里的那个个体（保证 energy/health 都在活着的范围里）。"""
    rec = env.state.organisms[next(iter(env.state.organisms))]
    rec.energy = 50.0
    rec.health = 100.0
    rec.alive = True
    rec.death_cause = None
    return rec


def _events(env: SoftEnvironment, kind: str) -> list[dict]:
    return [e for e in env.state.events if e["event"] == kind]


def test_death_causes_are_exactly_the_three_the_user_named() -> None:
    """死因**只有三条**，名字由用户定案（裁定 2）。"""
    assert act.DEATH_CAUSES == ("STARVATION", "HEALTH_ZERO", "AGE_LIMIT")


def test_health_zero_is_declared_but_currently_unreachable() -> None:
    """`HEALTH_ZERO` 是**合法终态**，但当前世界规则下**打不出来**（用户 2026-09-21 裁定）。

    这是**实验结论**，不是待修 bug。理由必须是**结构性**的，不是"碰巧没跑到"：

    1. `health` 只由动作规格 `spec.health` 改变（`life/organism.py::step`）；
    2. 唯一"扣得比 `idle` 补得还多"的动作是 `replicate`(-0.60)，而它**未启用**；
    3. 剩下能扣的 `adapt`(-0.04) / `consume`(-0.06) 量级上被 `idle`(+0.10) 盖过。

    实测（`population=1`，seed=0）：
      - 食物耗尽 → `energy` 先归零（tick 51），`health` 还有 97.96 → 只会走 `STARVATION`
      - 食物充足 20000 tick → `health` 只在 96~100 震荡，从不趋向 0

    用户明令：**不通过人为增加被动扣血解决** —— 加 `每 tick -0.01 health`
    只会让 `health` 变成一个人工死亡计时器。触发机制延后到真正设计"伤害来源"时
    （环境扰动 / 危险行为 / 真实资源事故 / 攻击 → `damage` → `health` → 0）。

    ⚠️ 本测试是**绊线**：以后真加了伤害来源，它会失败。那时应当**有意识地**
    把 `DEATH_HEALTH_ZERO_CURRENTLY_UNREACHABLE` 翻成 False 并改写本测试，
    而不是随手改断言。
    """
    assert act.DEATH_HEALTH_ZERO in act.DEATH_CAUSES              # 声明为合法终态
    assert act.DEATH_HEALTH_ZERO_CURRENTLY_UNREACHABLE is True    # 但当前不可达

    enabled = set(act.ACTION_TO_LIFE_BEHAVIOR.values())
    idle_heal = BEHAVIOR_SPECS[act.FALLBACK_BEHAVIOR].health
    assert idle_heal > 0.0, "idle 不再是净治疗 —— 这条推理的前提变了"

    # 唯一扣得比 idle 补得还多的行为，只有 replicate
    strong_drains = [name for name, spec in BEHAVIOR_SPECS.items()
                     if spec.health < 0.0 and -spec.health > idle_heal]
    assert strong_drains == ["replicate"]
    assert "replicate" not in enabled, "replicate 一旦启用，HEALTH_ZERO 可能就可达了"


def test_the_old_death_threshold_is_now_a_threat_not_a_death() -> None:
    """**裁定 2 的字面落地**：同一个阈值，后果从"死亡"改成"环境威胁事件"。

    `suspicion >= 威胁线` 曾等于死亡（`DETECTED`）。现在：
    - 个体**不死**（`alive is True`、`death_cause is None`）
    - 发一条 `ORGANISM_DETECTED` 事件
    """
    env = world(ticks=5)
    rec = _live_rec(env)
    rec.suspicion = ORG_CFG.suspicion_death          # 1.00，正好触顶

    cause = act.check_and_apply_death(env.state, rec, cfg=env.cfg)

    assert cause is None, "怀疑度触顶不得判死"
    assert rec.alive is True
    assert rec.death_cause is None
    assert rec.flagged is True
    evs = _events(env, "ORGANISM_DETECTED")
    assert len(evs) == 1
    assert evs[0]["organism_id"] == rec.id
    assert evs[0]["threshold"] == env.cfg.organism_threat_suspicion


def test_the_threat_event_fires_once_not_every_tick() -> None:
    """威胁是**边沿事件**，不是每 tick 刷屏。"""
    env = world(ticks=5)
    rec = _live_rec(env)
    rec.suspicion = ORG_CFG.suspicion_death
    for _ in range(20):
        assert act.check_and_apply_death(env.state, rec, cfg=env.cfg) is None
    assert len(_events(env, "ORGANISM_DETECTED")) == 1


def test_life_cannot_smuggle_a_demoted_death_back_in() -> None:
    """**teeth**：`life.check_death` 会就地改写 `st.alive=False`。

    如果不显式挡住 write_back，死亡会从后门溜回来 —— 而且不报错。
    这条测试就是防那个后门。
    """
    env = world(ticks=5)
    rec = _live_rec(env)
    rec.suspicion = ORG_CFG.suspicion_death

    # 直接证明 `life` 在这个状态下**确实**想让它死
    host = bh.truth_host_state(env.state, rec, cfg=env.cfg)
    st = bo.to_life_state(rec)
    assert act._ORGANISM.check_death(st, host, ORG_CFG.suspicion_death) == "DETECTED"
    assert st.alive is False

    # 世界裁定：不算死
    act.check_and_apply_death(env.state, rec, cfg=env.cfg)
    assert rec.alive is True
    assert rec.death_cause is None


def test_no_death_and_no_threat_below_the_threshold() -> None:
    env = world(ticks=5)
    rec = _live_rec(env)
    rec.suspicion = ORG_CFG.suspicion_death - 0.01
    assert act.check_and_apply_death(env.state, rec, cfg=env.cfg) is None
    assert rec.alive is True
    assert rec.flagged is False
    assert _events(env, "ORGANISM_DETECTED") == []


def test_starvation_is_renamed_to_the_world_vocabulary() -> None:
    """`life` 叫 `STARVED`，世界叫 `STARVATION` —— 桥接层是唯一翻译点。"""
    env = world(ticks=5)
    rec = _live_rec(env)
    rec.energy = 0.0
    cause = act.check_and_apply_death(env.state, rec, cfg=env.cfg)
    assert cause == act.DEATH_STARVATION == "STARVATION"
    assert rec.alive is False and rec.death_cause == "STARVATION"
    assert len(_events(env, "ORGANISM_DIED")) == 1


def test_health_zero_is_renamed_to_the_world_vocabulary() -> None:
    env = world(ticks=5)
    rec = _live_rec(env)
    rec.health = 0.0
    cause = act.check_and_apply_death(env.state, rec, cfg=env.cfg)
    assert cause == act.DEATH_HEALTH_ZERO == "HEALTH_ZERO"
    assert rec.death_cause == "HEALTH_ZERO"


def test_age_limit_kills_at_the_configured_lifespan() -> None:
    """`AGE_LIMIT` 是**新加的**世界法则 —— `life/` 里不存在 `lifespan`。"""
    env = SoftEnvironment.start(SoftEnvConfig(
        **{**CFG, "organism_lifespan": 10}))
    rec = _live_rec(env)
    rec.age = 9
    assert act.check_and_apply_death(env.state, rec, cfg=env.cfg) is None
    rec.age = 10
    assert act.check_and_apply_death(env.state, rec, cfg=env.cfg) == "AGE_LIMIT"
    assert rec.alive is False and rec.death_cause == "AGE_LIMIT"


def test_lifespan_is_off_by_default() -> None:
    """默认 `None` = 不限寿命。**这是"默认零影响"的要求** ——
    打开它会让已跑通的 1000-tick 闭环（age=1000 仍存活）当场改变。"""
    assert SoftEnvConfig().organism_lifespan is None
    env = world(ticks=5)
    rec = _live_rec(env)
    rec.age = 10 ** 7
    assert act.check_and_apply_death(env.state, rec, cfg=env.cfg) is None
    assert rec.alive is True


def test_starvation_outranks_the_age_limit() -> None:
    """能量/健康优先于寿命 —— 否则"饿死"会被"寿终"顶掉，台账会失真。"""
    env = SoftEnvironment.start(SoftEnvConfig(**{**CFG, "organism_lifespan": 10}))
    rec = _live_rec(env)
    rec.age, rec.energy = 10, 0.0
    assert act.check_and_apply_death(env.state, rec, cfg=env.cfg) == "STARVATION"


def test_the_threat_line_default_is_lifes_suspicion_death() -> None:
    """跨模块锁：世界的威胁线默认值必须等于 `life` 的致死线。

    `soft_environment` 不能 import `life`，所以只能写常量 —— 一致性靠这条测试。
    """
    from soft_environment.config import DEFAULT_THREAT_SUSPICION
    assert DEFAULT_THREAT_SUSPICION == ORG_CFG.suspicion_death == 1.00
    assert SoftEnvConfig().organism_threat_suspicion == ORG_CFG.suspicion_death


def test_suspicion_max_matches_bridge_host() -> None:
    """跨模块锁：`config.SUSPICION_MAX` 必须等于 `bridge.host.SUSPICION_MAX`。"""
    from soft_environment.config import SUSPICION_MAX
    assert SUSPICION_MAX == bh.SUSPICION_MAX


def test_config_rejects_a_threat_line_that_can_never_fire() -> None:
    """威胁线设到 `suspicion` 可达范围之上 = 一条**静默失效**的法则 → 必须拒绝。"""
    from soft_environment.config import SUSPICION_MAX
    with pytest.raises(ValueError, match="永远不会触发"):
        SoftEnvConfig(organism_threat_suspicion=SUSPICION_MAX + 0.01)
    with pytest.raises(ValueError, match="永远不会触发"):
        SoftEnvConfig(organism_threat_suspicion=0.0)


def test_config_rejects_a_degenerate_lifespan() -> None:
    with pytest.raises(ValueError, match="organism_lifespan"):
        SoftEnvConfig(organism_lifespan=0)


def test_death_check_does_not_touch_energy_or_health() -> None:
    env = world(ticks=5)
    b = act.ActorBinding(state=env.state, organism_id=next(iter(env.state.organisms)),
                         cfg=env.cfg)
    rec = env.state.organisms[b.organism_id]
    e0, h0 = rec.energy, rec.health
    act.check_and_apply_death(env.state, rec, cfg=env.cfg)
    assert (rec.energy, rec.health) == (e0, h0)


def test_advance_suspicion_is_monotone_under_activity() -> None:
    """活动度越高 → 累积越快（在 decay 打不过的时候）。"""
    env = world(ticks=5)
    oid = next(iter(env.state.organisms))
    b = act.ActorBinding(state=env.state, organism_id=oid, cfg=env.cfg)
    rec = env.state.organisms[oid]
    rec.suspicion = 0.5
    low = act.advance_suspicion(env.state, rec, cfg=env.cfg, activity=0.0)
    rec.suspicion = 0.5
    high = act.advance_suspicion(env.state, rec, cfg=env.cfg, activity=1.0)
    assert high > low


def test_action_does_not_change_the_world_rng() -> None:
    """动作链路一个随机数都不碰（与 loop 的同类测试呼应，但这里只看动作）。"""
    import pickle

    env = world(ticks=5)
    r = rig(env)
    r.sync_view()
    before = pickle.loads(env.snapshot())["rng_state"]
    r.run("organism.search")
    r.run("organism.rest")
    after = pickle.loads(env.snapshot())["rng_state"]
    assert before == after
    r.close()
