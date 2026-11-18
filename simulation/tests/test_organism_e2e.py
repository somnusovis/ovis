"""Phase 3.6 —— 单生物 E2E：挂载 / 驱动 / 行为链 / 状态闭合 / 死亡。

对应规格里的：

```
A1  Single Organism Actually Runs
A2  Action Chain Is Closed
A3  Trace Is Complete
A4  Death Is Terminal
第 4 节  attach_organism 语义
第 6 节  Decision → Action → Life 一一对应
第 7 节  action_cost 与 life 规格同源
第 8 节  brain_cost 由策略自报
第 9 节  state_delta 数学闭合
```

**不 mock。** 所有断言只读真实运行结果。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from soft_environment.config import NO_ORGANISM_FINGERPRINT, SoftEnvConfig
from soft_environment.environment import SoftEnvironment

from bridge import loop as bl
from simulation.engine import EngineConfig, SimulationEngine, read_life_trace
from simulation.tests._rig import (
    OrganismRig,
    eat_policy,
    move_policy,
    rest_policy,
    search_policy,
)

# `executed_action → life_behavior` 的**真实**对应表（来自 `bridge/actions.py`）
ACTION_TO_BEHAVIOR = {
    "organism.search": "adapt",
    "organism.move": "hide",
    "organism.eat": "consume",
    "organism.rest": "idle",
}


# ==========================================================================
# 第 4 节：attach_organism
# ==========================================================================
def test_an_empty_engine_has_no_organisms(tmp_path: Path) -> None:
    env = SoftEnvironment.start(SoftEnvConfig(seed=0, population=1,
                                              initial_food=16, initial_processes=8))
    eng = SimulationEngine(env, EngineConfig(out_dir=tmp_path))
    assert eng.organisms == []
    eng.run(5)
    # 没挂 runtime → 个体是 Phase 2a 的占位记录，不产生行为链
    assert all("decision" not in r for r in read_life_trace(tmp_path / "life_trace.jsonl"))


def test_attach_then_the_organism_is_really_driven(tmp_path: Path) -> None:
    """`empty engine → attach → step → 生物真的被驱动`。"""
    rig = OrganismRig(tmp_path)
    assert len(rig.engine.organisms) == 1
    assert rig.env.state.organisms[rig.organism_id].age == 0
    rig.step()
    assert rig.env.state.tick == 1
    assert rig.runtime.record.age == 1, "生物没被驱动"
    assert rig.runtime.steps, "没有 step 记录"
    rig.close()


def test_attaching_the_same_runtime_twice_is_idempotent(tmp_path: Path) -> None:
    """同一个对象再挂一次 → 静默忽略（幂等）。"""
    rig = OrganismRig(tmp_path)
    rig.engine.attach_organism(rig.runtime)
    assert len(rig.engine.organisms) == 1
    rig.run(5)
    assert rig.runtime.record.age == 5, "被驱动了两次"
    rig.close()


def test_two_runtimes_cannot_share_an_organism_id(tmp_path: Path) -> None:
    """**另一个** runtime 用同一个 oid → 必须报错，不能静默忽略。

    静默忽略 = 实验跑的不是你以为的那个策略。这是配置错误。
    """
    rig = OrganismRig(tmp_path)
    other = bl.OrganismRuntime(env=rig.env, organism_id=rig.organism_id,
                               policy=rest_policy)
    with pytest.raises(ValueError, match="organism_id"):
        rig.engine.attach_organism(other)
    assert len(rig.engine.organisms) == 1
    other.close()
    rig.close()


def test_organisms_view_is_read_only(tmp_path: Path) -> None:
    rig = OrganismRig(tmp_path)
    got = rig.engine.organisms
    got.clear()
    assert len(rig.engine.organisms) == 1, "外部改动了引擎内部列表"
    rig.close()


# ==========================================================================
# A1：Single Organism Actually Runs
# ==========================================================================
def test_a1_single_organism_really_runs_100_ticks(tmp_path: Path) -> None:
    """100 tick 的真实决策 / 动作 / life 行为 / 状态变化 —— 全是跑出来的。"""
    rig = OrganismRig(tmp_path)
    rig.run(100)
    rows = rig.rows()

    assert len(rows) == 100, "每 tick 一条"
    # 真实决策：tool_id 来自策略，不是测试预测的
    assert {r["decision"]["tool_id"] for r in rows} - {None}
    # 真实动作：全部通过了 Validator 与 Executor
    assert all(r["validation"]["ok"] for r in rows), "有校验失败"
    assert all(r["executed_action"] is not None for r in rows), "有没执行成功的"
    assert all(r["observation_result"]["success"] for r in rows)
    # 真实 life 行为
    assert {r["life_behavior"] for r in rows} <= set(ACTION_TO_BEHAVIOR.values())
    # 真实状态变化
    assert any(r["state_delta"]["energy"] != 0.0 for r in rows)
    assert rig.runtime.record.age == 100
    assert rig.runtime.record.alive is True
    rig.close()


def test_a1_every_tick_answers_the_seven_questions(tmp_path: Path) -> None:
    """每一 tick 都能回答规格 §5 列的那几个问题 —— 且答案来自真实运行。"""
    rig = OrganismRig(tmp_path)
    rig.run(100)
    for r in rig.rows():
        assert r["observation"]["self"]["location"]          # 在哪
        assert r["observation"]["nearby"]["location_count"] >= 1   # 看到什么
        assert r["decision"]["tool_id"]                      # 选了什么
        assert r["validation"]["ok"] is True                 # 校验通过？
        assert r["executed_action"] is not None              # 执行了什么
        assert r["life_behavior"] is not None                # 映射到哪个 life 行为
        assert isinstance(r["state_delta"]["energy"], float)  # energy 变化
        assert isinstance(r["state_delta"]["health"], float)  # health 变化
        assert isinstance(r["suspicion"], float)             # suspicion
        assert r["alive"] is True                            # 死没死
    rig.close()


def test_a1_ticks_advance_one_per_step(tmp_path: Path) -> None:
    rig = OrganismRig(tmp_path)
    for expected in (1, 2, 3, 4, 5):
        rig.step()
        assert rig.env.state.tick == expected
        assert rig.runtime.record.age == expected
    rig.close()


# ==========================================================================
# A2：Action Chain Is Closed
# ==========================================================================
@pytest.mark.parametrize("policy,tool_id", [
    (search_policy, "organism.search"),
    (move_policy, "organism.move"),
    (eat_policy, "organism.eat"),
    (rest_policy, "organism.rest"),
])
def test_a2_each_action_passes_the_whole_chain(tmp_path: Path,
                                               policy, tool_id: str) -> None:
    """四类动作都必须**真的**穿过 Validator → Executor → life 行为。

    注入的策略只产出决策；它改不了状态 —— 效果只可能来自 `life`。
    """
    rig = OrganismRig(tmp_path, policy=policy)
    rig.run(3)
    rows = rig.rows()
    assert rows
    for r in rows:
        assert r["decision"]["tool_id"] == tool_id
        assert r["validation"]["ok"] is True
        assert r["executed_action"] == tool_id
        assert r["life_behavior"] == ACTION_TO_BEHAVIOR[tool_id]
        assert r["observation_result"]["success"] is True
    rig.close()


def test_a2_the_default_policy_covers_three_of_four_actions(tmp_path: Path) -> None:
    """默认规则策略在**默认世界**里自然覆盖 `search / eat / rest`；`move` 需要强制。

    R4 之后 `move` 有两条触发路径（`bridge/needs.py`），默认世界里都不成立：
    本地食物不枯竭（资源分支假），`stress` 到不了 0.55（暴露分支假，实测上界 0.35 = 出生值）。
    """
    rig = OrganismRig(tmp_path)
    rig.run(600)
    used = {r["executed_action"] for r in rig.rows()}
    assert {"organism.search", "organism.eat", "organism.rest"} <= used, used
    assert "organism.move" not in used
    rig.close()


def test_a2_executed_action_and_life_behavior_are_one_to_one(tmp_path: Path) -> None:
    """`executed_action → life_behavior` 必须是**真实一一对应**，不能有别的映射。"""
    rig = OrganismRig(tmp_path)
    rig.run(300)
    seen = {(r["executed_action"], r["life_behavior"]) for r in rig.rows()}
    assert seen
    for action, behavior in seen:
        assert ACTION_TO_BEHAVIOR[action] == behavior, (action, behavior)
    rig.close()


def test_a2_bridge_does_not_compute_its_own_energy_delta(tmp_path: Path) -> None:
    """**bridge 只做适配，不算效果。**

    判据：`state_delta.energy` 必须精确等于 `life.Organism.step()` 自己的公式

    ```
    raw          = spec.energy + gain - cfg.metabolism
    gain         = spec.resource_gain * gain_mult * host.resource
                   * (1 + knowledge_gain_bonus * knowledge)
    energy_after = min(energy_max, energy_before + raw)
    ```

    对 `idle` / `hide` / `adapt` 来说 `resource_gain == 0` → `gain == 0`，
    所以 `raw == spec.energy - cfg.metabolism`（`idle` = -0.30-0.18 = -0.48）。

    **数字全部从 `life` 现算**，不写进测试 —— 否则就变成"复制数字"了。
    顺带把 `energy_max` 的**夹取**也一起验证了。
    """
    from life.config import BEHAVIOR_SPECS, OrganismConfig

    cfg = OrganismConfig()
    rig = OrganismRig(tmp_path, policy=rest_policy)
    rig.run(5)
    for r in rig.rows():
        spec = BEHAVIOR_SPECS["idle"]
        assert spec.resource_gain == 0.0, "前提变了：idle 开始有资源收益了"
        raw = r["energy_before"] + spec.energy - cfg.metabolism
        expected = min(cfg.energy_max, raw) - r["energy_before"]
        assert r["state_delta"]["energy"] == pytest.approx(expected, abs=1e-9)
    rig.close()


@pytest.mark.parametrize("policy,behavior", [
    (search_policy, "adapt"),
    (move_policy, "hide"),
    (rest_policy, "idle"),
])
def test_a2_health_delta_comes_only_from_the_life_spec(tmp_path: Path, policy,
                                                       behavior: str) -> None:
    """`health` 的唯一写入点是 `life` 的 `spec.health`（含 `health_max` 夹取）——
    bridge 不许加任何东西。

    这条把"3.4 裁定"（不让人工扣血混进来）钉在 E2E 层。

    ⚠️ 默认满血起跑，`min(100, 100 + spec.health) - 100 == 0.0` ——
    所以健康的 delta **本来就是 0**。这不是"health 没生效"，
    正是 `HEALTH_ZERO` 当前不可达的那个现象的 E2E 形态（§21.10）。
    """
    from life.config import BEHAVIOR_SPECS, OrganismConfig

    cfg = OrganismConfig()
    rig = OrganismRig(tmp_path, policy=policy)
    rig.run(3)
    spec = BEHAVIOR_SPECS[behavior]
    for r in rig.rows():
        raw = r["health_before"] + spec.health
        expected = min(cfg.health_max, raw) - r["health_before"]
        assert r["state_delta"]["health"] == pytest.approx(expected, abs=1e-9)
    rig.close()


def test_a2_health_stays_bounded_far_from_zero(tmp_path: Path) -> None:
    """没有伤害来源，`health` 被夹在一条**高位带**里 —— **打不到 0**（§21.10）。

    ⚠️ 措辞要准：**不是"health 不下降"**。`consume(-0.06)` / `adapt(-0.04)`
    本身带负 health，单个动作确实会掉血；但 `idle(+0.10)` 把它拉回来，
    加上 `health_max=100` 的夹取，净效果是**有界震荡**。

    实测（seed=0 / population=1 / 默认策略）：
    ```
      300 tick   health ∈ [98.92, 100.00]   净漂移 -1.00（起步满血，增益被夹掉）
     5000 tick   health ∈ [86.58, 100.00]   仍存活
    20000 tick   health ∈ [82.68, 100.00]   仍存活，age=20000
    ```
    这就是"`HEALTH_ZERO` 结构性不可达"在 E2E 层的形态 —— **是实验结论，不是 bug**。
    """
    rig = OrganismRig(tmp_path, every=100)
    rig.run(20000)
    rows = rig.rows()
    hs = [r["health_after"] for r in rows]
    assert min(hs) > 50.0, f"health 掉得太低：{min(hs)}"
    assert max(hs) <= 100.0
    assert rig.runtime.record.alive is True
    assert rig.runtime.record.death_cause is None
    assert all(r["death_cause"] != "HEALTH_ZERO" for r in rows)
    rig.close()


def test_a2_eating_uses_the_plan_c5_energy_rule(tmp_path: Path) -> None:
    """`eat` 的净能量 = `食物能量 - metabolism`（计划 §3 C5），**不是** `life` 的 `resource_gain`。

    这是**唯一**一处 bridge 显式覆盖 `life` 数值的地方，且是用户点名的口径
    （计划 §3 C5：`EAT: food.energy`）。它同样不许自己编数字：
    用的就是被吃掉那份食物的 `food_energy`。
    """
    from life.config import OrganismConfig

    cfg = OrganismConfig()
    rig = OrganismRig(tmp_path, policy=eat_policy)
    rig.run(1)
    r = rig.rows()[0]
    food_energy = r["observation_result"]["data"]["food_energy"]
    expected = min(cfg.energy_max,
                   r["energy_before"] + food_energy - cfg.metabolism) - r["energy_before"]
    assert r["state_delta"]["energy"] == pytest.approx(expected, abs=1e-9)
    assert r["state_delta"]["energy"] > 0.0, "吃一口应当净涨"
    rig.close()


# ==========================================================================
# A3：Trace Is Complete
# ==========================================================================
def test_a3_a_successful_action_has_a_complete_trace(tmp_path: Path) -> None:
    """任一成功动作，同 tick 必须能找到全套字段，且互相对应。"""
    rig = OrganismRig(tmp_path)
    rig.run(50)
    required = {"decision", "validation", "executed_action", "life_behavior",
                "energy_before", "energy_after", "health_before", "health_after",
                "state_delta", "observation_result", "observation"}
    for r in rig.rows():
        assert required <= set(r), sorted(required - set(r))
        assert r["observation_result"]["tool_id"] == r["executed_action"]
        assert r["decision"]["tool_id"] == r["executed_action"]
        assert r["life_behavior"] == ACTION_TO_BEHAVIOR[r["executed_action"]]
    rig.close()


def test_a3_field_names_are_the_existing_ones(tmp_path: Path) -> None:
    """字段名沿用现有实现，**不为"更漂亮"重命名**。"""
    rig = OrganismRig(tmp_path)
    rig.run(3)
    row = rig.rows()[0]
    # 3.5 定的名字，3.6 一个都没改
    for name in ("executed_action", "observation_result", "life_behavior",
                 "fallback", "energy_before", "energy_after", "health_before",
                 "health_after", "action_cost", "brain_cost", "state_delta",
                 "suspicion", "alive", "death_cause"):
        assert name in row, name
    # 2a 的名字也在
    for name in ("tick", "organism_id", "generation", "energy", "health",
                 "stress", "hunger", "age", "location"):
        assert name in row, name
    rig.close()


# ==========================================================================
# 第 7 / 8 节：action_cost / brain_cost
# ==========================================================================
@pytest.mark.parametrize("policy,tool_id,behavior", [
    (search_policy, "organism.search", "adapt"),
    (move_policy, "organism.move", "hide"),
    (eat_policy, "organism.eat", "consume"),
    (rest_policy, "organism.rest", "idle"),
])
def test_action_cost_equals_the_life_spec(tmp_path: Path, policy, tool_id: str,
                                          behavior: str) -> None:
    """`action_cost` 必须**等于** `life.BEHAVIOR_SPECS[behavior].energy` 的相反数。

    规格里那三个数字（eat 0.20 / search 1.05 / rest 0.30）**不写进测试**，
    而是从 `life` 现算 —— 否则就变成"复制数字"了。
    """
    from life.config import BEHAVIOR_SPECS

    rig = OrganismRig(tmp_path, policy=policy)
    rig.run(2)
    expected = -float(BEHAVIOR_SPECS[behavior].energy)
    for r in rig.rows():
        assert r["life_behavior"] == behavior
        assert r["action_cost"] == pytest.approx(expected, abs=1e-9)
    rig.close()


def test_brain_cost_is_reported_not_faked(tmp_path: Path) -> None:
    """规则策略的 `brain_cost` 就是 **0.0** —— 不为了"看起来像 AI"而伪造。"""
    rig = OrganismRig(tmp_path)
    rig.run(20)
    assert all(r["brain_cost"] == 0.0 for r in rig.rows())
    rig.close()


def test_brain_cost_flows_into_the_trace_when_a_policy_reports_it(
        tmp_path: Path) -> None:
    """策略自报的 `brain_cost` 必须原样进台账（并参与 `state_delta` 的审计链）。"""
    def costly(context: dict) -> dict:
        return {**bl.survive_policy(context), "brain_cost": 0.4}

    rig = OrganismRig(tmp_path, policy=costly)
    rig.run(5)
    rows = rig.rows()
    assert all(r["brain_cost"] == 0.4 for r in rows)
    # 它**不**进 state_delta —— `state_delta` 只描述生物自身状态。
    # 这一条是口径声明：3.6 不把计算成本偷偷算进 energy。
    assert all("brain_cost" not in r["state_delta"] for r in rows)
    rig.close()


# ==========================================================================
# 第 9 节：state_delta 数学闭合
# ==========================================================================
def test_state_delta_is_math_closed(tmp_path: Path) -> None:
    """`state_delta` 的**每一个**字段都必须与 before/after 数学一致。"""
    rig = OrganismRig(tmp_path)
    rig.run(200)
    rows = rig.rows()
    assert rows

    for r in rows:
        d = r["state_delta"]
        assert d["energy"] == pytest.approx(
            r["energy_after"] - r["energy_before"], abs=1e-6)
        assert d["health"] == pytest.approx(
            r["health_after"] - r["health_before"], abs=1e-6)
        # 旧字段是 after 的别名（同源，不是各算一份）
        assert r["energy"] == r["energy_after"]
        assert r["health"] == r["health_after"]
        # 位置变化是显式的，不混进数值差分
        assert d["moved"] == (d["location_from"] != d["location_to"])
        assert d["location_to"] == r["location"]
        assert d["age"] == 1
    rig.close()


def test_state_delta_contains_every_declared_field(tmp_path: Path) -> None:
    """字段集合钉死 —— 以后加字段必须同时更新这里（防止悄悄少记）。

    3.6 / 裁定 B 新增三个 `posture_*`：姿态与 `location` 同类（**不是数**），
    所以不进数值差分，而是另记 `from` / `to` / `changed`。
    """
    rig = OrganismRig(tmp_path)
    rig.run(3)
    assert set(rig.rows()[0]["state_delta"]) == {
        "energy", "health", "stress", "hunger", "age",
        "location_from", "location_to", "moved",
        "posture_from", "posture_to", "posture_changed",
    }
    rig.close()


def test_state_delta_before_after_chains_across_ticks(tmp_path: Path) -> None:
    """**跨 tick 闭合**：上一 tick 的 `after` 必须等于下一 tick 的 `before`。

    这一条比"单 tick 自洽"强 —— 它证明台账是**连续**的，中间没有丢状态。
    """
    rig = OrganismRig(tmp_path)
    rig.run(120)
    rows = rig.rows()
    for prev, cur in zip(rows, rows[1:]):
        assert cur["energy_before"] == prev["energy_after"], cur["tick"]
        assert cur["health_before"] == prev["health_after"], cur["tick"]
    rig.close()


# ==========================================================================
# A4：Death Is Terminal
# ==========================================================================
def test_a4_age_limit_death_is_terminal(tmp_path: Path) -> None:
    """`lifespan=5` → tick 5 死，`AGE_LIMIT`，且**最后一 tick 仍有完整台账**。"""
    rig = OrganismRig(tmp_path, organism_lifespan=5)
    rig.run(10)
    rows = rig.rows()

    assert len(rows) == 5, [r["tick"] for r in rows]
    assert [r["tick"] for r in rows] == [1, 2, 3, 4, 5]

    last = rows[-1]
    assert last["alive"] is False
    assert last["death_cause"] == "AGE_LIMIT"
    # 它确实做了最后一件事然后死 —— 不是凭空消失
    assert last["executed_action"] is not None
    assert last["life_behavior"] is not None
    assert last["energy_after"] is not None

    rec = rig.runtime.record
    assert rec.alive is False
    assert rec.death_cause == "AGE_LIMIT"
    rig.close()


def test_a4_dead_organism_takes_no_further_action(tmp_path: Path) -> None:
    """死后：没有新动作、没有能量变动、没有新行为台账、**不再被驱动**。

    ## Stage 3 变更（death ownership）

    Stage 3 之前，引擎会继续驱动死掉的 runtime，于是 `bridge` 的
    dead-skip 去重规则会补一条 `{"skipped": "dead"}` —— 所以这里曾断言
    `len(steps) == steps_at_death + 1`。

    Stage 3 把 dead organism 的 runtime 从**活跃驱动集合**里摘除
    （`SimulationEngine._prune_dead_runtimes`），所以：
    - `len(steps)` **不再增长**（连那条 skip 都不补）——
      断言改成 `== steps_at_death`；
    - 死因那一 tick 的**真实记录**仍然是最后一条（见 a4 的另一支测试）。

    去重契约本身没有删：它仍在 `bridge.loop` 里，由 `bridge/tests/test_loop`
    直接覆盖（那里不经过引擎的裁剪）。

    ⚠️ 语义上仍然是"死后零动作"—— 而且更强：不只是"动了但被跳过"，
    而是**根本不进入驱动名单**。
    """
    rig = OrganismRig(tmp_path, organism_lifespan=3)
    rig.run(3)
    rec = rig.runtime.record
    assert rec.alive is False

    frozen = rig.organism_state()
    rows_at_death = len(rig.rows())
    steps_at_death = len(rig.runtime.steps)

    rig.run(20)

    assert rig.organism_state() == frozen, "死后的状态被改动了"
    assert len(rig.rows()) == rows_at_death, "死后仍在写行为台账"
    # Stage 3：不再被驱动 → 既没有新动作，也没有新的 skip 记录。
    assert len(rig.runtime.steps) == steps_at_death, "死后仍被驱动"
    # 死亡那一条是这个 runtime 的最后一条（且它是真实记录，不是 skip）
    assert rig.runtime.steps[-1].get("skipped") is None
    assert rig.runtime.steps[-1]["alive"] is False
    rig.close()


def test_a4_dead_runtime_is_detached_from_driving(tmp_path: Path) -> None:
    """**Stage 3 的 death ownership**：死掉的个体从活跃驱动集合里摘除。

    ```
    WorldState.organisms        保留（历史生命档案，永久）
    Engine active runtimes      摘除（当前仍需执行的生命）
    ```
    """
    rig = OrganismRig(tmp_path, organism_lifespan=3)
    rig.run(3)
    assert rig.runtime.record.alive is False
    assert rig.engine.organisms == [], "死后 runtime 仍留在活跃集合里"
    assert rig.engine.detached_count == 1
    # 档案还在世界里 —— 摘除 runtime **不是**删除生物
    assert rig.organism_id in rig.env.state.organisms
    assert rig.env.state.organisms[rig.organism_id].death_cause == "AGE_LIMIT"
    rig.run(5)
    # 摘除是幂等的，不会重复计数
    assert rig.engine.detached_count == 1
    rig.close()


def test_a4_death_does_not_touch_the_world(tmp_path: Path) -> None:
    """生物死了，世界照常走 —— 世界不响应生物状态（法则十五）。"""
    rig = OrganismRig(tmp_path, organism_lifespan=3)
    rig.run(3)
    assert rig.runtime.record.alive is False
    t_before = rig.env.state.tick
    food_before = len(rig.env.state.alive_food())
    rig.run(20)
    assert rig.env.state.tick == t_before + 20
    assert rig.env.state.alive_food(), "世界停止产生了"
    assert food_before > 0
    rig.close()


def test_a4_the_death_tick_is_the_last_row_for_any_cause(tmp_path: Path) -> None:
    """死亡原因可以是任意合法值，但"最后一 tick 有完整台账"必须无条件成立。"""
    rig = OrganismRig(tmp_path, organism_lifespan=7)
    rig.run(15)
    rows = rig.rows()
    assert rows[-1]["alive"] is False
    assert rows[-1]["death_cause"] in {"STARVATION", "HEALTH_ZERO", "AGE_LIMIT"}
    assert rows[-1]["death_cause"] == "AGE_LIMIT"
    rig.close()


def test_a4_trace_fields_never_re_derives_from_the_step_buffer(tmp_path: Path) -> None:
    """**死后不得吐出陈旧台账** —— 即使 `steps` 被裁成有界缓冲。

    这条抓的是一个**不报错**的缺陷：`trace_fields()` 曾经从 `steps[-1]` 反推
    "这一 tick 有没有行为"。长跑必然要把 `steps` 改成有界缓冲（LDM 每行含完整
    observation/decision，体积不小）；一旦裁剪把"死后那条 skip 记录"挤掉，
    `steps[-1]` 就落回**死前那行真实记录** —— 死生物会在一个什么都没做的 tick 上，
    吐出"我搜索了并死于寿命"。

    这个缺陷不抛异常、不破坏任何既有测试，只在"长跑 + 有界缓冲"下显形。
    判据：裁掉尾部之后，`trace_fields()` 必须**仍然是 `None`**。

    ## Stage 3 变更（death ownership）

    Stage 3 之后引擎不再驱动死掉的 runtime，所以那句
    `rig.runtime.trace_fields() is None` 的**前置条件消失了** ——
    死后 `trace_fields()` 会保留**死亡那一 tick** 的行为链
    （那是真实发生过的最后一次行为，不是陈旧行；`_last_trace` 只在
    `_step_organism()` 里被清空，而没人再调它）。

    于是本测试改用**直接调用** `_step_organism()` 来复现原意的场景：
    "死后如果还被驱动一次，投影必须变成 None"。核心判据（**不从缓冲反推**）
    一个字没变，甚至更严格 —— 因为现在连"死后被驱动"这条路径也一并锁住了。
    """
    rig = OrganismRig(tmp_path, organism_lifespan=3)
    rig.run(3)
    assert rig.runtime.record.alive is False

    rig.runtime._step_organism()                 # 死后仍被驱动一次（模拟旧路径）
    assert rig.runtime.trace_fields() is None, "死后不该有行为链"

    # 模拟长跑必然要做的有界缓冲：把尾部那条 skip 记录裁掉
    rig.runtime.steps = rig.runtime.steps[:-1]
    assert rig.runtime.trace_fields() is None, \
        "裁剪 steps 后死生物吐出了陈旧台账 —— trace_fields 不该从缓冲反推"

    # 更极端：整个缓冲清空
    rig.runtime.steps = []
    assert rig.runtime.trace_fields() is None
    rig.close()


def test_a4_trace_fields_is_written_by_the_step_not_read_from_a_buffer() -> None:
    """**源码级锁**：`trace_fields()` 里不许出现 `self.steps`。

    上面的行为测试能抓住当前这个 bug，但抓不住"以后又改回反推"。
    这条把实现形状钉死：投影只能由 `_step_organism()` 当场写定（`_last_trace`）。
    """
    import inspect

    src = inspect.getsource(bl.OrganismRuntime.trace_fields)
    assert "self.steps" not in src, (
        "trace_fields 又从 steps 反推了 —— 缓冲一旦加上界就会吐出陈旧行")


def test_a4_dead_organism_stops_consuming_the_trace_and_its_state_is_frozen(
        tmp_path: Path) -> None:
    """死后长跑 50 tick：状态一个字节都不变，台账一行都不加。"""
    rig = OrganismRig(tmp_path, organism_lifespan=5)
    rig.run(5)
    frozen = rig.organism_state()
    assert frozen["alive"] is False and frozen["death_cause"] == "AGE_LIMIT"
    rows_at_death = len(rig.rows())
    tick_at_death = rig.env.state.tick

    rig.run(50)

    assert rig.env.state.tick == tick_at_death + 50, "世界该照常走"
    assert rig.organism_state() == frozen, "死生物的状态被改动了"
    assert len(rig.rows()) == rows_at_death, "死生物继续写了台账"
    rig.close()


# ==========================================================================
# A8：Legacy Path Zero Regression
# ==========================================================================
def test_a8_population_zero_fingerprint_is_unchanged(tmp_path: Path) -> None:
    """3.6 的全部改动都不得碰这个锚点。"""
    env = SoftEnvironment.start(SoftEnvConfig(seed=0, population=0,
                                              initial_food=16, initial_processes=8))
    SimulationEngine(env, EngineConfig(out_dir=tmp_path)).run(1000)
    assert env.state.organisms == {}
    assert env.fingerprint()[:16] == NO_ORGANISM_FINGERPRINT


def test_a8_the_legacy_path_with_organisms_is_unchanged(tmp_path: Path) -> None:
    """`population=3` 但**不挂 runtime** → 与 Phase 2a 逐字节同形（只有状态、没有行为链）。"""
    env = SoftEnvironment.start(SoftEnvConfig(seed=0, population=3,
                                              initial_food=16, initial_processes=8))
    eng = SimulationEngine(env, EngineConfig(out_dir=tmp_path))
    eng.run(50)
    rows = read_life_trace(tmp_path / "life_trace.jsonl")
    assert len(rows) == 150
    for r in rows:
        assert set(r) == {"tick", "organism_id", "generation", "energy", "health",
                          "stress", "hunger", "age", "location"}
    assert eng.organisms == []


def test_a8_verify_restore_still_matches() -> None:
    """纯软环境路径的确定性恢复未被破坏。"""
    from simulation.engine import verify_restore

    r = verify_restore(SoftEnvConfig(seed=5, population=0,
                                     initial_food=16, initial_processes=8),
                       ticks=200)
    assert r["match"] is True
    assert r["event_log_match"] is True


def test_a8_attaching_an_organism_is_fully_optional(tmp_path: Path) -> None:
    """**同一个引擎**：不挂生物 → 世界照跑；挂了 → 生物开始生活。

    证明"挂载"是一个**开关**，不是"引擎被改造成了生物引擎"。
    """
    env = SoftEnvironment.start(SoftEnvConfig(seed=0, population=1,
                                              initial_food=16, initial_processes=8))
    eng = SimulationEngine(env, EngineConfig(out_dir=tmp_path))
    eng.run(5)
    assert eng.organisms == []
    assert all("decision" not in r for r in read_life_trace(
        tmp_path / "life_trace.jsonl"))

    rig = OrganismRig(tmp_path / "with")
    rig.run(5)
    assert all("decision" in r for r in rig.rows())
    rig.close()
