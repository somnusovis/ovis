"""Phase 3.4.4 测试：第一条真正闭环。

**测试层 B（跨模块）**

```
Sensor 可见 zone  →  Entity Adapter  →  StateManager  →  Validator
```

**测试层 C（完整回路）**

```
Organism → Sensor → Decision → organism.search/move/eat/rest
        → Validator → Executor → Soft Environment → Observation → OrganismState
```

**测试层 D（回归）**

- `population=0` → `54e7f83aa72039a0`（唯一有效的跨阶段锚点）
- Q10 restore → MATCH（指纹 + 事件日志逐行）
- `life/` → CLEAN —— 由 `soft_environment/tests/test_budget.py::test_life_baseline_still_clean`
  用子进程锁住（那条测试是权威版本，这里不重复一份）。

⚠️ **`population=1` 的 fingerprint 不在这里断言。** 用户已明确：
"`population=1` 的 fingerprint 不需要保持旧值，因为 `OrganismRecord`
已经正式成为世界状态的一部分。" 钉死它等于造一个假契约 ——
Phase 4 一旦把 jitter 接进 `observe()`，它就必然变。
这里断言的是**确定性**（同输入同输出）与**可恢复性**，那才是真不变量。
"""

from __future__ import annotations

import pickle

import pytest

from soft_environment.config import NO_ORGANISM_FINGERPRINT, SoftEnvConfig
from soft_environment.environment import SoftEnvironment

from bridge import actions as act
from bridge import loop as bl
from bridge import organism as bo
from bridge import sensor as sn
from bridge import zones
from simulation.engine import verify_restore

# 唯一有效的跨阶段锚点（population=0 的世界里没有个体，Phase 3 碰不到它）。
# 值来自 `soft_environment.config` —— 单一真相源，随世界规则版本变更（裁定 4）。

CFG = dict(seed=0, population=1, initial_food=16, initial_processes=8)


# ==========================================================================
# 夹具
# ==========================================================================
def world(seed: int = 0, ticks: int = 0, population: int = 1) -> SoftEnvironment:
    env = SoftEnvironment.start(SoftEnvConfig(**{**CFG, "seed": seed,
                                                 "population": population}))
    if ticks:
        env.run(ticks)
    return env


def runtime(env: SoftEnvironment | None = None, *, ticks: int = 0, **kw
            ) -> bl.OrganismRuntime:
    env = env if env is not None else world()
    oid = next(iter(env.state.organisms))
    rt = bl.OrganismRuntime(env=env, organism_id=oid, **kw)
    if ticks:
        rt.run(ticks)
    return rt


def rng_state(env: SoftEnvironment):
    """RNG 状态的**公开**读法：它就在快照里（`snapshot()` 含 `rng_state`）。"""
    return pickle.loads(env.snapshot())["rng_state"]


def move_policy(context: dict) -> dict:
    """一直挪到别的 zone —— 用来显式覆盖 `organism.move`（默认策略从不触发它）。"""
    st = context["state"]
    here = st["observation"]["self"]["location"]
    others = [e for e in st["entities"]
              if e["type"] == "location"
              and (e.get("attributes") or {}).get("zone") != here]
    if not others:
        return {"action_type": "tool_call", "tool_id": "organism.rest",
                "target_id": None}
    return {"action_type": "tool_call", "tool_id": "organism.move",
            "target_id": others[0]["id"]}


def eat_policy(context: dict) -> dict:
    st = context["state"]
    foods = [e for e in st["entities"] if e["type"] == "food"]
    if not foods:
        return {"action_type": "tool_call", "tool_id": "organism.search",
                "target_id": None}
    best = max(foods, key=lambda e: float((e.get("attributes") or {}).get("energy", 0.0)))
    return {"action_type": "tool_call", "tool_id": "organism.eat",
            "target_id": best["id"]}


# ==========================================================================
# 一、测试层 B：视野 → 状态库 → Validator
# ==========================================================================
def test_the_runtime_refuses_an_unknown_organism() -> None:
    env = world()
    with pytest.raises(KeyError):
        bl.OrganismRuntime(env=env, organism_id="org_999999")


def test_visible_entities_reach_the_state_manager() -> None:
    rt = runtime(ticks=3)
    rec = rt.record
    obs = sn.observe(rt.state, rec, radius=rt.sensor_radius,
                     locations=rt.cfg.locations)
    for e in sn.visible_entities(rt.state, obs):
        assert rt.manager.get_entity(e["id"]) is not None, e["id"]
    rt.close()


def test_visible_zones_reach_the_state_manager() -> None:
    """3.4.1 要解决的硬问题 —— 每 tick 同步后 zone 必须可解析。"""
    rt = runtime(ticks=3)
    here = rt.record.location
    for z in sn.visible_locations(here, rt.cfg.locations, rt.sensor_radius):
        assert rt.manager.get_entity(zones.zone_entity_id(z)) is not None, z
    rt.close()


def test_the_organism_itself_is_in_the_state_manager() -> None:
    rt = runtime(ticks=3)
    assert rt.manager.get_entity(bo.organism_entity_id(rt.organism_id)) is not None
    rt.close()


def test_every_offered_target_is_resolvable_by_the_validator() -> None:
    """**层 B 的核心**：context 里给出的每个实体，`Validator` 都能解析。

    否则模型会挑到一个 `INVALID_TARGET` —— 那是"看得见但动不了"，
    是 3.4.1 之前 `organism.move` 的处境。
    """
    rt = runtime(ticks=5)
    rec = rt.record
    obs = sn.observe(rt.state, rec, radius=rt.sensor_radius, locations=rt.cfg.locations)
    entities = sn.visible_entities(rt.state, obs)
    assert entities, "视野里应当至少有 zone"
    from ldm.core.schemas.decision import Decision

    for e in entities:
        tool = "organism.eat" if e["type"] == "food" else "organism.move"
        if e["type"] == "sandbox_process":
            continue
        d = Decision(action_type="tool_call", tool_id=tool,
                     target_id=e["id"],
                     arguments=act.instantiate_arguments(tool, e["id"], rt.state))
        assert rt.validator.validate(d).ok, (e["id"], rt.validator.validate(d).model_dump())
    rt.close()


# ==========================================================================
# 二、测试层 C：完整回路
# ==========================================================================
def test_the_loop_runs_1000_ticks_and_the_organism_survives() -> None:
    """**3.4 的验收线**：`population=1` / 无学习 / 无进化 / 无繁殖，跑 1000 tick。"""
    rt = runtime()
    summary = rt.run(1000)
    assert summary["ticks"] == 1000
    assert summary["tick"] == 1000
    assert summary["alive"] is True
    assert summary["death_cause"] is None
    assert summary["energy"] > 0.0
    assert summary["health"] > 0.0
    rt.close()


def test_every_tick_produced_a_validated_action() -> None:
    """0 次校验失败 —— 4 个动作都真的穿过了 `Validator`。"""
    rt = runtime(ticks=300)
    bad = [s for s in rt.steps if not s["validation"]["ok"]]
    assert bad == [], [s["validation"] for s in bad[:3]]
    rt.close()


def test_no_tick_needed_the_fallback() -> None:
    rt = runtime(ticks=300)
    fallbacks = [s for s in rt.steps if (s.get("effect") or {}).get("fallback")]
    assert fallbacks == []
    rt.close()


def test_the_loop_exercises_search_eat_and_rest() -> None:
    rt = runtime(ticks=600)
    used = {s["decision"]["tool_id"] for s in rt.steps}
    assert {"organism.search", "organism.eat", "organism.rest"} <= used, used
    rt.close()


def test_age_advances_exactly_once_per_tick() -> None:
    """**回归锁**：`env.tick()` 曾有一条 Phase 2a 的占位 `org.age += 1`。

    它与 `life.Organism.step()` 的 `st.age += 1` 叠在一起 → 每 tick 翻倍
    （实测 1000 tick 后 `age == 2000`）。占位已在 3.4 移除，
    这条测试锁住"只有一个写入者"。
    """
    rt = runtime(ticks=200)
    assert rt.record.age == 200
    assert rt.record.age == len(rt.steps)
    rt.close()


def test_tick_advances_exactly_once_per_step() -> None:
    rt = runtime()
    for expected in (1, 2, 3):
        rt.step()
        assert rt.state.tick == expected
    rt.close()


def test_the_loop_is_deterministic() -> None:
    a = runtime(ticks=200)
    b = runtime(ticks=200)
    assert a.summary() == b.summary()
    assert [s["decision"]["tool_id"] for s in a.steps] == \
           [s["decision"]["tool_id"] for s in b.steps]
    assert [s["effect"] for s in a.steps] == [s["effect"] for s in b.steps]
    a.close()
    b.close()


def test_the_loop_is_restorable() -> None:
    """**全链路可恢复**：跑一半 → 快照 → restore → 接着跑 == 连续跑。"""
    continuous = runtime(ticks=200)
    target = continuous.summary()
    continuous.close()

    env = world()
    first = runtime(env, ticks=100)
    blob = env.snapshot()
    first.close()

    resumed = runtime(SoftEnvironment.restore(blob), ticks=100)
    got = resumed.summary()
    resumed.close()

    for key in ("fingerprint", "energy", "health", "suspicion", "age", "location"):
        assert got[key] == target[key], f"{key}: {got[key]} != {target[key]}"


def test_organism_path_consumes_no_rng() -> None:
    """**生物路径一个随机数都不碰。**

    `env.tick()` 是唯一消耗 RNG 的地方；`_step_organism()` 整条链
    （observe → context → policy → validate → execute → life.step → suspicion）
    是纯确定性的。所以"加不加生物"不影响世界的随机流。

    这个断言有牙齿：下一行同时证明 `env.tick()` **确实**会动 RNG ——
    否则"没动"可能只是因为 RNG 根本不动。
    """
    rt = runtime(ticks=10)
    before = rng_state(rt.env)
    for _ in range(20):
        rt._step_organism()
    after = rng_state(rt.env)
    assert before == after, "生物路径消耗了 RNG"

    rt.env.tick()
    assert rng_state(rt.env) != after, "env.tick() 应当动 RNG（否则上面的断言没意义）"
    rt.close()


def test_jitter_amplitude_does_not_change_the_world() -> None:
    """`jitter_amplitude` 只影响"生物看到了什么"，不影响"世界发生了什么"。

    ⚠️ 今天它成立有两重原因，且**第二重才是本质**：
    1. 3.3 的 jitter 还没接进 `observe()`（Phase 4 的事）；
    2. 动作的物理与检测累积一律取 `truth_host_state()`。
    第 1 条将来会变，第 2 条不会 —— 所以这条测试到 Phase 4 仍然必须过。
    """
    fps = []
    for amp in (0.0, 0.05):
        rt = runtime(jitter_amplitude=amp)
        fps.append(rt.run(200)["fingerprint"])
        rt.close()
    assert len(set(fps)) == 1, fps


def test_jitter_would_matter_if_it_were_wired_in() -> None:
    """上一条测试的**牙齿**：jitter 必须真的非零，否则它是空转。"""
    from bridge import host as bh

    env = world(ticks=5)
    rec = env.state.organisms[next(iter(env.state.organisms))]
    truth = bh.truth_host_state(env.state, rec, cfg=env.cfg)
    jittered = bh.project_host_state(env.state, rec, cfg=env.cfg,
                                     jitter_amplitude=bh.DEFAULT_JITTER_AMPLITUDE)
    assert jittered.monitor != truth.monitor
    assert jittered.cpu_free != truth.cpu_free


def test_a_forced_move_action_lands_in_the_world() -> None:
    """默认策略在**默认世界**里不挪 —— 所以 `move` 必须显式覆盖。

    R4 之后 `move` 有两条触发路径（`bridge/needs.py`），默认世界里都不成立：
    资源分支要"本地无可吃食物 **且** 他处有食物"（默认世界不出现），
    暴露分支要 `stress > 0.55`（结构性不可达，实测上界 0.35 = 出生值，仍 < 0.55）。
    """
    rt = runtime(policy=move_policy)
    before = rt.record.location
    rt.run(3)
    assert all(s["validation"]["ok"] for s in rt.steps)
    assert all(s["decision"]["tool_id"] == "organism.move" for s in rt.steps)
    assert rt.record.location != before, "move 必须真的改 location"
    assert rt.steps[-1]["effect"]["moved_to"] == rt.record.location
    rt.close()


def test_eating_reduces_the_world_food_count() -> None:
    rt = runtime(policy=eat_policy)
    rt.run(3)
    assert all(s["decision"]["tool_id"] == "organism.eat" for s in rt.steps)
    assert rt.state.reclaimed.get("food_eaten", 0) == 3
    rt.close()


def test_eating_reports_a_positive_energy_delta() -> None:
    """吃第一口一定涨能量。

    ⚠️ 不能连吃三口再断言"每口都涨" —— 能量会被 `energy_max` 夹住，
    第三口起 `energy_delta == 0`。夹取本身由下面一条测试负责。
    """
    from life.config import OrganismConfig

    rt = runtime(policy=eat_policy)
    rt.step()
    assert rt.steps[0]["effect"]["energy_delta"] > 0
    assert rt.record.energy <= OrganismConfig().energy_max
    rt.close()


def test_energy_never_exceeds_the_life_maximum() -> None:
    """连吃 4 口：能量必须停在 `energy_max`，不得越界。"""
    from life.config import OrganismConfig

    rt = runtime(policy=eat_policy)
    rt.run(4)
    assert rt.record.energy == pytest.approx(OrganismConfig().energy_max)
    assert all(s["effect"]["energy_delta"] >= 0 for s in rt.steps)
    rt.close()


def test_observation_reflects_the_world_after_the_tick() -> None:
    rt = runtime(ticks=20)
    last = rt.steps[-1]
    assert last["observation"]["environment"]["tick"] == rt.state.tick
    assert last["observation"]["self"]["location"] == rt.record.location
    assert last["state"]["energy"] == rt.record.energy
    rt.close()


def test_no_world_containers_leak_into_the_context() -> None:
    """策略收到的 context 里不得出现世界的容器字段。"""
    seen: list[dict] = []

    def spy(context: dict) -> dict:
        seen.append(context)
        return bl.survive_policy(context)

    rt = runtime(policy=spy)
    rt.run(3)
    assert seen
    assert set(seen[0]["state"]) == {"entities", "relations", "observation"}
    for forbidden in ("resources", "sandbox_processes", "organisms", "events",
                      "pressure", "counters", "reclaimed", "event_seq",
                      # Phase 4-A / 4-B 新增的世界状态字段，同样不得泄漏
                      "measured", "measured_cursor"):
        assert forbidden not in seen[0]["state"], f"泄漏了世界字段 {forbidden}"
    rt.close()


def test_history_is_bounded() -> None:
    rt = runtime(max_history=8)
    rt.run(50)
    assert len(rt.history) == 8
    rt.close()


def test_history_entries_are_dataset_shaped() -> None:
    rt = runtime(ticks=5)
    entry = rt.history[-1]
    assert set(entry) == {"step", "action", "observation"}
    assert set(entry["action"]) == {"action_type", "tool_id", "target_id", "arguments"}
    assert set(entry["observation"]) == {"tool_id", "success", "error",
                                         "error_type", "data"}
    rt.close()


def test_a_dead_organism_is_skipped_not_crashed() -> None:
    rt = runtime(ticks=3)
    rt.record.alive = False
    record = rt.step()
    assert record["skipped"] == "dead"
    assert record["alive"] is False
    rt.close()


def test_summary_shape() -> None:
    rt = runtime(ticks=10)
    s = rt.summary()
    assert set(s) == {"organism_id", "ticks", "tick", "alive", "death_cause",
                      "energy", "health", "suspicion", "age", "location",
                      "fingerprint"}
    assert len(s["fingerprint"]) == 16
    rt.close()


def test_the_runtime_is_a_context_manager() -> None:
    env = world()
    oid = next(iter(env.state.organisms))
    with bl.OrganismRuntime(env=env, organism_id=oid) as rt:
        rt.run(3)
        assert rt.summary()["ticks"] == 3


# ==========================================================================
# 三、测试层 D：回归
# ==========================================================================
def test_population_zero_anchor_is_unchanged() -> None:
    """**唯一有效的跨阶段锚点。** Phase 3 的任何改动都不得碰它。"""
    env = SoftEnvironment.start(SoftEnvConfig(seed=0, population=0,
                                              initial_food=16, initial_processes=8))
    env.run(1000)
    assert env.state.organisms == {}
    assert env.fingerprint()[:16] == NO_ORGANISM_FINGERPRINT


def test_q10_restore_still_matches() -> None:
    """Q10 的双重判据：指纹相同 **且** `events.jsonl` 逐行相同。"""
    r = verify_restore(SoftEnvConfig(seed=5, population=0,
                                     initial_food=16, initial_processes=8),
                       ticks=200)
    assert r["match"] is True
    assert r["event_log_match"] is True
    assert r["fingerprint_continuous"] == r["fingerprint_restored"]


def test_removing_the_phase2a_aging_did_not_touch_population_zero() -> None:
    """占位老化只对 `population=1` 有影响 —— 这条测试把"影响范围"钉死。

    `population=0` 的世界里 `organisms == {}`，那条 `for org in ...` 循环
    一次都不执行，所以移除它对锚点**零影响**。这正是这个改动可以放心做的原因。
    """
    env = SoftEnvironment.start(SoftEnvConfig(seed=0, population=0,
                                              initial_food=16, initial_processes=8))
    env.run(1000)
    assert env.state.organisms == {}
    assert env.fingerprint()[:16] == NO_ORGANISM_FINGERPRINT


def test_soft_environment_does_not_import_bridge_or_life() -> None:
    """依赖铁律：`soft_environment` 不得依赖 `bridge` / `life`（子进程里验）。"""
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    code = (
        "import sys, soft_environment, soft_environment.environment\n"
        "bad = [m for m in ('bridge', 'life', 'ldm') if m in sys.modules]\n"
        "print('LEAK=' + repr(bad))\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, encoding="utf-8", cwd=str(root))
    assert r.returncode == 0, r.stderr[-2000:]
    assert "LEAK=[]" in r.stdout, r.stdout
