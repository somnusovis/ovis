"""Phase 3.5 测试：`life_trace` 完整行为链。

## 这一步只做一件事

```
Organism → 每次决策/行动 → 现有 life_trace → 记录完整行为链
```

**不新建第二套日志。** 三个产物的职责边界不动：

```
life_trace.jsonl   生物行为历史
events.jsonl       世界事件历史
snapshot/          可恢复状态
```

## 六条硬验收（用户 2026-09-21 定）

```
1. 不影响 population=0 基线
2. life/ = CLEAN
3. 不消耗 Environment RNG
4. restore 后 Life Trace 与连续运行一致
5. action / result / state delta 可完整对应
6. trajectory 降采样只影响记录频率，不影响生物行为
```

其中第 6 条要求 `trajectory_every ∈ {1, 10, 100}` 三档的
`WorldState` / `OrganismState` / `RNG` **完全一致**，差别只能是行数。

第 2 条（`life/` CLEAN）的权威测试在
`soft_environment/tests/test_budget.py::test_life_baseline_still_clean`
（用子进程锁 sha256），这里不重复一份。
"""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from soft_environment.config import NO_ORGANISM_FINGERPRINT, SoftEnvConfig
from soft_environment.environment import SoftEnvironment

from bridge import loop as bl
from simulation.engine import EngineConfig, SimulationEngine, read_life_trace

# `life_trace` 的**行为链**字段（3.5 新增）。少一个都不算"完整行为链"。
CHAIN_KEYS = {
    "observation", "decision", "validation", "executed_action",
    "observation_result", "energy_before", "energy_after",
    "health_before", "health_after", "action_cost", "brain_cost",
    "state_delta",
}

# 3.5 之前就有的字段（Phase 2a 的形状）—— 不得消失。
BASE_KEYS = {"tick", "organism_id", "generation", "energy", "health",
             "stress", "hunger", "age", "location"}


def cfg(**kw) -> SoftEnvConfig:
    base = dict(seed=0, population=1, initial_food=16, initial_processes=8)
    base.update(kw)
    return SoftEnvConfig(**base)


class Rig:
    """一个生物 + 引擎 + 落盘目录。"""

    def __init__(self, out_dir: Path, *, every: int = 1, **kw):
        self.out_dir = Path(out_dir)
        self.env = SoftEnvironment.start(cfg(**kw))
        self.organism_id = next(iter(self.env.state.organisms))
        self.runtime = bl.OrganismRuntime(env=self.env, organism_id=self.organism_id)
        self.engine = SimulationEngine(
            self.env, EngineConfig(out_dir=self.out_dir, trajectory_every=every))
        self.engine.attach_organism(self.runtime)

    def run(self, ticks: int) -> None:
        self.engine.run(ticks)

    def rows(self) -> list[dict]:
        return read_life_trace(self.out_dir / "life_trace.jsonl", self.organism_id)

    def rng_state(self):
        return pickle.loads(self.env.snapshot())["rng_state"]

    def close(self) -> None:
        self.runtime.close()


def rng_of(env: SoftEnvironment):
    return pickle.loads(env.snapshot())["rng_state"]


# ==========================================================================
# 一、行为链真的写进去了
# ==========================================================================
def test_the_row_carries_the_whole_behavior_chain(tmp_path: Path) -> None:
    """**3.5 的核心断言**：每行都有完整行为链，且旧字段一个不少。"""
    rig = Rig(tmp_path)
    rig.run(30)
    rows = rig.rows()
    assert len(rows) == 30
    for r in rows:
        assert CHAIN_KEYS <= set(r), sorted(CHAIN_KEYS - set(r))
        assert BASE_KEYS <= set(r), sorted(BASE_KEYS - set(r))
    rig.close()


def test_the_chain_is_not_just_placeholders(tmp_path: Path) -> None:
    """字段非空、且真的在描述这一 tick 做过的事。"""
    rig = Rig(tmp_path)
    rig.run(30)
    rows = rig.rows()
    assert {r["executed_action"] for r in rows} - {None}
    assert {r["life_behavior"] for r in rows} - {None}
    for r in rows:
        assert isinstance(r["decision"]["tool_id"], (str, type(None)))
        # 观测里的 tick 与台账 tick 一致（观测确实取自这一 tick）
        assert r["observation"]["environment"]["tick"] == r["tick"]
        assert r["state_delta"]["age"] == 1        # 每 tick 老 1（唯一写入者）
    rig.close()


def test_a_row_without_a_runtime_keeps_the_phase2a_shape(tmp_path: Path) -> None:
    """**不挂 runtime 时，行与 Phase 2a 逐字节同形** —— 扩展对既有实验零影响。"""
    env = SoftEnvironment.start(cfg(population=3))
    eng = SimulationEngine(env, EngineConfig(out_dir=tmp_path))
    eng.run(5)
    rows = read_life_trace(tmp_path / "life_trace.jsonl")
    assert len(rows) == 15
    for r in rows:
        assert set(r) == BASE_KEYS, sorted(set(r) - BASE_KEYS)
        assert not (CHAIN_KEYS & set(r))


# ==========================================================================
# 二、第 6 条：降采样只影响记录频率（**最重要的一条**）
# ==========================================================================
@pytest.mark.parametrize("ticks", [300])
def test_trajectory_every_only_changes_how_many_rows_are_written(
        tmp_path: Path, ticks: int) -> None:
    """`trajectory_every ∈ {1, 10, 100}`：世界 / 生物 / RNG 必须**完全一致**。

    这是 3.5 最容易做错的地方 —— 如果实现把"生物走一步"放在
    "要不要记这一行"的分支里，`every=10` 会让生物每 10 tick 才动一次，
    于是 `WorldState`、`OrganismState`、`RNG` 三样全变。
    """
    got = {}
    for every in (1, 10, 100):
        rig = Rig(tmp_path / f"e{every}", every=every)
        rig.run(ticks)
        got[every] = {
            "world": rig.env.fingerprint(),
            "organism": rig.runtime.summary(),
            "rng": rig.rng_state(),
            "rows": len(rig.rows()),
            "decisions": [r["decision"]["tool_id"] for r in rig.rows()],
        }
        rig.close()

    assert len({got[e]["world"] for e in got}) == 1, "降采样改变了 WorldState"
    assert len({repr(got[e]["organism"]) for e in got}) == 1, "降采样改变了 OrganismState"
    assert len({repr(got[e]["rng"]) for e in got}) == 1, "降采样改变了 RNG"

    # 只有行数不同 —— 而且是精确的 ticks/every
    assert got[1]["rows"] == ticks
    assert got[10]["rows"] == ticks // 10
    assert got[100]["rows"] == ticks // 100


def test_downsampled_rows_are_a_subsequence_of_the_full_trace(tmp_path: Path) -> None:
    """降采样不是"另一种记录"，是**同一份记录的抽样**。

    逐行比对：`every=10` 的每一行都必须与 `every=1` 里同一 tick 的行**完全相同**。
    否则说明两条路径记的东西不一样（那才是真 bug）。
    """
    full = Rig(tmp_path / "full", every=1)
    full.run(100)
    sampled = Rig(tmp_path / "sampled", every=10)
    sampled.run(100)

    by_tick = {r["tick"]: r for r in full.rows()}
    for r in sampled.rows():
        assert by_tick[r["tick"]] == r, f"tick {r['tick']} 的行不一致"
    full.close()
    sampled.close()


# ==========================================================================
# 三、第 3 条：不消耗 Environment RNG
# ==========================================================================
def test_driving_the_organism_consumes_no_rng(tmp_path: Path) -> None:
    """挂上生物后，`env.tick()` 之外的整条生物链一个随机数都不碰。

    有牙齿：同时证明 `env.tick()` **确实**会动 RNG。
    """
    rig = Rig(tmp_path)
    rig.run(5)
    before = rig.rng_state()
    for _ in range(20):
        rig.runtime.step_organism()
    assert rig.rng_state() == before, "生物链消耗了 RNG"

    rig.env.tick()
    assert rig.rng_state() != before, "env.tick() 应当动 RNG（否则上面断言没意义）"
    rig.close()


def test_attaching_an_organism_does_not_disturb_the_world_rng_stream(
        tmp_path: Path) -> None:
    """**加不加生物，世界的随机流一样。** 同 seed 跑 N tick，RNG 状态必须相同。"""
    bare = SoftEnvironment.start(cfg())
    SimulationEngine(bare, EngineConfig(out_dir=tmp_path / "bare")).run(50)

    rig = Rig(tmp_path / "with")
    rig.run(50)

    assert rig.rng_state() == rng_of(bare), "生物的加入改变了世界的随机流"
    rig.close()


# ==========================================================================
# 四、第 4 条：restore 后 Life Trace 与连续运行一致
# ==========================================================================
def test_life_trace_is_identical_after_restore(tmp_path: Path) -> None:
    """跑一半 → 快照 → restore → 接着跑，`life_trace` **逐行相同**。

    这条能成立的前提：决策是 `SoftWorldState` 的**纯函数**
    （`survive_policy` 不读 history）。读 history 的策略见下一条测试。
    """
    ticks, split = 200, 100

    cont = Rig(tmp_path / "A")
    cont.run(ticks)
    fp_cont, rows_cont = cont.env.fingerprint(), cont.rows()
    cont.close()

    first = Rig(tmp_path / "B")
    first.run(split)
    blob = first.env.snapshot()
    first.close()

    resumed_env = SoftEnvironment.restore(blob)
    rt = bl.OrganismRuntime(env=resumed_env, organism_id=first.organism_id)
    eng = SimulationEngine(resumed_env, EngineConfig(
        out_dir=tmp_path / "B", trajectory_every=1))
    eng.attach_organism(rt)
    eng.run(ticks - split)
    rt.close()

    rows_resumed = read_life_trace(tmp_path / "B" / "life_trace.jsonl",
                                   first.organism_id)
    assert resumed_env.fingerprint() == fp_cont
    assert len(rows_resumed) == ticks
    assert rows_resumed == rows_cont, "restore 后的行为历史与连续运行不同"


def test_the_trace_carries_no_wallclock(tmp_path: Path) -> None:
    """**墙钟不得进台账** —— 否则逐位不可复现（与 `sampled_at` 同一类问题）。

    `Observation.timestamp` 是 `datetime.utcnow()`，每次执行都不同。
    它进 `life_trace` 的那一刻，第 4 条验收就废了（实测只有这一列不同）。
    """
    rig = Rig(tmp_path)
    rig.run(10)
    text = (tmp_path / "life_trace.jsonl").read_text(encoding="utf-8")
    assert '"timestamp"' not in text
    rig.close()


def test_history_can_be_rebuilt_from_the_trace(tmp_path: Path) -> None:
    """`_history` 不进快照 —— 但**能**从 `life_trace` 读回来。

    这是"`life_trace` = 生物行为历史"的可执行含义：
    行为历史在日志里，内存里那份只是缓存。

    用一个**真的读 history** 的策略证明：不喂 history 会分叉，喂了就不分叉。
    """
    ticks, split = 60, 30
    seen: list[int] = []

    def history_len_policy(context: dict) -> dict:
        seen.append(len(context["history"]))
        return bl.survive_policy(context)

    # 连续跑：第 51 tick 时 history 应当是满的（max_history=8）
    cont = Rig(tmp_path / "A")
    cont.runtime.policy = history_len_policy
    cont.run(ticks)
    assert seen[-1] == 8
    cont.close()

    # 恢复跑：不喂 history → history 从 0 长起来（这就是分叉）
    seen.clear()
    first = Rig(tmp_path / "B")
    first.runtime.policy = history_len_policy
    first.run(split)
    blob = first.env.snapshot()
    first.close()

    env2 = SoftEnvironment.restore(blob)
    rt_bare = bl.OrganismRuntime(env=env2, organism_id=first.organism_id,
                                 policy=history_len_policy)
    rt_bare.step_organism()
    assert seen[-1] == 0, "restore 后 history 应当是空的（它不进快照）"
    rt_bare.close()

    # 喂回来 → 与连续跑同长
    seed = bl.history_from_trace(
        read_life_trace(tmp_path / "B" / "life_trace.jsonl", first.organism_id), 8)
    assert len(seed) == 8
    env3 = SoftEnvironment.restore(blob)
    rt_seeded = bl.OrganismRuntime(env=env3, organism_id=first.organism_id,
                                   policy=history_len_policy, history_seed=seed)
    rt_seeded.step_organism()
    assert seen[-1] == 8, "喂回 history 后应当与连续跑一致"
    rt_seeded.close()


def test_history_from_trace_uses_dataset_shape(tmp_path: Path) -> None:
    """重建出来的 history 条目必须与 `history_entry()` 同形状（否则策略看到的东西变了）。"""
    rig = Rig(tmp_path)
    rig.run(12)
    entries = bl.history_from_trace(rig.rows(), 8)
    assert len(entries) == 8
    for e in entries:
        assert set(e) == {"step", "action", "observation"}
        assert set(e["action"]) == {"action_type", "tool_id", "target_id", "arguments"}
        assert set(e["observation"]) == {"tool_id", "success", "error",
                                         "error_type", "data"}
    assert [e["step"] for e in entries] == list(range(5, 13))
    rig.close()


# ==========================================================================
# 五、第 5 条：action / result / state delta 可完整对应
# ==========================================================================
def test_action_result_and_state_delta_line_up(tmp_path: Path) -> None:
    """三样必须互相自洽，不能各说各话。"""
    rig = Rig(tmp_path)
    rig.run(120)
    rows = rig.rows()
    assert rows

    for r in rows:
        # ① state_delta 就是 before/after 的差
        assert r["state_delta"]["energy"] == pytest.approx(
            r["energy_after"] - r["energy_before"], abs=1e-6)
        assert r["state_delta"]["health"] == pytest.approx(
            r["health_after"] - r["health_before"], abs=1e-6)
        # ② 旧字段与 after 同义（不是另算一份）
        assert r["energy"] == r["energy_after"]
        assert r["health"] == r["health_after"]

        # ③ executed_action 与 observation_result 必须同时有 / 同时无
        assert (r["executed_action"] is None) == (r["observation_result"] is None)

        # ④ life_behavior 一定存在；动作的固有代价与 life 规格同源
        assert r["life_behavior"] in {"adapt", "hide", "consume", "idle"}
        assert r["action_cost"] > 0.0

        # ⑤ 回退时 executed_action 必须是 None
        if r["fallback"]:
            assert r["executed_action"] is None

    # 至少真的走到过这三种情况
    assert any(r["executed_action"] for r in rows)
    assert not any(r["fallback"] for r in rows)      # 默认策略下不该有回退
    rig.close()


def test_action_cost_matches_the_life_spec(tmp_path: Path) -> None:
    """`action_cost` 与 `life.BEHAVIOR_SPECS` **同源**，不是另写一份表。"""
    from life.config import BEHAVIOR_SPECS

    rig = Rig(tmp_path)
    rig.run(60)
    for r in rig.rows():
        assert r["action_cost"] == pytest.approx(
            -BEHAVIOR_SPECS[r["life_behavior"]].energy, abs=1e-6)
    rig.close()


def test_eating_separates_cost_from_gain(tmp_path: Path) -> None:
    """**`eat` 是这条设计的理由**：净变化为正，但动作本身仍有代价。

    混成一个数就答不了"这次行动贵不贵"。
    """
    def eat_policy(context: dict) -> dict:
        foods = [e for e in context["state"]["entities"] if e["type"] == "food"]
        if not foods:
            return {"action_type": "tool_call", "tool_id": "organism.search",
                    "target_id": None}
        best = max(foods, key=lambda e: float(
            (e.get("attributes") or {}).get("energy", 0.0)))
        return {"action_type": "tool_call", "tool_id": "organism.eat",
                "target_id": best["id"]}

    rig = Rig(tmp_path)
    rig.runtime.policy = eat_policy
    rig.run(1)
    r = rig.rows()[0]
    assert r["life_behavior"] == "consume"
    assert r["state_delta"]["energy"] > 0          # 净涨
    assert r["action_cost"] == pytest.approx(0.20)  # `consume` 的固有代价
    assert r["observation_result"]["data"]["food_energy"] > 0
    rig.close()


def test_brain_cost_is_reported_by_the_policy(tmp_path: Path) -> None:
    """`brain_cost` 由策略自报（计划 §3 C5）。规则策略是 0.0，不是猜的。"""
    rig = Rig(tmp_path)
    rig.run(10)
    assert all(r["brain_cost"] == 0.0 for r in rig.rows())
    rig.close()

    def costly_policy(context: dict) -> dict:
        return {**bl.survive_policy(context), "brain_cost": 0.75}

    rig2 = Rig(tmp_path / "costly")
    rig2.runtime.policy = costly_policy
    rig2.run(3)
    assert all(r["brain_cost"] == 0.75 for r in rig2.rows())
    rig2.close()


# ==========================================================================
# 六、第 1 条：不影响 population=0 基线
# ==========================================================================
def test_population_zero_anchor_is_untouched(tmp_path: Path) -> None:
    """**唯一有效的跨阶段锚点。** 挂生物这件事碰不到它（那里没有生物）。"""
    env = SoftEnvironment.start(SoftEnvConfig(seed=0, population=0,
                                              initial_food=16, initial_processes=8))
    eng = SimulationEngine(env, EngineConfig(out_dir=tmp_path))
    eng.run(1000)
    assert env.state.organisms == {}
    assert env.fingerprint()[:16] == NO_ORGANISM_FINGERPRINT


# ==========================================================================
# 七、边界与纪律
# ==========================================================================
def test_attaching_the_same_runtime_twice_is_a_noop(tmp_path: Path) -> None:
    """同一个生物挂两次会每 tick 走两步 —— 必须被拦住。"""
    rig = Rig(tmp_path)
    assert len(rig.engine.organisms) == 1
    rig.engine.attach_organism(rig.runtime)
    assert len(rig.engine.organisms) == 1
    rig.run(10)
    assert rig.runtime.record.age == 10, "被驱动了两次"
    rig.close()


def test_the_death_tick_is_recorded(tmp_path: Path) -> None:
    """**死亡的 tick 也要有一行** —— 否则 3.6 看不到"它最后怎么了"。

    Phase 2a 的规则是"死的不记"（那时没有死亡机制，等于死代码）。
    3.5 起：有行为链的行照记，因为那一 tick 生物**确实做了事然后死了**。
    """
    rig = Rig(tmp_path, organism_lifespan=5)
    rig.run(10)
    rows = rig.rows()
    assert len(rows) == 5, [r["tick"] for r in rows]
    last = rows[-1]
    assert last["tick"] == 5
    assert last["alive"] is False
    assert last["death_cause"] == "AGE_LIMIT"
    assert last["executed_action"] is not None      # 它确实做了最后一件事
    rig.close()


def test_read_life_trace_skips_broken_lines(tmp_path: Path) -> None:
    """半行不该让分析脚本一起崩 —— 追加写的日志崩在半行是正常的。"""
    p = tmp_path / "life_trace.jsonl"
    p.write_text('{"tick":1,"organism_id":"a"}\n{"tick":2,"orga\n'
                 '{"tick":3,"organism_id":"a"}\n', encoding="utf-8")
    rows = read_life_trace(p)
    assert [r["tick"] for r in rows] == [1, 3]
    assert read_life_trace(tmp_path / "nope.jsonl") == []


def test_read_life_trace_can_filter_and_tail(tmp_path: Path) -> None:
    p = tmp_path / "life_trace.jsonl"
    lines = []
    for t in range(1, 11):
        for oid in ("a", "b"):
            lines.append(json.dumps({"tick": t, "organism_id": oid}))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert len(read_life_trace(p)) == 20
    assert len(read_life_trace(p, "a")) == 10
    assert [r["tick"] for r in read_life_trace(p, "a", last=3)] == [8, 9, 10]


def test_the_engine_does_not_import_the_organism_layer() -> None:
    """**依赖纪律**：`simulation.engine` 不得把 `ldm` / `life` / `torch` 拖进来。

    引擎只靠 `organism_id` / `step_organism()` / `trace_fields()` 三个名字
    驱动生物（鸭子类型）—— 所以纯软环境路径 `simulation.cli verify`
    仍然是轻的。这条测试锁住这个性质。
    """
    root = Path(__file__).resolve().parents[2]
    code = (
        "import sys, simulation.engine\n"
        "bad = [m for m in ('ldm', 'life', 'torch', 'bridge.loop')\n"
        "       if m in sys.modules]\n"
        "print('LEAK=' + repr(bad))\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, encoding="utf-8", cwd=str(root))
    assert r.returncode == 0, r.stderr[-2000:]
    assert "LEAK=[]" in r.stdout, r.stdout
