"""Phase 3.6 —— 单生物 determinism / RNG 隔离 / 降采样。

对应规格：

```
A5  No Environment RNG Contamination
A7  Downsampling Is Recording-Only
第 12 节  单生物 determinism
第 13 节  trajectory_every 三档
```

## 这一组要证明的两件事

```
① Environment RNG 只由 env.tick() 消耗 —— organism 路径一个随机数都不碰，
   而且 organism/brain **没有自己的随机源**（不是"用了但隔离得好"）。
② trajectory_every 只改行数 —— 世界 / 生物 / RNG / 真实执行路径全不变。
```
"""

from __future__ import annotations

import pickle
from pathlib import Path

import pytest

from soft_environment.config import SoftEnvConfig
from soft_environment.environment import SoftEnvironment

from simulation.engine import EngineConfig, SimulationEngine
from simulation.tests._rig import OrganismRig

TICKS = 300


def _rng(env: SoftEnvironment):
    return pickle.loads(env.snapshot())["rng_state"]


# ==========================================================================
# 第 12 节：单生物 determinism
# ==========================================================================
def test_two_independent_instances_agree_completely(tmp_path: Path) -> None:
    """A / B 两个独立实例，同 seed 同配置跑 300 tick —— 四样必须完全一致。"""
    a = OrganismRig(tmp_path / "A")
    b = OrganismRig(tmp_path / "B")
    a.run(TICKS)
    b.run(TICKS)

    assert a.fingerprint() == b.fingerprint(), "WorldState 不同"
    assert a.organism_state() == b.organism_state(), "OrganismState 不同"
    assert repr(a.rng_state()) == repr(b.rng_state()), "RNG 不同"
    assert a.trace_bytes() == b.trace_bytes(), "life_trace 不同"
    assert a.full_behavior_sequence() == b.full_behavior_sequence()
    a.close()
    b.close()


def test_different_seeds_diverge(tmp_path: Path) -> None:
    """上一条的**牙齿**：换个 seed 必须真的不同，否则"一致"是空转。"""
    a = OrganismRig(tmp_path / "s0", seed=0)
    b = OrganismRig(tmp_path / "s1", seed=1)
    a.run(60)
    b.run(60)
    assert a.fingerprint() != b.fingerprint()
    a.close()
    b.close()


def test_no_wallclock_field_anywhere_in_the_trace(tmp_path: Path) -> None:
    """**所有 datetime 字段都不得进入可复现台账。**

    点名检查规格列的三个：`timestamp` / `sampled_at` / `observation_result.timestamp`。
    """
    rig = OrganismRig(tmp_path)
    rig.run(50)
    text = rig.trace_path.read_text(encoding="utf-8")
    for forbidden in ("timestamp", "sampled_at", "utcnow", "datetime",
                      "time.time", "perf_counter"):
        assert forbidden not in text, f"台账里出现了墙钟字段：{forbidden}"
    rig.close()


def test_the_trace_is_stable_across_processes(tmp_path: Path) -> None:
    """**跨进程**逐字节相同 —— 挡掉 `hash()` 加盐那类不可复现源。

    （`PYTHONHASHSEED` 每进程不同；任何依赖 `hash(str)` 的实现都会在这里露馅。）
    """
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    code = (
        "import tempfile, pathlib, sys\n"
        "from simulation.tests._rig import OrganismRig\n"
        "r = OrganismRig(pathlib.Path(tempfile.mkdtemp()), every=1)\n"
        "r.run(60)\n"
        "sys.stdout.write(r.trace_hash())\n"
        "r.close()\n"
    )
    hashes = set()
    for _ in range(2):
        got = subprocess.run([sys.executable, "-c", code], capture_output=True,
                             text=True, encoding="utf-8", cwd=str(root))
        assert got.returncode == 0, got.stderr[-2000:]
        hashes.add(got.stdout.strip())
    assert len(hashes) == 1, f"跨进程 trace 不同：{hashes}"

    rig = OrganismRig(tmp_path)
    rig.run(60)
    assert rig.trace_hash() in hashes
    rig.close()


# ==========================================================================
# A5：Environment RNG 不被 organism 路径污染
# ==========================================================================
def test_a5_the_organism_path_consumes_no_rng(tmp_path: Path) -> None:
    """`step_organism()` 跑 20 次，RNG 状态一动不动。

    有牙齿：紧跟着 `env.tick()` 必须**真的**动 RNG，否则上面的断言没意义。
    """
    rig = OrganismRig(tmp_path)
    rig.run(10)
    before = rig.rng_state()
    for _ in range(20):
        rig.runtime.step_organism()
    assert rig.rng_state() == before, "生物路径消耗了 RNG"

    rig.env.tick()
    assert rig.rng_state() != before, "env.tick() 应当动 RNG"
    rig.close()


def test_a5_population_zero_and_one_share_the_same_env_rng_stream(
        tmp_path: Path) -> None:
    """**同 seed 下 `population=0` 与 `population=1` 的 RNG 流完全相同。**

    生物存在与否不改变世界的随机流 —— 所以"加生物"这个动作本身是零副作用的。
    """
    bare_env = SoftEnvironment.start(SoftEnvConfig(
        seed=0, population=0, initial_food=16, initial_processes=8))
    SimulationEngine(bare_env, EngineConfig(out_dir=tmp_path / "bare")).run(80)

    rig = OrganismRig(tmp_path / "with")
    rig.run(80)

    assert rig.rng_state() == _rng(bare_env), "生物改变了世界的随机流"
    rig.close()


def test_a5_the_organism_has_no_rng_source_of_its_own() -> None:
    """**源码级**：`bridge/loop.py` 不 import 任何随机源。

    规格要求"Environment RNG 与 organism/brain 自己的随机源不得混用"。
    本阶段的答案是更彻底的一种：**生物根本没有自己的随机源** ——
    决策是 `SoftWorldState` 的纯函数（`survive_policy` 无 RNG、无状态）。

    所以"混用"在结构上不可能发生，不需要靠纪律维持。
    将来若 Brain 引入采样，**必须**用独立且可复现的派生噪声
    （同 3.3 的 `derive_jitter`：blake2b，不用 `hash()`），
    并在本文件里补一条显式区分测试。
    """
    src = (Path(__file__).resolve().parents[2] / "bridge" / "loop.py").read_text(
        encoding="utf-8")
    for forbidden in ("import random", "import numpy", "np.random",
                      "random.", "secrets.", "os.urandom"):
        assert forbidden not in src, f"bridge/loop.py 引入了随机源：{forbidden}"


def test_a5_rng_is_advanced_only_by_env_tick(tmp_path: Path) -> None:
    """逐步验证：只有 `env.tick()` 那一步动 RNG。

    ```
    跑 1 tick → 记 RNG
    单独 step_organism() × 5 → RNG 必须没动
    ```
    """
    rig = OrganismRig(tmp_path)
    rig.step()
    after_tick = rig.rng_state()
    for _ in range(5):
        rig.runtime.step_organism()
    assert rig.rng_state() == after_tick
    rig.close()


# ==========================================================================
# A7：trajectory_every 只影响记录频率
# ==========================================================================
def _run_every(tmp_path: Path, every: int) -> OrganismRig:
    rig = OrganismRig(tmp_path / f"e{every}", every=every)
    rig.run(TICKS)
    return rig


def test_a7_all_three_settings_agree_on_state(tmp_path: Path) -> None:
    """`1 / 10 / 100`：WorldState / OrganismState / RNG / 真实执行路径全一致。"""
    got = {e: _run_every(tmp_path, e) for e in (1, 10, 100)}

    assert len({got[e].fingerprint() for e in got}) == 1, "WorldState 变了"
    assert len({repr(got[e].organism_state()) for e in got}) == 1, "OrganismState 变了"
    assert len({repr(got[e].rng_state()) for e in got}) == 1, "RNG 变了"
    assert len({repr(got[e].full_behavior_sequence()) for e in got}) == 1, "执行路径变了"

    for rig in got.values():
        rig.close()


def test_a7_only_the_row_count_changes(tmp_path: Path) -> None:
    """行数精确等于 `ticks / every`。"""
    got = {e: _run_every(tmp_path, e) for e in (1, 10, 100)}
    assert len(got[1].rows()) == TICKS
    assert len(got[10].rows()) == TICKS // 10
    assert len(got[100].rows()) == TICKS // 100
    for rig in got.values():
        rig.close()


def test_a7_sampled_rows_equal_the_full_rows_at_the_same_tick(tmp_path: Path) -> None:
    """**逐 tick 比对**（规格第 13 节点名要的）：

    ```
    every=10  中 tick=10 的记录  ==  every=1 中 tick=10 的记录
    every=10  中 tick=20 的记录  ==  every=1 中 tick=20 的记录
    ```
    """
    full = _run_every(tmp_path, 1)
    sampled = _run_every(tmp_path, 10)
    by_tick = {r["tick"]: r for r in full.rows()}

    for tick in (10, 20, 100, 300):
        assert sampled.rows()[tick // 10 - 1] == by_tick[tick], f"tick {tick} 不一致"

    # 抽查：不是"碰巧相等"，而是每一行都相等
    for r in sampled.rows():
        assert by_tick[r["tick"]] == r, f"tick {r['tick']} 不一致"
    full.close()
    sampled.close()


def test_a7_every_one_is_a_superset_of_every_ten(tmp_path: Path) -> None:
    """`every=1` 的记录**包含** `every=10` 的全部记录（抽样不是另记一份）。"""
    full = _run_every(tmp_path, 1)
    sampled = _run_every(tmp_path, 10)
    full_ticks = {r["tick"] for r in full.rows()}
    sampled_ticks = {r["tick"] for r in sampled.rows()}
    assert sampled_ticks < full_ticks
    assert sampled_ticks == {10, 20, 30, 40, 50, 60, 70, 80, 90, 100,
                             110, 120, 130, 140, 150, 160, 170, 180, 190, 200,
                             210, 220, 230, 240, 250, 260, 270, 280, 290, 300}
    full.close()
    sampled.close()


def test_a7_downsampling_does_not_change_the_decision_sequence(tmp_path: Path) -> None:
    """决策序列（不只是状态）也必须一致 —— 这是"降采样没被接进控制流"的直证。"""
    full = _run_every(tmp_path, 1)
    sampled = _run_every(tmp_path, 100)
    full_tools = [s["decision"]["tool_id"] for s in full.runtime.steps
                  if not s.get("skipped")]
    sampled_tools = [s["decision"]["tool_id"] for s in sampled.runtime.steps
                     if not s.get("skipped")]
    assert sampled_tools == full_tools
    full.close()
    sampled.close()


@pytest.mark.parametrize("every", [1, 10, 100])
def test_a7_engine_contract_is_unchanged_by_downsampling(tmp_path: Path,
                                                         every: int) -> None:
    """引擎自身的契约不变：`step()` 推进恰好 1 tick，与 `every` 无关。"""
    rig = OrganismRig(tmp_path, every=every)
    for expected in (1, 2, 3):
        rig.step()
        assert rig.env.state.tick == expected
        assert rig.runtime.record.age == expected
    rig.close()
