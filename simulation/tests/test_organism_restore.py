"""Phase 3.6 —— 单生物 restore：逐字段可复现 + 行为历史重建。

对应规格：

```
A6  Restore Is Bitwise Reproducible
第 11 节  restore 后的单生物历史
```

## 为什么这一条最容易被"大致通过"糊弄

`restore` 的旧判据是"指纹相同 + `events.jsonl` 逐行相同"。3.6 要求更严：

```
WorldState  逐字段
OrganismState  逐字段（18 个字段，不是"主要字段"）
RNG state   逐位
history     逐条
life_trace  逐行
```

任何一处不同都必须报出来 —— 所以下面用 `_diff_first` 把**第一个不同点**指出来，
而不是只给一个 `False`。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from soft_environment.config import SoftEnvConfig
from soft_environment.environment import SoftEnvironment

from bridge import loop as bl
from simulation.engine import EngineConfig, SimulationEngine
from simulation.tests._rig import OrganismRig, history_sensitive_policy

TICKS = 200
SPLIT = 100


def _diff_first(a: Any, b: Any, path: str = "$") -> str | None:
    """返回**第一个不同点**的可读描述；完全相同返回 `None`。

    逐字段递归比较 —— 比 `assert a == b` 有用得多：后者只告诉你"不等"，
    这个告诉你**哪里**不等。
    """
    if type(a) is not type(b):
        return f"{path}: 类型不同 {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        if set(a) != set(b):
            return f"{path}: 键不同 {sorted(set(a) ^ set(b))}"
        for k in a:
            got = _diff_first(a[k], b[k], f"{path}.{k}")
            if got:
                return got
        return None
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return f"{path}: 长度不同 {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            got = _diff_first(x, y, f"{path}[{i}]")
            if got:
                return got
        return None
    if a != b:
        return f"{path}: {a!r} != {b!r}"
    return None


def _run_continuous(tmp_path: Path, *, policy=None) -> OrganismRig:
    rig = OrganismRig(tmp_path / "continuous", policy=policy)
    rig.run(TICKS)
    return rig


def _run_resumed(tmp_path: Path, *, policy=None,
                 seed_history: bool = True) -> tuple[OrganismRig, str]:
    """跑 `SPLIT` → 快照 → restore → 跑完。返回 `(恢复段 rig, 快照指纹)`。

    `seed_history=True` 走**生产入口** `SimulationEngine.resume_organism()` ——
    它内部完成 `read_life_trace → history_from_trace → 喂回 runtime`。

    ⚠️ 这里**不再手搓**那条链：如果测试自己拼 `read_life_trace` +
    `history_from_trace` + `OrganismRuntime(...)`，那测的就是一个**平行实现**，
    Phase 4 走的生产路径坏了也照样全绿。测试必须和生产用同一个入口。
    """
    first = OrganismRig(tmp_path / "resumed", policy=policy)
    first.run(SPLIT)
    blob = first.env.snapshot()
    oid = first.organism_id
    first.close()

    env = SoftEnvironment.restore(blob)
    rig = OrganismRig.resume(env, oid, tmp_path / "resumed",
                             policy=policy, seed_history=seed_history)
    rig.run(TICKS - SPLIT)
    return rig, blob.hex()[:16]


# ==========================================================================
# A6：逐字段可复现
# ==========================================================================
def test_a6_world_state_is_identical(tmp_path: Path) -> None:
    cont = _run_continuous(tmp_path)
    resumed, _ = _run_resumed(tmp_path)

    assert resumed.env.state.tick == cont.env.state.tick == TICKS
    got = _diff_first(resumed.env.state.to_dict(), cont.env.state.to_dict(), "$.world")
    assert got is None, f"WorldState 不同：{got}"
    assert resumed.fingerprint() == cont.fingerprint()
    cont.close()
    resumed.close()


def test_a6_organism_state_is_identical_field_by_field(tmp_path: Path) -> None:
    """**18 个字段逐个比**，不是"主要字段相同"。"""
    cont = _run_continuous(tmp_path)
    resumed, _ = _run_resumed(tmp_path)

    got = _diff_first(resumed.organism_state(), cont.organism_state(), "$.organism")
    assert got is None, f"OrganismState 不同：{got}"
    cont.close()
    resumed.close()


def test_a6_rng_state_is_identical(tmp_path: Path) -> None:
    cont = _run_continuous(tmp_path)
    resumed, _ = _run_resumed(tmp_path)

    got = _diff_first(resumed.rng_state(), cont.rng_state(), "$.rng")
    assert got is None, f"RNG 不同：{got}"
    cont.close()
    resumed.close()


def test_a6_life_trace_is_identical(tmp_path: Path) -> None:
    """**行为历史逐行相同** —— 这是 3.6 最核心的那一条。"""
    cont = _run_continuous(tmp_path)
    resumed, _ = _run_resumed(tmp_path)

    rows_c, rows_r = cont.rows(), resumed.rows()
    assert len(rows_c) == len(rows_r) == TICKS
    got = _diff_first(rows_r, rows_c, "$.trace")
    assert got is None, f"life_trace 不同：{got}"
    assert resumed.trace_hash() == cont.trace_hash()
    cont.close()
    resumed.close()


def test_a6_history_is_identical(tmp_path: Path) -> None:
    """`_history` 也要逐条相同 —— 它是"行为历史"的内存视图。"""
    cont = _run_continuous(tmp_path)
    resumed, _ = _run_resumed(tmp_path)

    got = _diff_first(resumed.history(), cont.history(), "$.history")
    assert got is None, f"history 不同：{got}"
    assert len(resumed.history()) == cont.runtime.max_history
    cont.close()
    resumed.close()


def test_a6_behavior_sequence_is_identical(tmp_path: Path) -> None:
    """真实执行路径一致 —— 比状态相同更直观。"""
    cont = _run_continuous(tmp_path)
    resumed, _ = _run_resumed(tmp_path)
    assert resumed.behavior_sequence() == cont.behavior_sequence()
    cont.close()
    resumed.close()


# ==========================================================================
# 第 11 节：行为历史必须重建（否则读 history 的策略会分叉）
# ==========================================================================
def test_history_sensitive_policy_diverges_without_the_trace(tmp_path: Path) -> None:
    """**先证明这条测试有牙齿**：不喂 history → 真的会分叉。

    如果这条测试通过不了（即"不喂也一样"），那说明 `history` 根本没参与决策，
    下一条测试也就没有意义了。
    """
    cont = _run_continuous(tmp_path, policy=history_sensitive_policy)
    resumed, _ = _run_resumed(tmp_path, policy=history_sensitive_policy,
                              seed_history=False)

    assert resumed.behavior_sequence() != cont.behavior_sequence(), \
        "不喂 history 竟然也没分叉 —— 那 history 没参与决策，本组测试无意义"
    cont.close()
    resumed.close()


def test_history_rebuilt_from_the_trace_removes_the_divergence(tmp_path: Path) -> None:
    """喂回 `history_seed` 后，**逐字段**与连续跑一致。"""
    cont = _run_continuous(tmp_path, policy=history_sensitive_policy)
    resumed, _ = _run_resumed(tmp_path, policy=history_sensitive_policy,
                              seed_history=True)

    assert resumed.behavior_sequence() == cont.behavior_sequence()
    assert _diff_first(resumed.history(), cont.history(), "$.history") is None
    assert _diff_first(resumed.organism_state(), cont.organism_state()) is None
    assert _diff_first(resumed.rows(), cont.rows(), "$.trace") is None
    assert resumed.fingerprint() == cont.fingerprint()
    cont.close()
    resumed.close()


def test_history_seed_is_truncated_to_max_history(tmp_path: Path) -> None:
    """喂多了要截到 `max_history` —— 否则 context 形状会随喂多少而变。"""
    rig = OrganismRig(tmp_path, max_history=3)
    rig.run(20)
    rows = rig.rows()
    env = SoftEnvironment.restore(rig.env.snapshot())
    rt = bl.OrganismRuntime(env=env, organism_id=rig.organism_id, max_history=3,
                            history_seed=bl.history_from_trace(rows, 20))
    assert len(rt.history) == 3
    rt.close()
    rig.close()


def test_a6_restore_is_repeatable(tmp_path: Path) -> None:
    """同一份快照恢复两次，结果必须一样（恢复本身也是确定性的）。"""
    a, _ = _run_resumed(tmp_path / "one")
    b, _ = _run_resumed(tmp_path / "two")
    assert _diff_first(a.organism_state(), b.organism_state()) is None
    assert a.fingerprint() == b.fingerprint()
    assert a.trace_hash() == b.trace_hash()
    a.close()
    b.close()


def test_a6_snapshot_bytes_are_stable(tmp_path: Path) -> None:
    """同一 tick 的快照字节相同 —— 恢复的输入本身是可复现的。"""
    one = OrganismRig(tmp_path / "s1")
    one.run(SPLIT)
    two = OrganismRig(tmp_path / "s2")
    two.run(SPLIT)
    assert one.env.snapshot() == two.env.snapshot()
    one.close()
    two.close()


def test_restore_does_not_carry_the_wallclock(tmp_path: Path) -> None:
    """台账里没有任何墙钟字段 —— 否则 A6 的逐行相同根本不可能成立。"""
    cont = _run_continuous(tmp_path)
    text = cont.trace_path.read_text(encoding="utf-8")
    for forbidden in ("timestamp", "sampled_at", "utcnow", "datetime"):
        assert forbidden not in text, forbidden
    cont.close()


# ==========================================================================
# 生产入口：`SimulationEngine.resume_organism()`
#
# 上面那组测试走的是 `OrganismRig.resume()` → `engine.resume_organism()`，
# 下面这组直接钉住引擎那个入口本身 —— 因为 **Phase 4 会用的是它**。
# ==========================================================================
def _restore_and_resume(tmp_path: Path, *, policy=None, split: int = SPLIT,
                        trace_name: str = "life_trace.jsonl"):
    """跑 `split` → 快照 → restore → 用**引擎入口**重建 runtime。"""
    first = OrganismRig(tmp_path / "resumed", policy=policy)
    first.run(split)
    blob = first.env.snapshot()
    oid = first.organism_id
    first.close()

    env = SoftEnvironment.restore(blob)
    eng = SimulationEngine(env, EngineConfig(out_dir=tmp_path / "resumed",
                                             trajectory_every=1))
    rt = eng.resume_organism(tmp_path / "resumed" / trace_name,
                             organism_id=oid, policy=policy)
    return eng, rt, oid


def test_resume_organism_feeds_the_history_automatically(tmp_path: Path) -> None:
    """**入口自己就把 history 喂回去了** —— 调用方不需要知道那条链。

    这是本组最重要的一条：`_history` 不进快照，若入口不读 `life_trace`，
    恢复后的 history 就是空的，读 history 的策略立刻分叉。
    """
    eng, rt, oid = _restore_and_resume(tmp_path, policy=history_sensitive_policy)
    assert rt.history, "入口没有把 history 喂回去 —— Phase 4 一接入就会分叉"
    assert len(rt.history) == rt.max_history
    assert eng.organisms == [rt], "入口应当顺手把 runtime 挂上引擎"
    rt.close()


def test_resume_organism_reproduces_the_continuous_run(tmp_path: Path) -> None:
    """**不手工喂任何东西**，仅靠入口，就能逐字段复现连续跑。"""
    cont = _run_continuous(tmp_path, policy=history_sensitive_policy)
    eng, rt, oid = _restore_and_resume(tmp_path, policy=history_sensitive_policy)
    eng.run(TICKS - SPLIT)

    assert _diff_first(rt.history, cont.history(), "$.history") is None
    assert _diff_first(eng.env.state.to_dict(), cont.env.state.to_dict()) is None
    assert eng.env.fingerprint() == cont.fingerprint()
    rows_r = _read(eng.cfg.out_dir / "life_trace.jsonl")
    rows_c = cont.rows()
    assert _diff_first(rows_r, rows_c, "$.trace") is None
    rt.close()
    cont.close()


def test_resume_organism_infers_the_only_organism(tmp_path: Path) -> None:
    """省略 `organism_id` 时取世界里唯一的生物。"""
    rig = OrganismRig(tmp_path / "src")
    rig.run(10)
    blob = rig.env.snapshot()
    oid = rig.organism_id
    rig.close()

    env = SoftEnvironment.restore(blob)
    eng = SimulationEngine(env, EngineConfig(out_dir=tmp_path / "src"))
    rt = eng.resume_organism(tmp_path / "src" / "life_trace.jsonl")
    assert rt.organism_id == oid
    assert len(rt.history) == min(10, rt.max_history)
    rt.close()


def test_resume_organism_on_a_missing_trace_is_a_fresh_start(tmp_path: Path) -> None:
    """日志不存在 = 全新开始，不报错、history 为空（不是"静默用了脏数据"）。"""
    rig = OrganismRig(tmp_path / "src")
    rig.run(10)
    blob = rig.env.snapshot()
    oid = rig.organism_id
    rig.close()

    env = SoftEnvironment.restore(blob)
    eng = SimulationEngine(env, EngineConfig(out_dir=tmp_path / "nowhere"))
    rt = eng.resume_organism(tmp_path / "nowhere" / "life_trace.jsonl",
                             organism_id=oid)
    assert rt.history == []
    rt.close()


def test_resume_organism_refuses_a_world_without_organisms(tmp_path: Path) -> None:
    """世界里没有生物时**响亮报错**，而不是造一个不存在的生物出来。"""
    env = SoftEnvironment.start(SoftEnvConfig(seed=0, population=0,
                                              initial_food=16,
                                              initial_processes=8))
    eng = SimulationEngine(env, EngineConfig(out_dir=tmp_path))
    with pytest.raises(KeyError, match="没有可接续的生物"):
        eng.resume_organism(tmp_path / "life_trace.jsonl")


def test_resume_organism_is_pure_with_respect_to_the_world(tmp_path: Path) -> None:
    """恢复动作本身**不改世界** —— 它只读日志、建 runtime、挂上去。"""
    rig = OrganismRig(tmp_path / "src")
    rig.run(SPLIT)
    blob = rig.env.snapshot()
    oid = rig.organism_id
    rig.close()

    env = SoftEnvironment.restore(blob)
    before = env.fingerprint()
    eng = SimulationEngine(env, EngineConfig(out_dir=tmp_path / "src"))
    rt = eng.resume_organism(tmp_path / "src" / "life_trace.jsonl",
                             organism_id=oid)
    assert env.fingerprint() == before
    assert env.state.tick == SPLIT
    rt.close()


def _read(path: Path) -> list[dict[str, Any]]:
    """本地读法 —— 避免为了"读一下日志"去 import 别的模块。"""
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            import json
            out.append(json.loads(line))
    return out
