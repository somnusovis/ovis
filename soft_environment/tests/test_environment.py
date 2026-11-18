"""软环境核心行为单测：确定性、容量上限、回收有界、事件队列。"""

from __future__ import annotations

import random

import pytest

from simulation.engine import verify_restore
from soft_environment import events as ev
from soft_environment import processes as proc_mod
from soft_environment import resources as res_mod
from soft_environment.config import SoftEnvConfig
from soft_environment.environment import SoftEnvironment
from soft_environment.pressure import compute_simulated, level_for
from soft_environment.state import EnvironmentPressure, SoftWorldState


def small_cfg(**kw) -> SoftEnvConfig:
    base = dict(seed=1, population=2, initial_food=8, initial_processes=4)
    base.update(kw)
    return SoftEnvConfig(**base)


# --------------------------------------------------------------------------
# 确定性 —— Phase 2a 的核心验收项
# --------------------------------------------------------------------------
def test_same_seed_same_fingerprint() -> None:
    a = SoftEnvironment.start(small_cfg(seed=42))
    b = SoftEnvironment.start(small_cfg(seed=42))
    a.run(300)
    b.run(300)
    assert a.fingerprint() == b.fingerprint()


def test_different_seed_differs() -> None:
    a = SoftEnvironment.start(small_cfg(seed=1))
    b = SoftEnvironment.start(small_cfg(seed=2))
    a.run(200)
    b.run(200)
    assert a.fingerprint() != b.fingerprint()


def test_restore_matches_continuous_run() -> None:
    """`restore()` 后继续跑 == 连续跑。这条不过，后面全都无从谈起。"""
    r = verify_restore(small_cfg(seed=7), ticks=400)
    assert r["match"] is True, f"确定性被破坏: {r}"
    assert r["tick_continuous"] == r["tick_restored"] == 400
    assert r["food_alive_continuous"] == r["food_alive_restored"]
    assert r["process_alive_continuous"] == r["process_alive_restored"]


def test_restore_at_multiple_splits() -> None:
    """在任何切分点恢复都必须一致，不只是对半切。"""
    for split in (1, 37, 100, 399):
        r = verify_restore(small_cfg(seed=5), ticks=400, split=split)
        assert r["match"] is True, f"split={split} 时不一致"


def test_restore_preserves_id_sequence() -> None:
    """ID 来自状态内计数器 —— 恢复后必须接着发，不能重头来。"""
    env = SoftEnvironment.start(small_cfg(seed=3))
    env.run(150)
    n_before = env.state.created("food")
    restored = SoftEnvironment.restore(env.snapshot())
    restored.run(50)
    # 恢复后继续创建，ID 必须严格递增（不重复）
    assert restored.state.created("food") > n_before
    ids = list(restored.state.resources)
    assert len(ids) == len(set(ids))


def test_snapshot_is_stable_for_same_state() -> None:
    env = SoftEnvironment.start(small_cfg(seed=9))
    env.run(100)
    assert env.fingerprint() == SoftEnvironment.restore(env.snapshot()).fingerprint()


# --------------------------------------------------------------------------
# 容量上限 —— 达到上限是 reject，不是继续生成
# --------------------------------------------------------------------------
def test_food_never_exceeds_cap() -> None:
    cfg = small_cfg(initial_food=200, max_food=10)
    env = SoftEnvironment.start(cfg)
    assert len(env.state.alive_food()) == 10       # 初始就被上限截住
    env.run(2000)
    assert len(env.state.alive_food()) <= 10


def test_process_never_exceeds_cap() -> None:
    cfg = small_cfg(initial_processes=200, max_processes=6)
    env = SoftEnvironment.start(cfg)
    assert len(env.state.alive_processes()) == 6
    env.run(2000)
    assert len(env.state.alive_processes()) <= 6


def test_try_spawn_returns_none_at_cap() -> None:
    cfg = small_cfg(initial_food=3, max_food=3)
    env = SoftEnvironment.start(cfg)
    rng = random.Random(0)
    assert res_mod.try_spawn(env.state, rng, cfg) is None


# --------------------------------------------------------------------------
# 回收有界 —— Phase 2a 实测发现并修掉的线性增长
# --------------------------------------------------------------------------
def test_expired_objects_are_removed_not_just_flagged() -> None:
    """只标 `alive=False` 会让状态随 tick 线性增长（实测 12000 tick 时
    1374 个对象里只有 66 个存活）。必须真的移除。"""
    cfg = small_cfg()
    env = SoftEnvironment.start(cfg)
    env.run(4000)
    st = env.state
    assert len(st.resources) <= cfg.max_food, "存活+未回收的食物数不应超过上限"
    assert st.reclaimed.get("food", 0) > 0, "应有回收发生"
    assert st.created("food") > st.reclaimed.get("food", 0), "创建量应大于回收量"


def test_state_size_plateaus() -> None:
    """长跑后状态体积必须收敛，不能随 tick 线性增长。"""
    from simulation.snapshot import snapshot_bytes

    env = SoftEnvironment.start(small_cfg(seed=0, population=4))
    env.run(20000)
    s1 = snapshot_bytes(env)
    env.run(20000)                       # 再跑一倍
    s2 = snapshot_bytes(env)
    assert s2 < s1 * 1.5, f"状态未收敛: {s1} -> {s2}"


def test_reclaim_counters_track_totals() -> None:
    env = SoftEnvironment.start(small_cfg())
    env.run(1500)
    st = env.state
    assert st.created("food") >= st.reclaimed.get("food", 0)
    assert st.created("proc") >= st.reclaimed.get("proc", 0)
    assert st.created("food") > 0


# --------------------------------------------------------------------------
# 新生个体的初始状态（Phase 4-B：`risk_start` 死参数修复）
# --------------------------------------------------------------------------
def test_newborn_organism_starts_at_the_life_side_initial_risk() -> None:
    """出生 `stress` = **生命域初始暴露度**，不是出生时的世界压力。

    Phase 4-B 之前这里填的是 `round(pressure.environment_pressure, 4)` —— 一个
    **世界量**（`mean(cpu, memory)`）。后果有两个，且都是静默的：

    1. `life.OrganismConfig.risk_start` 成了**死参数**（`to_life_state` 每 tick
       用 `risk=rec.stress` 物化，出生种子一旦是它，`risk_start` 永不生效）；
    2. 暴露度**只有衰减通道**：出生值即上界，之后被 `adapt/idle/hide` 的负风险
       单向衰减到 0 → 任何基于暴露度的阈值分支都**结构性不可达**。

    与 `life.OrganismConfig.risk_start` 的**跨层一致性**由
    `bridge/tests/test_organism.py` 锁住 —— 本文件所在的整个目录树禁止
    import `life`（见本文件末尾 `test_soft_environment_does_not_import_life`）。
    """
    from soft_environment.config import DEFAULT_ORGANISM_RISK_START

    env = SoftEnvironment.start(small_cfg(seed=0, population=3))
    birth_pressure = round(env.state.pressure.environment_pressure, 4)
    assert birth_pressure != DEFAULT_ORGANISM_RISK_START, (
        "夹具前提不成立：出生压力恰好等于 risk_start，这条锁会失去判别力")
    assert env.state.organisms, "population=3 应产生个体"
    for org in env.state.organisms.values():
        assert org.stress == DEFAULT_ORGANISM_RISK_START, (
            f"出生 stress={org.stress} 不是生命域初始暴露度 "
            f"（是不是又被出生压力 {birth_pressure} 污染了？）")


# --------------------------------------------------------------------------
# 事件
# --------------------------------------------------------------------------
def test_event_queue_is_bounded() -> None:
    cfg = small_cfg(max_events=50)
    env = SoftEnvironment.start(cfg)
    env.run(3000)
    assert len(env.state.events) <= 50


def test_event_types_are_declared() -> None:
    env = SoftEnvironment.start(small_cfg())
    env.run(1000)
    assert env.state.events, "应产生了事件"
    for e in env.state.events:
        assert e["event"] in ev.EVENT_TYPES, f"未声明的事件类型: {e['event']}"
        assert "tick" in e


def test_make_event_rejects_unknown_type() -> None:
    with pytest.raises(ValueError):
        ev.make_event(1, "NOT_A_REAL_EVENT")


def test_expected_event_kinds_occur() -> None:
    env = SoftEnvironment.start(small_cfg())
    env.run(2000)
    kinds = {e["event"] for e in env.state.events}
    assert "FOOD_SPAWNED" in kinds
    assert "FOOD_EXPIRED" in kinds
    assert "PROCESS_CREATED" in kinds
    assert "PROCESS_KILLED" in kinds


# --------------------------------------------------------------------------
# 压力
# --------------------------------------------------------------------------
def test_pressure_components_in_range() -> None:
    env = SoftEnvironment.start(small_cfg())
    env.run(1500)
    p = env.state.pressure
    for v in (p.cpu, p.memory, p.resource):
        assert 0.0 <= v <= 1.0
    assert 0.0 <= p.environment_pressure <= 1.0
    assert 0.0 <= p.resource_scarcity <= 1.0
    assert 0.0 <= p.compute_availability <= 1.0
    assert p.level in {"NORMAL", "WARNING", "CRITICAL", "EMERGENCY"}


def test_pressure_derived_matches_definition() -> None:
    p = EnvironmentPressure(cpu=0.4, memory=0.6, resource=0.3)
    assert p.environment_pressure == pytest.approx(0.5)
    assert p.compute_availability == pytest.approx(0.6)
    assert p.resource_scarcity == pytest.approx(0.3)


@pytest.mark.parametrize("value,expected", [
    (0.0, "NORMAL"), (0.69, "NORMAL"), (0.70, "WARNING"),
    (0.85, "CRITICAL"), (0.95, "EMERGENCY"),
])
def test_level_mapping(value: float, expected: str) -> None:
    from soft_environment.config import PressureConfig

    assert level_for(value, PressureConfig()) == expected


def test_pressure_rises_with_process_count() -> None:
    """压力必须真的对世界状态有响应 —— 否则它只是个装饰。"""
    cfg = small_cfg()
    st_low = SoftWorldState(seed=0)
    rng = random.Random(0)
    p_low = compute_simulated(st_low, rng, cfg)

    st_high = SoftWorldState(seed=0)
    for i in range(cfg.max_processes):
        proc_mod.try_spawn(st_high, random.Random(i), cfg)
    p_high = compute_simulated(st_high, random.Random(0), cfg)

    assert p_high.cpu > p_low.cpu
    assert p_high.memory > p_low.memory


def test_scarcity_inverse_of_abundance() -> None:
    cfg = small_cfg(initial_food=0, max_food=100)
    env = SoftEnvironment.start(cfg)
    env.run(1)
    assert env.state.pressure.resource == pytest.approx(1.0, abs=0.01)

    full = SoftEnvironment.start(small_cfg(initial_food=100, max_food=100))
    full.run(1)
    assert full.state.pressure.resource == pytest.approx(0.0, abs=0.01)


# --------------------------------------------------------------------------
# 边界纪律
# --------------------------------------------------------------------------
def test_soft_environment_does_not_import_life() -> None:
    """软环境层不依赖冻结的 life/ —— 两边只通过 bridge 相连（Phase 3）。"""
    from pathlib import Path

    import soft_environment

    root = Path(soft_environment.__file__).parent
    for py in root.rglob("*.py"):
        for line in py.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith(("import life", "from life")):
                pytest.fail(f"{py.name} 不应导入 life: {s}")


def test_governor_not_imported_by_default() -> None:
    """导入 soft_environment 不应拉起 psutil（惰性导出）。"""
    import subprocess
    import sys

    code = (
        "import sys; import soft_environment; "
        "print('psutil' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, encoding="utf-8",
                         cwd=str(__import__("pathlib").Path(__file__).resolve().parents[2]))
    assert out.stdout.strip() == "False", "导入 soft_environment 不应加载 psutil"
