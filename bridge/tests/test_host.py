"""Phase 3.3 测试：软环境 → `life.HostState`（含确定性派生 jitter）。

要锁住的五件事：

1. **jitter 是纯函数** —— 同输入同输出；换 tick / organism / channel 都变；
   幅度有界；`amplitude=0` 恒为 0。
2. **jitter 零侵入** —— 不改 `SoftWorldState`、不消耗 `SoftEnvironment._rng`、
   不影响指纹；`restore` 后逐位复现。
3. **跨进程稳定** —— 用 `blake2b` 而不是 `hash()`（后者对 str 每进程加盐）。
4. **投影口径** —— 5 个通道各自来自哪个信号，写死成断言。
5. **`life` 认这个 `HostState`** —— `life.Organism.step()` / `check_death()`
   能直接吃；`update_suspicion()` 与 `life.HostSim.step()` 的公式逐位一致。
"""

from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path

from life.config import HostConfig
from life.host import HostSim
from life.organism import Organism, OrganismConfig
from soft_environment.config import NO_ORGANISM_FINGERPRINT, SoftEnvConfig
from soft_environment.environment import SoftEnvironment

from bridge import host as bh
from bridge import metabolism as mb
from bridge import organism as bo

REPO_ROOT = Path(__file__).resolve().parents[2]

# Phase 3 的跨阶段锁：**无 organism 场景**（用户裁定的正确口径）。
#
# 值来自 `soft_environment.config`（**单一真相源**），因为 2026-09-22
# 裁定 4 把 `abundance_feedback` 默认改成 OFF，锚点随世界规则版本变更。
# 旧值（反馈 ON）保留为 `NO_ORGANISM_FINGERPRINT_ABUNDANCE_ON`。


def live(seed: int = 0, ticks: int = 40, population: int = 1) -> SoftEnvironment:
    env = SoftEnvironment.start(SoftEnvConfig(
        seed=seed, population=population, initial_food=16, initial_processes=8))
    env.run(ticks)
    return env


def first(env: SoftEnvironment):
    return next(iter(env.state.organisms.values()))


# ==========================================================================
# 一、jitter 是纯函数
# ==========================================================================
def test_same_input_same_jitter() -> None:
    a = bh.derive_jitter(seed=0, tick=183, organism_id="org_000007",
                         channel="cpu_free", amplitude=0.02)
    b = bh.derive_jitter(seed=0, tick=183, organism_id="org_000007",
                         channel="cpu_free", amplitude=0.02)
    assert a == b


def test_different_tick_changes_jitter() -> None:
    vals = {bh.derive_jitter(seed=0, tick=t, organism_id="org_000007",
                             channel="cpu_free", amplitude=0.02)
            for t in range(200)}
    assert len(vals) > 190, "不同 tick 应当给出基本不同的噪声"
    assert bh.derive_jitter(seed=0, tick=183, organism_id="org_000007",
                            channel="cpu_free", amplitude=0.02) != \
        bh.derive_jitter(seed=0, tick=184, organism_id="org_000007",
                         channel="cpu_free", amplitude=0.02)


def test_different_organism_changes_jitter() -> None:
    a = bh.derive_jitter(seed=0, tick=183, organism_id="org_000007",
                         channel="cpu_free", amplitude=0.02)
    b = bh.derive_jitter(seed=0, tick=183, organism_id="org_000008",
                         channel="cpu_free", amplitude=0.02)
    assert a != b


def test_different_channel_changes_jitter() -> None:
    vals = {bh.derive_jitter(seed=0, tick=183, organism_id="org_000007",
                             channel=c, amplitude=0.02)
            for c in bh.JITTER_CHANNELS}
    assert len(vals) == len(bh.JITTER_CHANNELS), "通道之间必须独立"


def test_different_seed_changes_jitter() -> None:
    a = bh.derive_jitter(seed=0, tick=183, organism_id="org_000007",
                         channel="cpu_free", amplitude=0.02)
    b = bh.derive_jitter(seed=1, tick=183, organism_id="org_000007",
                         channel="cpu_free", amplitude=0.02)
    assert a != b


def test_jitter_within_amplitude() -> None:
    for amp in (0.02, 0.05, 0.2):
        for t in range(300):
            v = bh.derive_jitter(seed=7, tick=t, organism_id="org_000003",
                                 channel="monitor", amplitude=amp)
            assert -amp <= v <= amp, f"amp={amp} tick={t} 越界：{v}"


def test_zero_amplitude_is_exactly_zero() -> None:
    for t in range(50):
        assert bh.derive_jitter(seed=0, tick=t, organism_id="org_000001",
                                channel="cpu_free", amplitude=0.0) == 0.0


def test_negative_amplitude_raises() -> None:
    try:
        bh.derive_jitter(seed=0, tick=0, organism_id="org_000001",
                         channel="cpu_free", amplitude=-0.01)
    except ValueError:
        return
    raise AssertionError("负 amplitude 应当报 ValueError，而不是静默取绝对值")


def test_jitter_is_spread_out_not_constant() -> None:
    """别退化成常量 —— 300 个 tick 的噪声应当有像样的离散度。"""
    vals = [bh.derive_jitter(seed=0, tick=t, organism_id="org_000001",
                             channel="cpu_free", amplitude=0.02)
            for t in range(300)]
    assert max(vals) - min(vals) > 0.9 * 2 * 0.02
    assert len({round(v, 6) for v in vals}) > 250


# ==========================================================================
# 二、跨进程稳定（防"优化"成 hash()）
# ==========================================================================
def test_jitter_is_stable_across_processes() -> None:
    """`hash()` 对 str **每个进程加盐**（`PYTHONHASHSEED`）。

    用它做噪声 → "restore 后继续跑"与"连续跑"得到不同观测 → 确定性基础被砸。
    这条测试在**新进程**里重算同一个值并比对，能抓到任何退回 `hash()` 的改动。
    """
    expected = bh.derive_jitter(seed=0, tick=183, organism_id="org_000007",
                                channel="cpu_free", amplitude=0.02)
    code = (
        "from bridge.host import derive_jitter;"
        "print(derive_jitter(seed=0, tick=183, organism_id='org_000007',"
        " channel='cpu_free', amplitude=0.02))"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert float(out.stdout.strip()) == expected, (
        "跨进程不一致 —— 是不是把 blake2b 换成了 hash()？")


def test_jitter_is_stable_across_processes_with_hashseed_forced() -> None:
    """显式换 `PYTHONHASHSEED` 也必须一样（`hash()` 会在这里挂）。"""
    expected = bh.derive_jitter(seed=3, tick=7, organism_id="org_000009",
                                channel="monitor", amplitude=0.02)
    code = (
        "from bridge.host import derive_jitter;"
        "print(derive_jitter(seed=3, tick=7, organism_id='org_000009',"
        " channel='monitor', amplitude=0.02))"
    )
    for hs in ("0", "1", "12345"):
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT,
                             capture_output=True, text=True, timeout=120,
                             env={"PYTHONHASHSEED": hs, "PATH": ""})
        assert out.returncode == 0, out.stderr
        assert float(out.stdout.strip()) == expected, f"PYTHONHASHSEED={hs} 下不一致"


# ==========================================================================
# 三、jitter 零侵入
# ==========================================================================
def test_jitter_does_not_change_environment_state() -> None:
    env = live(ticks=50)
    rec = first(env)
    before = env.state.to_json()
    for amp in (0.0, 0.02, 0.05):
        bh.project_host_state(env.state, rec, cfg=env.cfg, jitter_amplitude=amp)
    assert env.state.to_json() == before, "投影改了世界状态"


def test_jitter_does_not_consume_environment_rng() -> None:
    """指纹含 RNG state —— 指纹不变就证明随机流没被碰。"""
    env = live(ticks=50)
    rec = first(env)
    before = env.fingerprint()
    for _ in range(20):
        bh.project_host_state(env.state, rec, cfg=env.cfg,
                              jitter_amplitude=bh.DEFAULT_JITTER_AMPLITUDE)
    assert env.fingerprint() == before


def test_projection_does_not_mutate_the_record() -> None:
    env = live(ticks=50)
    rec = first(env)
    before = rec.to_dict()
    bh.project_host_state(env.state, rec, cfg=env.cfg, jitter_amplitude=0.02)
    assert rec.to_dict() == before


def test_projection_does_not_change_what_happens_next() -> None:
    """更强的口径：投影之后再跑 100 tick，指纹与不投影的世界一致。"""
    a = live(ticks=30)
    b = live(ticks=30)
    for _ in range(10):
        bh.project_host_state(b.state, first(b), cfg=b.cfg, jitter_amplitude=0.02)
    a.run(100)
    b.run(100)
    assert a.fingerprint() == b.fingerprint()


def test_restore_reproduces_same_jitter() -> None:
    env = live(ticks=60)
    rec = first(env)
    blob = env.snapshot()

    before = bh.project_host_state(env.state, rec, cfg=env.cfg,
                                   jitter_amplitude=0.02)
    restored = SoftEnvironment.restore(blob, env.cfg)
    after = bh.project_host_state(restored.state, first(restored), cfg=restored.cfg,
                                  jitter_amplitude=0.02)

    for c in bh.JITTER_CHANNELS:
        assert getattr(before, c) == getattr(after, c), f"{c} restore 后不一致"
    assert bh.channel_values(before) == bh.channel_values(after)


def test_jitter_is_reproducible_after_continuing() -> None:
    """恢复后继续跑，同一 tick 的噪声仍然一致（不是"从头算"才对）。"""
    env = live(ticks=40)
    blob = env.snapshot()
    env.run(20)
    tick_now = env.state.tick
    a = bh.derive_jitter(seed=env.state.seed, tick=tick_now,
                         organism_id="org_000001", channel="cpu_free", amplitude=0.02)

    other = SoftEnvironment.restore(blob, env.cfg)
    other.run(20)
    assert other.state.tick == tick_now
    b = bh.derive_jitter(seed=other.state.seed, tick=tick_now,
                         organism_id="org_000001", channel="cpu_free", amplitude=0.02)
    assert a == b


# ==========================================================================
# 四、投影口径（mapping v1）
# ==========================================================================
def test_truth_projection_uses_the_declared_sources() -> None:
    env = live(ticks=40)
    rec = first(env)
    h = bh.truth_host_state(env.state, rec, cfg=env.cfg)
    proj = mb.project_from_state(env.state, env.cfg)
    p = env.state.pressure

    assert h.cpu_free == 1.0 - proj.cpu_ratio
    assert h.mem_free == 1.0 - proj.memory_ratio
    assert h.disk_free == 1.0 - p.resource          # 食物丰度（稀缺度的补）
    assert h.net_free == 1.0 - p.memory
    assert h.monitor == p.cpu
    assert h.tick == env.state.tick
    assert h.uptime == env.state.tick
    assert h.suspicion == rec.suspicion
    assert h.regime_name == p.level


def test_restarts_follows_process_reclaims() -> None:
    """§17.4 裁定：宿主"重启"对应 `SandboxProcess.expire()`。"""
    env = live(ticks=400)
    rec = first(env)
    h = bh.truth_host_state(env.state, rec, cfg=env.cfg)
    assert h.restarts == env.state.reclaimed.get("proc", 0)
    assert h.restarts > 0, "跑 400 tick 应当有进程被回收"


def test_truth_projection_is_the_zero_jitter_projection() -> None:
    env = live(ticks=40)
    rec = first(env)
    assert (bh.channel_values(bh.truth_host_state(env.state, rec, cfg=env.cfg))
            == bh.channel_values(bh.project_host_state(env.state, rec, cfg=env.cfg,
                                                       jitter_amplitude=0.0)))


def test_jitter_moves_only_the_five_environment_channels() -> None:
    env = live(ticks=40)
    rec = first(env)
    t = bh.truth_host_state(env.state, rec, cfg=env.cfg)
    j = bh.project_host_state(env.state, rec, cfg=env.cfg, jitter_amplitude=0.05)

    for c in ("suspicion", "tick", "uptime", "restarts", "regime_name"):
        assert getattr(t, c) == getattr(j, c), f"{c} 不该被 jitter 动"
    assert any(getattr(t, c) != getattr(j, c) for c in bh.JITTER_CHANNELS)


def test_jitter_respects_amplitude_bound_on_every_channel() -> None:
    env = live(ticks=40)
    rec = first(env)
    t = bh.truth_host_state(env.state, rec, cfg=env.cfg)
    amp = 0.05
    j = bh.project_host_state(env.state, rec, cfg=env.cfg, jitter_amplitude=amp)
    for c in bh.JITTER_CHANNELS:
        assert abs(getattr(j, c) - getattr(t, c)) <= amp + 1e-9, c


def test_channels_stay_inside_zero_one() -> None:
    """夹取必须在 —— `HostState` 的资源通道是归一化量。"""
    env = live(ticks=40)
    rec = first(env)
    j = bh.project_host_state(env.state, rec, cfg=env.cfg, jitter_amplitude=0.9)
    for c in bh.JITTER_CHANNELS:
        assert 0.0 <= getattr(j, c) <= 1.0, c


def test_projection_is_deterministic() -> None:
    env = live(ticks=40)
    rec = first(env)
    a = bh.channel_values(bh.project_host_state(env.state, rec, cfg=env.cfg,
                                                jitter_amplitude=0.02))
    b = bh.channel_values(bh.project_host_state(env.state, rec, cfg=env.cfg,
                                                jitter_amplitude=0.02))
    assert a == b


def test_jitter_seed_can_be_decoupled_from_world_seed() -> None:
    """显式给 jitter_seed 时，同一世界状态也能换一套噪声（对照实验用）。"""
    env = live(ticks=40)
    rec = first(env)
    a = bh.project_host_state(env.state, rec, cfg=env.cfg,
                              jitter_amplitude=0.02, jitter_seed=1)
    b = bh.project_host_state(env.state, rec, cfg=env.cfg,
                              jitter_amplitude=0.02, jitter_seed=2)
    assert any(getattr(a, c) != getattr(b, c) for c in bh.JITTER_CHANNELS)


def test_resource_property_follows_the_channels() -> None:
    env = live(ticks=40)
    rec = first(env)
    h = bh.truth_host_state(env.state, rec, cfg=env.cfg)
    assert h.resource == (h.cpu_free * 0.4 + h.mem_free * 0.3
                          + h.disk_free * 0.2 + h.net_free * 0.1)


def test_amplitude_is_an_experiment_variable_not_a_world_change() -> None:
    """用户要的那个性质：换 amplitude **不改变**模拟器的随机流。"""
    base = live(ticks=30)
    fp_before = base.fingerprint()
    rec = first(base)
    for amp in (0.0, 0.02, 0.05, 0.2):
        bh.project_host_state(base.state, rec, cfg=base.cfg, jitter_amplitude=amp)
    base.run(50)
    fp_after = base.fingerprint()

    ref = live(ticks=30)
    ref.run(50)
    assert fp_after == ref.fingerprint()
    assert fp_before != fp_after          # 世界确实在演化，只是没被 amplitude 影响


# ==========================================================================
# 五、life 认这个 HostState
# ==========================================================================
def test_suspicion_start_matches_life() -> None:
    """`soft_environment` 不能 import `life`，所以默认值只能写常量 —— 这条锁住一致性。"""
    assert bh.SUSPICION_START == HostConfig().suspicion_start
    env = SoftEnvironment.start(SoftEnvConfig(seed=0, population=1))
    assert first(env).suspicion == HostConfig().suspicion_start


def test_life_organism_step_accepts_the_projection() -> None:
    env = live(ticks=40)
    rec = first(env)
    host = bh.truth_host_state(env.state, rec, cfg=env.cfg)

    os_ = bo.to_life_state(rec)
    org = Organism(cfg=OrganismConfig())
    activity = org.step(os_, "consume", host)
    assert activity > 0.0
    assert os_.energy != rec.energy, "行为应当改变能量"


def test_life_check_death_accepts_the_projection() -> None:
    env = live(ticks=40)
    rec = first(env)
    host = bh.truth_host_state(env.state, rec, cfg=env.cfg)
    org = Organism(cfg=OrganismConfig())
    assert org.check_death(bo.to_life_state(rec), host,
                           OrganismConfig().suspicion_death) is None


def test_life_vector_accepts_the_projection() -> None:
    """`life.OrganismState.vector()` 需要 `uptime` / `tick` / `monitor` / `suspicion`。"""
    env = live(ticks=40)
    rec = first(env)
    host = bh.truth_host_state(env.state, rec, cfg=env.cfg)
    v = bo.to_life_state(rec).vector(host, OrganismConfig())
    assert v.shape == (19,)                                   # life 的 OBS_DIM
    assert all(0.0 <= float(x) <= 1.0 for x in v), "向量应当全部归一化"


def test_update_suspicion_matches_life_host_sim() -> None:
    """与 `life.HostSim.step()` 的公式**逐位**一致（这是移植正确性的硬证据）。"""
    sim = HostSim(cfg=HostConfig(), rng=random.Random(0))
    sim.state.suspicion = 0.30
    prev = sim.state.suspicion
    activity, risk, evasion = 0.9, 0.35, 0.2
    sim.step(activity=activity, risk=risk, evasion=evasion)

    # life 用**漂移之后**的 monitor 算怀疑度
    expected = bh.update_suspicion(prev, monitor=sim.state.monitor,
                                   activity=activity, risk=risk, evasion=evasion)
    assert expected == sim.state.suspicion


def test_update_suspicion_does_not_write_back() -> None:
    """纯函数：只返回新值，调用方负责写进 `rec.suspicion`。"""
    env = live(ticks=40)
    rec = first(env)
    before = rec.suspicion
    host = bh.truth_host_state(env.state, rec, cfg=env.cfg)
    new = bh.update_suspicion(rec.suspicion, monitor=host.monitor,
                              activity=0.9, risk=rec.stress)
    assert rec.suspicion == before
    assert new >= 0.0


def test_update_suspicion_respects_the_life_clamp() -> None:
    v = bh.update_suspicion(1.4, monitor=1.0, activity=5.0, risk=5.0)
    assert v == bh.SUSPICION_MAX == 1.5
    assert bh.update_suspicion(-1.0, monitor=0.0, activity=0.0, risk=0.0) == 0.0


def test_detected_death_is_reachable_under_the_default_mapping() -> None:
    """**实测**：`suspicion` 能不能真的爬到 `life` 的死亡阈值（1.00）？

    这条不是"应该能" —— 它跑一遍看数字。如果爬不到，
    说明 `monitor ← pressure.cpu` 这个口径需要调（scale 问题，不是逻辑问题）。
    """
    env = live(ticks=1)
    rec = first(env)
    susp = rec.suspicion
    ticks = 0
    limit = 20000
    while susp < OrganismConfig().suspicion_death and ticks < limit:
        env.run(1)
        rec = first(env)
        host = bh.truth_host_state(env.state, rec, cfg=env.cfg)
        # 最激进的姿态下持续 consume（活动度最高、风险最高）
        susp = bh.update_suspicion(susp, monitor=host.monitor, activity=0.9,
                                   risk=0.9, evasion=0.0)
        ticks += 1
    assert ticks < limit, (
        f"跑了 {limit} tick 怀疑度仍只有 {susp:.4f} —— "
        f"monitor ← pressure.cpu 的 scale 需要重新裁定")


# ==========================================================================
# 六、Phase 3 不得改变"无 organism 场景"的基线
# ==========================================================================
def test_host_bridge_does_not_touch_the_no_organism_baseline() -> None:
    """用户给的判据：`fingerprint == 54e7f83aa72039a0`。"""
    env = SoftEnvironment.start(SoftEnvConfig(
        seed=0, population=0, initial_food=16, initial_processes=8))
    env.run(1000)
    assert env.state.organisms == {}
    assert env.fingerprint()[:16] == NO_ORGANISM_FINGERPRINT


def test_disabled_organism_scenario_is_byte_identical() -> None:
    """更强的口径：**无 organism 的世界，世界字节里不得出现个体字段**。

    3.3 只加了 `OrganismRecord.suspicion`（个体字段）与一个新 bridge 模块，
    所以 population=0 的世界里 `suspicion` 一次都不该出现，
    指纹也必须仍是 1000 tick 的那条基线。
    """
    a = SoftEnvironment.start(SoftEnvConfig(seed=0, population=0,
                                            initial_food=16, initial_processes=8))
    a.run(1000)
    assert a.state.organisms == {}
    assert "suspicion" not in a.state.to_json()      # 没有个体 → 字段不出现
    assert a.fingerprint()[:16] == NO_ORGANISM_FINGERPRINT


# ==========================================================================
# 七、惰性导入没被破坏
# ==========================================================================
def test_importing_bridge_host_does_not_pull_torch() -> None:
    code = (
        "import sys;"
        "import bridge;"
        "from bridge import derive_jitter, project_host_state, truth_host_state, update_suspicion;"
        "assert 'torch' not in sys.modules, 'torch 被拉起了';"
        "assert 'life.host' in sys.modules, 'life.host 应当被拉起（HostState 是返回类型）';"
        "print('OK')"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "OK" in out.stdout
