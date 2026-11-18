"""Phase 2b-A 验收测试：`bridge/metabolism.py` 资源投影层。

分三块：

1. **4 项验收**（计划 §20.6 / 用户裁定）
   - 相同 process 集合 → 相同 projection
   - process expire → projection 正确释放资源
   - bridge 不修改输入对象
   - snapshot / restore 后 projection 完全一致

2. **5 项边界**
   - 0 processes / max processes / cpu=0 / memory=0 / 超过预算

3. **边界纪律**（架构约束，不是数值约束）
   - `bridge` 不导入 `life`
   - 模块级无可变状态
   - 输出 frozen（拿到手就改不了）
"""

from __future__ import annotations

import copy
import importlib
from dataclasses import FrozenInstanceError

import pytest

from bridge import metabolism as mb
from soft_environment.config import SoftEnvConfig
from soft_environment.environment import SoftEnvironment
from soft_environment.state import SandboxProcess


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------
def make_proc(pid: str, cpu: float, mem: float, alive: bool = True) -> SandboxProcess:
    return SandboxProcess(
        id=pid, cpu_cost=cpu, memory_cost=mem,
        location="zone_00", spawn_tick=0, expires_at=10_000, alive=alive,
    )


def cfg(**kw) -> SoftEnvConfig:
    base = dict(seed=7, population=1, initial_food=4, initial_processes=6,
                max_processes=16)
    base.update(kw)
    return SoftEnvConfig(**base)


def env_processes(env: SoftEnvironment) -> list[SandboxProcess]:
    return list(env.state.sandbox_processes.values())


# ==========================================================================
# 一、4 项验收
# ==========================================================================
def test_acceptance_1_same_input_same_projection() -> None:
    """① 相同 process 集合 → 相同 projection（纯函数）。"""
    procs = [make_proc("p1", 3.0, 1.5), make_proc("p2", 2.0, 2.5)]

    a = mb.available_budget(procs, 100.0, 50.0)
    b = mb.available_budget(procs, 100.0, 50.0)

    assert a == b
    assert a.to_dict() == b.to_dict()
    assert a.cpu_used == pytest.approx(5.0)
    assert a.memory_used == pytest.approx(4.0)

    # 顺序无关（求和天然如此，但要锁住，防止以后改成"取第一个"之类的实现）
    shuffled = [procs[1], procs[0]]
    assert mb.available_budget(shuffled, 100.0, 50.0) == a


def test_acceptance_1_load_projection_is_pure_too() -> None:
    procs = [make_proc("p1", 3.0, 1.5), make_proc("p2", 5.0, 0.5)]
    a = mb.project_process_load(procs)
    b = mb.project_process_load(procs)
    assert a == b
    assert a.cpu_cost_max == pytest.approx(5.0)
    assert a.cpu_cost_min == pytest.approx(3.0)
    assert a.cpu_cost_mean == pytest.approx(4.0)
    assert a.memory_cost_mean == pytest.approx(1.0)


def test_acceptance_2_expire_releases_resources() -> None:
    """② process expire → projection 正确释放资源。

    这是裁定 B 的**资源层语义**落地：进程生命周期结束 → 释放 CPU/RAM → 预算回补。
    """
    procs = [make_proc("p1", 4.0, 2.0), make_proc("p2", 6.0, 3.0)]
    before = mb.available_budget(procs, 20.0, 10.0)
    assert before.cpu_used == pytest.approx(10.0)
    assert before.available_cpu == pytest.approx(10.0)

    # 模拟 expire()：从集合里移除 p2
    after = mb.available_budget([procs[0]], 20.0, 10.0)

    assert after.cpu_used == pytest.approx(before.cpu_used - 6.0)
    assert after.memory_used == pytest.approx(before.memory_used - 3.0)
    assert after.available_cpu == pytest.approx(before.available_cpu + 6.0)
    assert after.available_memory == pytest.approx(before.available_memory + 3.0)
    assert after.pressure < before.pressure
    assert after.resource_ratio > before.resource_ratio


def test_acceptance_2_expire_releases_resources_in_real_env() -> None:
    """② 用真实 SoftEnvironment 验：`processes.expire()` 之后投影确实回补。"""
    env = SoftEnvironment.start(cfg(seed=5))
    env.run(60)
    cpu_b, mem_b = mb.default_budgets(env.cfg)

    before = mb.project_from_state(env.state, cpu_budget=cpu_b, memory_budget=mem_b)

    # 手动把一半进程的到期时间拉到当前 tick —— 下次 expire() 就会回收它们
    victims = list(env.state.sandbox_processes.values())[: max(1, len(env.state.sandbox_processes) // 2)]
    freed_cpu = sum(p.cpu_cost for p in victims)
    for p in victims:
        p.expires_at = env.state.tick

    from soft_environment import processes as proc_mod

    removed = proc_mod.expire(env.state)
    assert set(removed) == {p.id for p in victims}

    after = mb.project_from_state(env.state, cpu_budget=cpu_b, memory_budget=mem_b)

    assert after.process_count == before.process_count - len(victims)
    assert after.cpu_used == pytest.approx(before.cpu_used - freed_cpu)
    assert after.available_cpu == pytest.approx(before.available_cpu + freed_cpu)
    assert after.pressure <= before.pressure


def test_acceptance_2_dead_flag_also_releases() -> None:
    """`alive=False`（已死但还挂在容器里）也必须停止占用 —— 不能只认"移除"。"""
    procs = [make_proc("p1", 4.0, 2.0), make_proc("p2", 6.0, 3.0, alive=False)]
    proj = mb.available_budget(procs, 20.0, 10.0)
    assert proj.process_count == 1
    assert proj.cpu_used == pytest.approx(4.0)
    assert proj.memory_used == pytest.approx(2.0)

    load = mb.project_process_load(procs)
    assert load.skipped_dead == 1


def test_acceptance_3_bridge_does_not_mutate_input_objects() -> None:
    """③ bridge 不修改输入对象（逐字段比对）。"""
    procs = [make_proc("p1", 3.0, 1.5), make_proc("p2", 2.0, 2.5, alive=False)]
    snapshot_before = [copy.deepcopy(p.to_dict()) for p in procs]

    mb.project_process_load(procs)
    mb.available_budget(procs, 10.0, 10.0)

    assert [p.to_dict() for p in procs] == snapshot_before


def test_acceptance_3_bridge_does_not_mutate_real_state() -> None:
    """③ 更硬的口径：调用前后 `state.fingerprint(rng)` **完全不变**。

    用指纹而不是逐字段比对 —— 任何一个字段（包括 events / counters /
    pressure / reclaimed）被动过都会被立刻抓到。
    """
    env = SoftEnvironment.start(cfg(seed=11))
    env.run(80)

    fp_before = env.state.fingerprint(env._rng.getstate())
    summary_before = copy.deepcopy(env.state.summary())

    cpu_b, mem_b = mb.default_budgets(env.cfg)
    mb.project_from_state(env.state, env.cfg)              # 走 cfg 推导预算
    mb.project_from_state(env.state, cpu_budget=cpu_b, memory_budget=mem_b)
    mb.project_process_load(env_processes(env))

    assert env.state.fingerprint(env._rng.getstate()) == fp_before
    assert env.state.summary() == summary_before


def test_acceptance_4_projection_identical_after_snapshot_restore() -> None:
    """④ snapshot / restore 后 projection 完全一致。"""
    env = SoftEnvironment.start(cfg(seed=13))
    env.run(150)

    blob = env.snapshot()
    a = mb.project_from_state(env.state, env.cfg)

    restored = SoftEnvironment.restore(blob)
    b = mb.project_from_state(restored.state, restored.cfg)

    assert a == b
    assert a.to_dict() == b.to_dict()


def test_acceptance_4_projection_identical_after_restore_and_continue() -> None:
    """④ 更强口径：恢复后**继续跑**，投影仍与连续运行一致。

    这保证 bridge 不会在时间推进中引入任何隐藏状态。
    """
    base = cfg(seed=17)
    cpu_b, mem_b = mb.default_budgets(base)

    continuous = SoftEnvironment.start(base)
    continuous.run(200)
    fp_cont = continuous.fingerprint()
    proj_cont = mb.project_from_state(continuous.state,
                                     cpu_budget=cpu_b, memory_budget=mem_b)

    split = SoftEnvironment.start(base)
    split.run(90)
    restored = SoftEnvironment.restore(split.snapshot())
    restored.run(110)

    assert restored.fingerprint() == fp_cont
    proj_restored = mb.project_from_state(restored.state,
                                          cpu_budget=cpu_b, memory_budget=mem_b)
    assert proj_restored == proj_cont


# ==========================================================================
# 二、5 项边界
# ==========================================================================
def test_boundary_zero_processes() -> None:
    """0 processes → 完全不占用，资源比例满格，不超预算。"""
    proj = mb.available_budget([], 100.0, 50.0)
    assert proj.process_count == 0
    assert proj.cpu_used == 0.0
    assert proj.memory_used == 0.0
    assert proj.cpu_ratio == 0.0
    assert proj.memory_ratio == 0.0
    assert proj.pressure == 0.0
    assert proj.resource_ratio == 1.0
    assert proj.available_cpu == pytest.approx(100.0)
    assert proj.available_memory == pytest.approx(50.0)
    assert proj.over_budget is False
    assert proj.dominant == "none"

    load = mb.project_process_load([])
    assert load.empty is True
    assert load.cpu_cost_mean == 0.0          # 不除零
    assert load.cpu_cost_min == 0.0


def test_boundary_max_processes_saturates_budget() -> None:
    """满池 → 预算恰好耗尽：pressure=1.0，available=0。"""
    c = cfg(max_processes=4)
    cpu_b, mem_b = mb.default_budgets(c)

    # 满池 = 4 个进程，每个取成本区间的均值
    mean_cpu = sum(c.spawn.proc_cpu_cost_range) / 2
    mean_mem = sum(c.spawn.proc_mem_cost_range) / 2
    procs = [make_proc(f"p{i}", mean_cpu, mean_mem) for i in range(4)]

    proj = mb.available_budget(procs, cpu_b, mem_b)
    assert proj.process_count == 4
    assert proj.cpu_ratio == pytest.approx(1.0)
    assert proj.memory_ratio == pytest.approx(1.0)
    assert proj.pressure == pytest.approx(1.0)
    assert proj.resource_ratio == pytest.approx(0.0)
    assert proj.available_cpu == pytest.approx(0.0, abs=1e-9)
    assert proj.available_memory == pytest.approx(0.0, abs=1e-9)
    # 恰好等于预算不算"超出"（严格大于才算）
    assert proj.over_budget is False
    # 两侧等紧 → 没有单一约束
    assert proj.dominant == "none"


def test_boundary_zero_cpu_budget() -> None:
    """cpu_budget = 0 的两侧口径都要明确。"""
    # 无占用：不饱和
    idle = mb.available_budget([], 0.0, 10.0)
    assert idle.cpu_ratio == 0.0
    assert idle.available_cpu == 0.0
    assert idle.over_budget is False

    # 有占用：饱和 + 超预算
    busy = mb.available_budget([make_proc("p1", 1.0, 0.0)], 0.0, 10.0)
    assert busy.cpu_ratio == 1.0
    assert busy.available_cpu == 0.0
    assert busy.over_budget is True
    assert busy.dominant == "cpu"


def test_boundary_zero_memory_budget() -> None:
    idle = mb.available_budget([], 10.0, 0.0)
    assert idle.memory_ratio == 0.0
    assert idle.available_memory == 0.0
    assert idle.over_budget is False

    busy = mb.available_budget([make_proc("p1", 0.0, 2.0)], 10.0, 0.0)
    assert busy.memory_ratio == 1.0
    assert busy.available_memory == 0.0
    assert busy.over_budget is True
    assert busy.dominant == "memory"


def test_boundary_over_budget() -> None:
    """超预算 → available 归零（**永不为负**）、ratio 饱和、flag 置位、超量可见。"""
    procs = [make_proc("p1", 50.0, 30.0)]
    proj = mb.available_budget(procs, 10.0, 10.0)

    assert proj.over_budget is True
    assert proj.available_cpu == 0.0          # 不是 -40.0
    assert proj.available_memory == 0.0       # 不是 -20.0
    assert proj.cpu_ratio == 1.0
    assert proj.memory_ratio == 1.0
    assert proj.pressure == 1.0
    assert proj.resource_ratio == 0.0
    # 超出的**量**必须仍然可见，不能被 clamp 掩盖
    assert proj.cpu_used == pytest.approx(50.0)
    assert proj.memory_used == pytest.approx(30.0)


def test_boundary_dominant_picks_the_binding_constraint() -> None:
    """dominant 必须指向**最紧**的那一侧 —— 资源闸门要认它。"""
    cpu_bound = mb.available_budget([make_proc("p1", 9.0, 1.0)], 10.0, 100.0)
    assert cpu_bound.dominant == "cpu"

    mem_bound = mb.available_budget([make_proc("p1", 1.0, 90.0)], 100.0, 100.0)
    assert mem_bound.dominant == "memory"


def test_boundary_malformed_cost_is_counted_not_swallowed() -> None:
    """坏字段（负值 / NaN / inf）→ 按 0 计，但必须**被计数暴露**。"""
    procs = [
        make_proc("ok", 2.0, 1.0),
        make_proc("neg", -5.0, 1.0),
        make_proc("nan", float("nan"), 1.0),
        make_proc("inf", float("inf"), 1.0),
    ]
    load = mb.project_process_load(procs)
    assert load.count == 4
    assert load.skipped_invalid == 3
    # 负值 / NaN / inf 全部按 0 计 → 总和只有 ok 的贡献
    assert load.cpu_used == pytest.approx(2.0)
    assert load.cpu_cost_min == 0.0
    assert load.cpu_cost_max == pytest.approx(2.0)


# ==========================================================================
# 三、边界纪律
# ==========================================================================
def test_bridge_does_not_import_life() -> None:
    """`bridge` 不得依赖冻结的 `life/` —— 2b-A 只做资源投影，不碰生命层。"""
    import sys

    for name in list(sys.modules):
        if name == "life" or name.startswith("life."):
            del sys.modules[name]

    importlib.reload(mb)
    assert not any(n == "life" or n.startswith("life.") for n in sys.modules)


def test_module_has_no_mutable_global_state() -> None:
    """模块级不得有可变对象（缓存 / 累加器）—— 否则同一输入会给出不同输出。"""
    offenders = []
    for name, value in vars(mb).items():
        if name.startswith("__"):
            continue
        if isinstance(value, (list, dict, set, bytearray)):
            offenders.append(f"{name}={type(value).__name__}")
    assert not offenders, f"模块级可变状态：{offenders}"


def test_projections_are_frozen() -> None:
    """输出拿到手就改不了 —— 防止下游"顺手改一下"污染投影。"""
    proj = mb.available_budget([make_proc("p1", 1.0, 1.0)], 10.0, 10.0)
    with pytest.raises(FrozenInstanceError):
        proj.cpu_used = 999.0  # type: ignore[misc]

    load = mb.project_process_load([make_proc("p1", 1.0, 1.0)])
    with pytest.raises(FrozenInstanceError):
        load.count = 999  # type: ignore[misc]


def test_available_budget_accepts_a_generator_without_consuming_it_twice() -> None:
    """生成器也要能用（只遍历一次，不 materialize 到全局）。"""
    procs = [make_proc(f"p{i}", 1.0, 1.0) for i in range(5)]
    proj = mb.available_budget(iter(procs), 10.0, 10.0)
    assert proj.process_count == 5
    assert proj.cpu_used == pytest.approx(5.0)


def test_project_from_state_requires_budget_or_cfg() -> None:
    env = SoftEnvironment.start(cfg())
    with pytest.raises(ValueError):
        mb.project_from_state(env.state)


def test_default_budgets_scale_with_max_processes() -> None:
    small = mb.default_budgets(cfg(max_processes=8))
    large = mb.default_budgets(cfg(max_processes=32))
    assert large[0] == pytest.approx(small[0] * 4)
    assert large[1] == pytest.approx(small[1] * 4)


def test_to_environment_pressure_maps_ratios_to_the_documented_channels() -> None:
    """`to_environment_pressure` 的映射口径锁死（2b-B 接线时不许各写一份）。"""
    proj = mb.available_budget([make_proc("p1", 8.0, 4.0)], 10.0, 10.0)
    assert proj.cpu_ratio == pytest.approx(0.8)
    assert proj.memory_ratio == pytest.approx(0.4)
    assert proj.pressure == pytest.approx(0.8)

    p = mb.to_environment_pressure(proj)
    assert p.cpu == pytest.approx(0.8)
    assert p.memory == pytest.approx(0.4)
    # resource = max(cpu, memory) = 算力侧稀缺度（不是 1 - 剩余比例，两者恰好相等）
    assert p.resource == pytest.approx(0.8)
    assert p.compute_availability == pytest.approx(0.2)
    assert p.level == "WARNING"

    # 关键区分：稀缺度(max) ≠ 环境压力(mean)
    assert p.resource_scarcity == pytest.approx(0.8)
    assert p.environment_pressure == pytest.approx(0.6)
    assert p.resource_scarcity != p.environment_pressure

    # 不碰输入
    assert proj.cpu_ratio == pytest.approx(0.8)


def test_to_environment_pressure_levels_follow_the_ladder() -> None:
    cases = [(0.0, "NORMAL"), (0.70, "WARNING"), (0.85, "CRITICAL"), (0.95, "EMERGENCY")]
    for ratio, expected in cases:
        proj = mb.available_budget([make_proc("p1", ratio * 10, 0.0)], 10.0, 10.0)
        assert mb.to_environment_pressure(proj).level == expected, ratio
