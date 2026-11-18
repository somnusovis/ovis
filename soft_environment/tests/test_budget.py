"""Phase 2b-B 测试：预算口径 + 预算闸门接通。

核心要锁住的三件事：

1. **预算口径只有一份** —— `derive_budgets` / `cfg.budgets()` / `bridge.default_budgets`
   三者必须给出同一个数，不许各写一套公式。
2. **默认零行为变更** —— `enforce_budget=False` 时，**无 organism 场景**的指纹
   必须仍是既有基线。这是"2b-B / Q10 / Phase 3 没有偷偷改掉已证明的东西"的硬证据。
3. **闸门真的是天花板** —— 打开后从不越界（`over_budget` 恒 False），
   且预算越紧存活越少（单调）。
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from bridge import metabolism as mb
from soft_environment import processes as proc_mod
from soft_environment.config import (
    NO_ORGANISM_FINGERPRINT,
    NO_ORGANISM_FINGERPRINT_ABUNDANCE_ON,
    SoftEnvConfig,
    SpawnConfig,
    derive_budgets,
)
from soft_environment.environment import SoftEnvironment
from soft_environment.state import SandboxProcess, SoftWorldState

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ==========================================================================
# 环境级回归锁 —— **一律用"无 organism 场景"**（用户 2026-09-21 确认的口径）
# ==========================================================================
# 原话：
#   "第 2 条不要理解成'每增加一个 organism 后指纹还必须完全等于单纯
#    Soft Environment'。正确口径应该是：**Phase 3 不得改变'无 organism 场景'
#    的既有基线。**"
#
# 所以环境级锁全部用 population=0：`_create_organism` 从不被调用，
# 因此这些值对**生物状态的任何演化永久免疫**（Phase 3 / 4 / 5 都不该动它们）。
#
# 值来自 `soft_environment.config`（**单一真相源**）。
# 2026-09-22 裁定 4：`abundance_feedback` 默认 OFF（世界规则是"稀缺 → 竞争加剧"，
# 不是"稀缺 → 环境自动补充"），所以锚点从 legacy 值换到当前值。
# 两个值都在 `config` 里登记，见下面的 `test_abundance_feedback_*`。
#
# 同上，但按 **Q10 之前**的形状（`to_dict()` 里含事件窗口）。
# 它同时是"Q10 只动了表示层"的硬证据：见 test_q10_does_not_change_the_simulation。
NO_ORGANISM_FINGERPRINT_2A_VIEW = "acb2806b6194227c"
# legacy：同一条 2a-view 指纹在**旧世界规则**（`abundance_feedback=True`）下的值。
NO_ORGANISM_FINGERPRINT_2A_VIEW_ABUNDANCE_ON = "363c64f3d668156d"

# ---- 以下是**历史记录**，不再作为断言 ----
#   Q10 后 / Phase 3 前，population=1：0ff1fbf5df5c9fdf
#   Phase 2a 的 population=1：        91a91a7a3962493c
# Phase 3 扩展 `OrganismRecord`（补 life 字段）后，population≥1 的指纹
# **必然**改变 —— 生物状态变多了。那不是回归，是预期的。见计划 §20.11。


def fingerprint_2a_view(env: SoftEnvironment) -> str:
    """按 **Q10 之前**的形状重算指纹：`to_dict()` 里放回 `events`。

    2a 的事件 dict 没有 `seq`（那是 Q10 才加的入队序号），所以先剥掉。
    这个函数的存在意义只有一个：**证明 Q10 只动了表示层**。
    """
    st = env.state
    d = st.to_dict()
    d["events"] = [{k: v for k, v in e.items() if k != "seq"} for e in st.events]
    payload = json.dumps(d, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    h = hashlib.sha256()
    h.update(payload.encode("utf-8"))
    h.update(b"|rng|")
    h.update(repr(env._rng.getstate()).encode("utf-8"))
    return h.hexdigest()


def base_cfg(**kw) -> SoftEnvConfig:
    base = dict(seed=0, population=1, initial_food=16, initial_processes=8)
    base.update(kw)
    return SoftEnvConfig(**base)


def no_organism_cfg(**kw) -> SoftEnvConfig:
    """环境级回归锁专用：**population=0**，世界演化与 organism 完全解耦。"""
    base = dict(seed=0, population=0, initial_food=16, initial_processes=8)
    base.update(kw)
    return SoftEnvConfig(**base)


# ==========================================================================
# 一、预算口径：只有一份
# ==========================================================================
def test_derive_budgets_is_max_pool_cost() -> None:
    """口径定义：满池成本 = 预算。"""
    sp = SpawnConfig(proc_cpu_cost_range=(1.0, 8.0), proc_mem_cost_range=(1.0, 4.0))
    cpu_b, mem_b = derive_budgets(64, sp)
    assert cpu_b == pytest.approx(64 * 4.5)
    assert mem_b == pytest.approx(64 * 2.5)


def test_derive_budgets_zero_max_processes() -> None:
    assert derive_budgets(0, SpawnConfig()) == (0.0, 0.0)


def test_cfg_budgets_defaults_to_derived() -> None:
    cfg = base_cfg()
    assert cfg.budgets() == pytest.approx(derive_budgets(cfg.max_processes, cfg.spawn))


def test_cfg_budgets_explicit_overrides() -> None:
    cfg = base_cfg(cpu_budget=100.0, memory_budget=50.0)
    assert cfg.budgets() == (100.0, 50.0)


def test_cfg_budgets_partial_override() -> None:
    """只给一个也要能工作，另一个走推导。"""
    cfg = base_cfg(cpu_budget=999.0)
    cpu_b, mem_b = cfg.budgets()
    assert cpu_b == 999.0
    assert mem_b == pytest.approx(derive_budgets(cfg.max_processes, cfg.spawn)[1])


def test_bridge_default_budgets_delegates_to_derive_budgets() -> None:
    """**单一真相源**：bridge 不许自己再写一份"满池成本"公式。"""
    cfg = base_cfg()
    assert mb.default_budgets(cfg) == pytest.approx(
        derive_budgets(cfg.max_processes, cfg.spawn)
    )
    assert mb.resolve_budgets(cfg) == cfg.budgets()


def test_bridge_respects_explicit_config_budget() -> None:
    cfg = base_cfg(cpu_budget=123.0, memory_budget=45.0)
    assert mb.resolve_budgets(cfg) == (123.0, 45.0)
    proj = mb.project_from_state(SoftEnvironment.start(cfg).state, cfg)
    assert proj.cpu_budget == pytest.approx(123.0)
    assert proj.memory_budget == pytest.approx(45.0)


# ==========================================================================
# 二、默认零行为变更（回归锁）
# ==========================================================================
def test_default_enforce_is_off() -> None:
    assert SoftEnvConfig().enforce_budget is False


def test_enforce_off_preserves_the_no_organism_baseline() -> None:
    """**2b-B 的硬约束**：默认配置下，无 organism 场景的指纹必须仍是既有基线。

    用 population=0 而不是 population=1 —— 见文件头的口径说明：
    Phase 3 之后有 organism 的场景指纹**必然**随生物状态演化而变。
    """
    env = SoftEnvironment.start(no_organism_cfg())
    env.run(1000)
    assert env.fingerprint()[:16] == NO_ORGANISM_FINGERPRINT


def test_q10_does_not_change_the_simulation() -> None:
    """**Q10 的核心证据**：事件移出快照是纯表示层改动，不碰行为、不碰 RNG。

    判据：把事件窗口按 2a 形状放回 `to_dict()`，指纹**精确**回到 Q10 之前的值。
    这同时证明了三件事：

    1. 世界状态（资源 / 进程 / 压力 / 计数器 / 回收量）与 2a 逐字节相同；
    2. RNG 流与 2a 逐位相同（`|rng|` 段一并参与哈希）；
    3. 事件内容本身也与 2a 相同（只是多了 Q10 新增的入队序号 `seq`）。

    ⚠️ **在无 organism 场景下验证**：`OrganismRecord` 后来在 Phase 3 被扩展，
    population≥1 的 `to_dict()` 因此变了 —— 那不是 Q10 的问题，也不该让
    这条证据失效。population=0 永远不碰 organism，所以它对 Phase 3+ 免疫。
    """
    env = SoftEnvironment.start(no_organism_cfg())
    env.run(1000)
    assert fingerprint_2a_view(env)[:16] == NO_ORGANISM_FINGERPRINT_2A_VIEW


# ==========================================================================
# 二·补、双基线登记（裁定 4，2026-09-22）
# ==========================================================================
# 用户原话：
#   "不要为了保住旧 fingerprint 反过来违背已经确定的世界规则。"
#   世界规则 = `资源减少 → 稀缺 → 竞争加剧`，**不是** `资源减少 → 环境自动补充`。
#   所以 `abundance_multiplier` 默认 OFF，旧锚点降级为 legacy，另立当前锚点。
#
# 这一组测试的存在意义：**把"世界规则版本变更"与"代码回归"分开。**
#   以后看到 fingerprint 变了，先看它落在哪条锚点上：
#     落在 legacy 锚点 → 说明是 `abundance_feedback` 开关被打开了（世界规则版本不同）
#     两条都不落       → 才是代码回归
# 两条锚点都由**同一个函数**在同一个场景下复现，差别只有 `abundance_feedback` 一个布尔。
# ==========================================================================
def _no_organism_fingerprint_with(abundance_feedback: bool) -> str:
    """population=0 场景跑 1000 tick 的指纹；唯一变量是 `abundance_feedback`。"""
    cfg = SoftEnvConfig(
        seed=0,
        population=0,
        initial_food=16,
        initial_processes=8,
        spawn=SpawnConfig(abundance_feedback=abundance_feedback),
    )
    env = SoftEnvironment.start(cfg)
    env.run(1000)
    return env.fingerprint()[:16]


def test_abundance_feedback_defaults_to_off() -> None:
    """**裁定 4 的硬约束**：默认必须是 OFF。

    默认打开会直接违背已定世界规则（稀缺 → 竞争加剧），
    而不是"少了一个优化"。
    """
    assert SpawnConfig().abundance_feedback is False
    assert SoftEnvConfig().spawn.abundance_feedback is False


def test_current_world_rules_baseline_is_reproducible() -> None:
    """当前正式世界规则（`abundance_feedback=False`）的回归锚点。

    ⚠️ 这个值就是**当前的 `NO_ORGANISM_FINGERPRINT`**。
    它变了 = 当前世界规则的代码实现变了，必须能解释清楚。
    """
    assert _no_organism_fingerprint_with(False) == NO_ORGANISM_FINGERPRINT


def test_legacy_baseline_abundance_on_is_reproducible() -> None:
    """legacy 世界规则（`abundance_feedback=True`）的回归锚点。

    旧值是 `54e7f83aa72039a0` —— 关闭 abundance 之前，全项目所有回归锁
    用的都是它。**保留它不是为了继续用它，而是为了让"版本差异"可被精确识别。**
    """
    assert _no_organism_fingerprint_with(True) == NO_ORGANISM_FINGERPRINT_ABUNDANCE_ON


def test_the_two_baselines_are_actually_different() -> None:
    """两条锚点必须真的不同 —— 否则这个开关是死代码，双基线方案毫无意义。

    这条测试同时是**开关确实接通了**的证据：如果哪天有人把
    `resources.spawn_multiplier` 里的 `if cfg.spawn.abundance_feedback:` 删掉，
    两条锚点会塌缩成同一条，这里立刻炸。
    """
    assert NO_ORGANISM_FINGERPRINT != NO_ORGANISM_FINGERPRINT_ABUNDANCE_ON
    assert _no_organism_fingerprint_with(False) != _no_organism_fingerprint_with(True)


def test_legacy_2a_view_baseline_is_reproducible() -> None:
    """2a-view 形状下的 legacy 锚点，同样钉住（Q10 表示层 + 旧世界规则）。"""
    cfg = SoftEnvConfig(
        seed=0,
        population=0,
        initial_food=16,
        initial_processes=8,
        spawn=SpawnConfig(abundance_feedback=True),
    )
    env = SoftEnvironment.start(cfg)
    env.run(1000)
    assert fingerprint_2a_view(env)[:16] == NO_ORGANISM_FINGERPRINT_2A_VIEW_ABUNDANCE_ON


def test_world_fingerprint_ignores_the_event_window() -> None:
    """世界指纹**不看**事件窗口：清空窗口不该改变指纹。

    这正是 Q10 能在快照里丢掉事件窗口的前提 —— 否则"恢复后继续跑"
    与"连续跑"的指纹必然不同。
    """
    env = SoftEnvironment.start(base_cfg())
    env.run(300)
    before = env.fingerprint()
    env.state.events.clear()          # 模拟恢复后的空窗口
    assert env.fingerprint() == before


def test_enforce_off_ignores_tight_budget() -> None:
    """闸门关着时，给再紧的预算也不该影响行为。"""
    loose = SoftEnvironment.start(base_cfg(enforce_budget=False))
    loose.run(400)

    tight = SoftEnvironment.start(
        base_cfg(enforce_budget=False, cpu_budget=1.0, memory_budget=1.0))
    tight.run(400)

    assert tight.fingerprint() == loose.fingerprint()


def test_new_config_fields_are_inert_by_default() -> None:
    """新增配置字段不得进入状态指纹（cfg 不在 state.to_dict() 里）。"""
    a = SoftEnvironment.start(base_cfg())
    b = SoftEnvironment.start(base_cfg(cpu_budget=1e9, memory_budget=1e9))
    a.run(200)
    b.run(200)
    assert a.fingerprint() == b.fingerprint()


# ==========================================================================
# 三、闸门：天花板，不是越界检测
# ==========================================================================
def test_gate_binds_when_budget_is_tight() -> None:
    """预算收紧 → 存活进程数单调下降。"""
    alive = []
    for cpu_b, mem_b in [(288.0, 160.0), (100.0, 60.0), (48.0, 30.0), (24.0, 15.0)]:
        cfg = base_cfg(enforce_budget=True, cpu_budget=cpu_b, memory_budget=mem_b)
        env = SoftEnvironment.start(cfg)
        env.run(1000)
        alive.append(len(env.state.alive_processes()))

    assert alive == sorted(alive, reverse=True), f"不单调：{alive}"
    assert alive[0] > alive[-1], f"闸门完全没起作用：{alive}"


def test_gate_never_allows_overshoot() -> None:
    """**天花板语义**：打开闸门后 `over_budget` 必须恒为 False。"""
    cfg = base_cfg(enforce_budget=True, cpu_budget=60.0, memory_budget=35.0)
    env = SoftEnvironment.start(cfg)
    for _ in range(600):
        env.tick()
        proj = mb.project_from_state(env.state, cfg)
        assert proj.over_budget is False, f"tick={env.state.tick} 越界了"
        assert proj.cpu_used <= proj.cpu_budget
        assert proj.memory_used <= proj.memory_budget


def test_gate_rejection_does_not_consume_rng() -> None:
    """拒绝必须在抽随机数**之前**发生 —— 否则会无意义地推进 RNG 流。

    做法：造一个已经吃满预算的 state，调 `try_spawn`，
    断言返回 None **且** rng 状态一字未动。
    """
    cfg = base_cfg(enforce_budget=True, cpu_budget=10.0, memory_budget=10.0)
    state = SoftWorldState(seed=0)
    # 一个贵的进程直接把预算吃满
    state.sandbox_processes["proc_000001"] = SandboxProcess(
        id="proc_000001", cpu_cost=10.0, memory_cost=10.0,
        location="zone_00", spawn_tick=0, expires_at=10_000,
    )

    rng = random.Random(1234)
    before = rng.getstate()

    assert proc_mod.try_spawn(state, rng, cfg) is None
    assert rng.getstate() == before, "被拒绝时不该消耗 RNG"


def test_gate_does_not_fire_when_headcount_cap_already_rejects() -> None:
    """人头闸门先于预算闸门；两道都关时返回 None 且不消耗 RNG。"""
    cfg = base_cfg(max_processes=1, enforce_budget=True)
    state = SoftWorldState(seed=0)
    state.sandbox_processes["proc_000001"] = SandboxProcess(
        id="proc_000001", cpu_cost=1.0, memory_cost=1.0,
        location="zone_00", spawn_tick=0, expires_at=10_000,
    )
    rng = random.Random(99)
    before = rng.getstate()
    assert proc_mod.try_spawn(state, rng, cfg) is None
    assert rng.getstate() == before


def test_gate_still_spawns_when_budget_is_ample() -> None:
    """预算充裕时闸门不该误伤。"""
    cfg = base_cfg(enforce_budget=True, cpu_budget=1e6, memory_budget=1e6)
    state = SoftWorldState(seed=0)
    rng = random.Random(7)
    proc = proc_mod.try_spawn(state, rng, cfg)
    assert proc is not None
    assert proc.id in state.sandbox_processes


def test_gate_result_is_deterministic() -> None:
    cfg = base_cfg(enforce_budget=True, cpu_budget=50.0, memory_budget=30.0)
    a = SoftEnvironment.start(cfg)
    a.run(300)
    b = SoftEnvironment.start(cfg)
    b.run(300)
    assert a.fingerprint() == b.fingerprint()


def test_gate_restore_determinism() -> None:
    """打开闸门后，确定性恢复仍须成立。"""
    from simulation.engine import verify_restore

    cfg = base_cfg(enforce_budget=True, cpu_budget=50.0, memory_budget=30.0)
    r = verify_restore(cfg, ticks=300, split=140)
    assert r["match"] is True


# ==========================================================================
# 四、裁定 B 的资源层语义：expire → 释放
# ==========================================================================
def test_expire_releases_budget_in_real_environment() -> None:
    """`SandboxProcess.expire()` → 预算回补（§17.4 裁定 B 的资源层语义）。"""
    cfg = base_cfg()
    env = SoftEnvironment.start(cfg)
    env.run(80)

    before = mb.project_from_state(env.state, cfg)
    victims = list(env.state.sandbox_processes.values())[:5]
    freed = sum(p.cpu_cost for p in victims)
    for p in victims:
        p.expires_at = env.state.tick
    removed = proc_mod.expire(env.state)
    after = mb.project_from_state(env.state, cfg)

    assert len(removed) == 5
    assert after.cpu_used == pytest.approx(before.cpu_used - freed)
    assert after.available_cpu > before.available_cpu
    assert after.pressure <= before.pressure


# ==========================================================================
# 五、台账里要能看到投影
# ==========================================================================
def test_engine_metrics_records_resource_projection(tmp_path: Path) -> None:
    from simulation.engine import EngineConfig, SimulationEngine

    env = SoftEnvironment.start(base_cfg())
    eng = SimulationEngine(env, EngineConfig(out_dir=tmp_path, snapshot_every=0))
    eng.run(30)

    first = json.loads((tmp_path / "metrics.jsonl").read_text(
        encoding="utf-8").splitlines()[0])
    for key in ("budget_pressure", "budget_resource_ratio", "budget_dominant",
                "budget_over", "cpu_used_cu", "memory_used_cu"):
        assert key in first, f"metrics 缺字段 {key}"
    assert first["budget_over"] is False


def test_engine_recording_projection_does_not_change_fingerprint(tmp_path: Path) -> None:
    """记投影是只读操作，不该改变结果（同样用无 organism 场景）。"""
    from simulation.engine import EngineConfig, SimulationEngine

    env = SoftEnvironment.start(no_organism_cfg())
    eng = SimulationEngine(env, EngineConfig(out_dir=tmp_path, snapshot_every=0))
    eng.run(1000)

    assert eng.env.fingerprint()[:16] == NO_ORGANISM_FINGERPRINT


# ==========================================================================
# 六、边界纪律：soft_environment 不许反向依赖 bridge
# ==========================================================================
def test_soft_environment_does_not_import_bridge() -> None:
    """方向铁律：`soft_environment` → 不得 → `bridge`。

    在**独立子进程**里导入 `soft_environment`，断言 `bridge` 没被拉起来。
    """
    code = (
        "import sys\n"
        "import soft_environment.environment\n"
        "import soft_environment.processes\n"
        "import soft_environment.pressure\n"
        "bad = [m for m in sys.modules if m == 'bridge' or m.startswith('bridge.')]\n"
        "print('BRIDGE_LOADED=' + repr(bad))\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, encoding="utf-8", cwd=str(PROJECT_ROOT))
    assert r.returncode == 0, r.stderr[-2000:]
    assert "BRIDGE_LOADED=[]" in r.stdout, r.stdout


def test_soft_environment_does_not_import_life() -> None:
    """方向铁律：`soft_environment` → 不得 → `life`（冻结参考实现）。"""
    code = (
        "import sys\n"
        "import soft_environment.environment\n"
        "bad = [m for m in sys.modules if m == 'life' or m.startswith('life.')]\n"
        "print('LIFE_LOADED=' + repr(bad))\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, encoding="utf-8", cwd=str(PROJECT_ROOT))
    assert r.returncode == 0, r.stderr[-2000:]
    assert "LIFE_LOADED=[]" in r.stdout, r.stdout


def test_life_baseline_still_clean() -> None:
    """`life/` 全程未被改动（2b-A / 2b-B 都只读它）。"""
    r = subprocess.run(
        [sys.executable, "runs/baselines/life-baseline-phase13/freeze.py", "verify"],
        capture_output=True, text=True, encoding="utf-8", cwd=str(PROJECT_ROOT),
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "[CLEAN]" in r.stdout
