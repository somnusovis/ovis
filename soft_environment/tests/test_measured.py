"""Phase 4-A 测试：外生输入层（记录 / 回放）。

## 这一层要解决的冲突

```
法则二 "资源是真的"  →  世界必须吃真实机器读数
Phase 2a 不变量      →  snapshot → restore → 逐位一致
```

真实读数不可复现，所以两者直接对撞。解法是把读数当**外生输入流**：
录下来 → 进快照（只进游标 + 摘要）→ restore 时**重放**而不是重新采样。

## 四组必须锁住的东西

1. **零影响**（A 组）：`measured_source="none"` 时，`population=0` 的指纹
   必须仍是 `54e7f83aa72039a0` —— 跨阶段锚点一个字节都不能动。
2. **逐位一致**（C 组）：record 一次 → replay → **同一指纹**；
   replay 到一半 → 快照 → 恢复 → 跑完，仍是同一指纹。
3. **失败必须响亮**（D 组）：六条错配路径**全部抛异常**。
   这一层的全部价值就是消灭"不会报错的错"：
   拼错的 mode 悄悄退化成 `none`、拿错日志悄悄跑出另一条轨迹 ——
   两者都会给出一个看起来正常的错误结果。
4. **RNG 隔离**（E 组）：`measured` 路径算压力**一次 RNG 都不消耗**。
   这不是优化，是"回放逐位一致"的机制来源。

## 测试里绝不碰真机

所有采样器都是 `FakeSampler`（值只由 tick 决定）。真机读数不可复现，
拿它做断言等于把测试绑在开发机负载上。
"""

from __future__ import annotations

import inspect
import json
import random
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from soft_environment import pressure as pr
from soft_environment.config import (
    NO_ORGANISM_FINGERPRINT,
    PRESS_MEASURED,
    PRESS_SIMULATED,
    PressureConfig,
    SoftEnvConfig,
)
from soft_environment.environment import SoftEnvironment
from soft_environment.measured import (
    MEASURED_NONE,
    MEASURED_RECORD,
    MEASURED_REPLAY,
    MEASURED_SOURCES,
    MeasuredInput,
    MeasuredInputLog,
    MeasuredInputRecorder,
    MeasuredInputReplay,
    MeasuredInputSampler,
    make_measured_source,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 跨阶段锚点（与 test_budget.py 同一个口径：population=0）。
# 值来自 `soft_environment.config`（单一真相源）；2026-09-22 裁定 4
# 把 `abundance_feedback` 默认改成 OFF，锚点随世界规则版本变更。


# ==========================================================================
# 夹具：确定性假采样器 + 配置
# ==========================================================================
class FakeSampler(MeasuredInputSampler):
    """值只由 tick 决定。**不读真机**，所以断言可以精确到小数位。"""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def sample(self, tick: int) -> MeasuredInput:
        self.calls += 1
        c = (tick % 17) / 17.0
        return MeasuredInput(
            tick=tick,
            cpu_pct=c,
            mem_used_frac=0.20 + c / 2.0,
            mem_used_mb=1600.0,
            mem_total_mb=8192.0,
            disk_used_frac=0.40,
            disk_used_gb=32.0,
            disk_total_gb=80.0,
            proc_count=100 + tick % 7,
            sampled_at=1234.5,          # 刻意给个非零墙钟，用于验证它不进指纹
        )


class _ConstantSampler(MeasuredInputSampler):
    """恒定读数。用来把"某个分量对世界的影响"隔离出来测。"""

    def __init__(self, cpu: float = 0.1, mem: float = 0.2,
                 disk: float = 0.3, procs: int = 100) -> None:
        super().__init__()
        self._cpu, self._mem, self._disk, self._procs = cpu, mem, disk, procs

    def sample(self, tick: int) -> MeasuredInput:
        return MeasuredInput(
            tick=tick, cpu_pct=self._cpu, mem_used_frac=self._mem,
            mem_used_mb=self._mem * 8192.0, mem_total_mb=8192.0,
            disk_used_frac=self._disk, disk_used_gb=self._disk * 80.0,
            disk_total_gb=80.0, proc_count=self._procs, sampled_at=1.0)


def _measured_cfg(**over) -> SoftEnvConfig:
    """record + measured 压力的标准配置（population=0，跑得快）。"""
    base = dict(
        seed=0,
        population=0,
        measured_source=MEASURED_RECORD,
        pressure=PressureConfig(mode=PRESS_MEASURED),
    )
    base.update(over)
    return SoftEnvConfig(**base)


def _recording_env(ticks: int = 300, **over):
    """跑一段 record，返回 `(env, log)`。采样器换成确定性的。"""
    env = SoftEnvironment.start(_measured_cfg(**over))
    env._measured.sampler = FakeSampler()
    env.run(ticks)
    return env, env.measured_log


def _no_rng_spawn_cfg(**over) -> SoftEnvConfig:
    """让 `tick()` 里**只剩压力**这一个 RNG 消费者。

    做法：把两个 spawn 间隔推到 10**9（本测试永远跑不到），
    初始食物 / 进程都设 0。于是每 tick 的 RNG 消耗只可能来自压力那一步。
    """
    from soft_environment.config import SpawnConfig

    spawn = SpawnConfig(food_spawn_interval=10 ** 9, proc_spawn_interval=10 ** 9)
    return _measured_cfg(initial_food=0, initial_processes=0, spawn=spawn, **over)


# ==========================================================================
# A. 零影响 —— 默认场景必须一个字节都不变
# ==========================================================================
def test_none_mode_keeps_the_cross_stage_anchor():
    """`measured_source="none"`（默认）下，`population=0` 指纹必须仍是锚点。

    这是"Phase 4-A 没有偷偷改掉已证明的东西"的硬证据。
    """
    env = SoftEnvironment.start(SoftEnvConfig(seed=0, population=0))
    env.run(1000)
    assert env.fingerprint()[:16] == NO_ORGANISM_FINGERPRINT


def test_none_mode_never_sets_measured_fields():
    env = SoftEnvironment.start(SoftEnvConfig(seed=0, population=0))
    env.run(200)
    assert env.state.measured is None
    assert env.state.measured_cursor == 0
    assert env.measured is None
    assert env.measured_log is None
    # `measured` 为 None 时两个键**不进** to_dict() —— 这才是锚点不动的原因
    assert "measured" not in env.state.to_dict()
    assert "measured_cursor" not in env.state.to_dict()


def test_default_measured_source_is_none():
    assert SoftEnvConfig().measured_source == MEASURED_NONE
    assert SoftEnvConfig().pressure.mode == PRESS_SIMULATED
    assert MEASURED_SOURCES == (MEASURED_NONE, MEASURED_RECORD, MEASURED_REPLAY)


def test_measured_fields_do_not_leak_into_the_default_fingerprint():
    """反证：**只要** measured 有值，指纹就必须变。

    否则"读数不同的两个世界指纹相同"，而压力是由读数派生的 —— 那就自相矛盾了。
    """
    a = SoftEnvironment.start(SoftEnvConfig(seed=0, population=0))
    a.run(50)
    b = SoftEnvironment.start(SoftEnvConfig(seed=0, population=0))
    b.run(50)
    assert a.fingerprint() == b.fingerprint()

    b.state.measured = {"cpu_pct": 0.5}      # 手动塞一个读数
    b.state.measured_cursor = 1
    assert a.fingerprint() != b.fingerprint()
    assert "measured" in b.state.to_dict()


# ==========================================================================
# B. 读数对象 / 日志的单元行为
# ==========================================================================
def test_sampled_at_is_excluded_from_the_state_dict_but_kept_in_the_log_dict():
    m = FakeSampler().sample(3)
    assert m.to_dict()["sampled_at"] == 1234.5
    assert "sampled_at" not in m.to_state_dict()
    # 其余字段一个不少
    assert set(m.to_state_dict()) == set(m.to_dict()) - {"sampled_at"}


def test_measured_input_round_trips_through_dicts():
    """往返**幂等**：`from_dict(to_dict(m))` 再 `to_dict()` 必须与第一次完全相同。

    注意不是"原始对象 == 回读对象"：`to_dict()` 会把浮点 round 到 6 位
    （日志格式的契约，为了让落盘文件可比对）。所以精确判据是
    "round 一次之后再往返不再变化"。
    """
    m = FakeSampler().sample(9)
    once = m.to_dict()
    assert MeasuredInput.from_dict(once).to_dict() == once
    assert MeasuredInput.from_dict(once).to_dict() == MeasuredInput.from_dict(once).to_dict()
    # 已经 round 过的值必须逐位相等
    assert MeasuredInput.from_dict(once) == MeasuredInput.from_dict(once)

    # 状态形状缺 sampled_at → 回读得到默认 0.0（墙钟不是世界真相）
    assert MeasuredInput.from_dict(m.to_state_dict()).sampled_at == 0.0
    # 状态形状往返同样幂等
    st_once = m.to_state_dict()
    assert MeasuredInput.from_dict(st_once).to_state_dict() == st_once


def test_log_is_indexed_by_consumption_order_and_carries_the_tick():
    env, log = _recording_env(120)
    assert len(log) == 120
    assert env.state.measured_cursor == 120
    # entries[i] 就是世界在 tick=i+1 吃到的读数
    for i, m in enumerate(log):
        assert m.tick == i + 1


def test_log_at_raises_loudly_when_out_of_range():
    log = MeasuredInputLog([FakeSampler().sample(1)])
    with pytest.raises(IndexError, match="不够长"):
        log.at(1)
    with pytest.raises(IndexError, match="不能为负"):
        log.at(-1)


def test_log_digest_is_stable_and_changes_with_content():
    rows = [FakeSampler().sample(t) for t in range(1, 6)]
    a, b = MeasuredInputLog(rows), MeasuredInputLog(rows)
    assert a.digest() == b.digest()
    assert a.digest(3) != a.digest(5)                 # 前缀不同 → 摘要不同
    other = MeasuredInputLog([FakeSampler().sample(t) for t in range(1, 6)])
    other._entries[2] = replace(other._entries[2], cpu_pct=0.999)
    assert other.digest() != a.digest()
    # 墙钟不进摘要 —— 否则同一段日志在两台机器上重放会得到不同摘要
    shifted = MeasuredInputLog([replace(m, sampled_at=99999.0) for m in rows])
    assert shifted.digest() == a.digest()


def test_log_round_trips_through_jsonl(tmp_path):
    _, log = _recording_env(40)
    p = log.to_jsonl(tmp_path / "measured.jsonl")
    back = MeasuredInputLog.from_jsonl(p)
    assert back.digest() == log.digest()
    assert [m.to_dict() for m in back] == [m.to_dict() for m in log]
    # 一行一条，含 sampled_at
    lines = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 40 and all("sampled_at" in x for x in lines)


# ==========================================================================
# C. 核心：record → replay → restore 逐位一致
# ==========================================================================
def test_record_then_replay_is_bit_identical():
    """record 一次 → 用那份日志 replay → **同一指纹**。

    这是"外生输入通道无损"的判据，也是法则二与确定性能同时成立的证据。
    """
    a, log = _recording_env(300)
    fp_a = a.fingerprint()

    cfg_replay = replace(a.cfg, measured_source=MEASURED_REPLAY)
    b = SoftEnvironment.start(cfg_replay, measured_log=log)
    b.run(300)

    assert b.fingerprint() == fp_a
    assert b.state.measured == a.state.measured
    assert b.state.measured_cursor == a.state.measured_cursor == 300
    assert b.summary()["pressure"] == a.summary()["pressure"]


def test_replay_is_split_and_restorable():
    """replay 到一半 → 快照 → 恢复 → 跑完，仍与连续 replay 一致。

    `Snapshot = 世界状态 + RNG + 外生输入游标` 的落地验证：
    日志不在快照里，靠调用方传回来。
    """
    _, log = _recording_env(200)
    cfg_replay = replace(_measured_cfg(), measured_source=MEASURED_REPLAY)

    whole = SoftEnvironment.start(cfg_replay, measured_log=log)
    whole.run(200)

    part = SoftEnvironment.start(cfg_replay, measured_log=log)
    part.run(77)
    blob = part.snapshot()
    resumed = SoftEnvironment.restore(blob, measured_log=log)
    assert resumed.state.measured_cursor == 77          # 游标确实进了快照
    resumed.run(123)

    assert resumed.fingerprint() == whole.fingerprint()
    assert resumed.state.measured_cursor == 200


def test_snapshot_size_is_independent_of_the_log_length():
    """日志是**外部对象**：同 tick、同游标下，日志长 10 倍**不改变快照一个字节**。

    做法：两份日志共享同一个 100 条前缀，其中一份多出 900 条永不消费的尾巴。
    摘要只覆盖已消费前缀，所以两者都合法 —— 而快照必须完全相同。
    """
    _, log = _recording_env(100)
    long_tail = MeasuredInputLog(
        list(log.entries) + [FakeSampler().sample(t) for t in range(101, 1001)])
    assert len(log) == 100 and len(long_tail) == 1000

    cfg_replay = replace(_measured_cfg(), measured_source=MEASURED_REPLAY)
    a = SoftEnvironment.start(cfg_replay, measured_log=log)
    b = SoftEnvironment.start(cfg_replay, measured_log=long_tail)
    a.run(100)
    b.run(100)

    assert a.snapshot() == b.snapshot()
    assert len(a.snapshot()) < 64 * 1024              # 远小于日志本身的体量


def test_measured_pressure_is_exactly_the_recorded_reading():
    """`pressure.mode="measured"` 下，压力就是读数本身 —— 没有中间层。"""
    env, log = _recording_env(30)
    m = env.state.measured
    assert env.state.pressure.cpu == round(m["cpu_pct"], 4)
    assert env.state.pressure.memory == round(m["mem_used_frac"], 4)
    assert env.state.pressure.resource == round(m["disk_used_frac"], 4)
    assert env.measured is not None and env.measured.tick == 30


def test_measured_and_simulated_pressures_really_differ():
    """**teeth**：通道必须真的在起作用，否则它只是装饰。

    同一个 seed、同一份读数，simulated 与 measured 给出的压力必须不同。
    """
    env_m, log = _recording_env(60)

    cfg_sim = replace(_measured_cfg(), measured_source=MEASURED_REPLAY,
                      pressure=PressureConfig(mode=PRESS_SIMULATED))
    env_s = SoftEnvironment.start(cfg_sim, measured_log=log)
    env_s.run(60)

    assert env_s.state.pressure.to_dict() != env_m.state.pressure.to_dict()


def test_measured_cpu_reaches_the_resource_rules_through_the_existing_gate():
    """读数**确实**能驱动生成决策 —— 经由既有的 `resources.pressure_multiplier`。

    这不是新加的耦合，是**已有的**那条闸门：

    ```
    state.pressure.cpu <= warn(0.70)     → 倍率 1.0（不干预）
    state.pressure.cpu >= emergency(0.95)→ 倍率 0.0（生成归零）
    ```

    所以在 measured 模式下，真实 CPU 会直接闸住资源生成 ——
    外生输入因此不只是遥测，而是**世界规则的一个输入**（法则二 / 法则七）。
    """
    from soft_environment.resources import pressure_multiplier

    cfg = _measured_cfg()

    def with_cpu(c: float):
        env = SoftEnvironment.start(cfg)
        env._measured.sampler = _ConstantSampler(cpu=c)
        env.run(5)
        return env

    assert pressure_multiplier(with_cpu(0.10).state, cfg) == 1.0
    assert pressure_multiplier(with_cpu(0.99).state, cfg) == 0.0
    mid = pressure_multiplier(with_cpu(0.80).state, cfg)
    assert 0.0 < mid < 1.0


def test_a_saturated_cpu_log_starves_the_world_of_new_food():
    """上一条的**行为级**后果：读数打到 emergency，新食物就不再产生。"""
    cfg = _measured_cfg(max_food=128, initial_food=0)
    quiet = SoftEnvironment.start(cfg)
    quiet._measured.sampler = _ConstantSampler(cpu=0.05)
    quiet.run(400)

    busy = SoftEnvironment.start(cfg)
    busy._measured.sampler = _ConstantSampler(cpu=0.99)
    busy.run(400)

    assert quiet.state.created("food") > 0
    assert busy.state.created("food") == 0


def test_reading_enters_the_world_state_not_just_a_telemetry_side_channel():
    """读数进的是 `SoftWorldState`（进快照、进指纹），不是一份遥测。"""
    env, _ = _recording_env(10)
    assert env.state.measured is not None
    assert env.state.measured_cursor == 10

    plain = SoftEnvironment.start(SoftEnvConfig(seed=0, population=0))
    plain.run(10)
    assert env.fingerprint() != plain.fingerprint()


# ==========================================================================
# D. 失败路径必须响亮（六条）
# ==========================================================================
def test_config_rejects_measured_pressure_without_a_source():
    with pytest.raises(ValueError, match="measured"):
        SoftEnvConfig(pressure=PressureConfig(mode=PRESS_MEASURED))


def test_config_rejects_a_typo_in_measured_source():
    """拼错的 mode **不得**静默退化成 none。"""
    with pytest.raises(ValueError, match="未知 measured_source"):
        SoftEnvConfig(measured_source="reocrd")


def test_config_rejects_a_typo_in_pressure_mode():
    with pytest.raises(ValueError, match="未知 pressure.mode"):
        SoftEnvConfig(pressure=PressureConfig(mode="measurd"))


def test_replay_without_a_log_raises():
    with pytest.raises(ValueError, match="必须提供 measured_log"):
        SoftEnvironment.start(SoftEnvConfig(measured_source=MEASURED_REPLAY))


def test_replay_with_a_short_log_raises_instead_of_falling_back():
    """日志不够长 → `IndexError`，**绝不**静默退回模拟压力。"""
    log = MeasuredInputLog([FakeSampler().sample(1)])
    env = SoftEnvironment.start(
        SoftEnvConfig(measured_source=MEASURED_REPLAY), measured_log=log)
    env.run(1)
    with pytest.raises(IndexError, match="不够长"):
        env.run(1)


def test_restore_rejects_a_wrong_log():
    """拿错日志会静默跑出另一条轨迹 —— 必须靠摘要拦住。"""
    _, log = _recording_env(10)
    cfg_replay = replace(_measured_cfg(), measured_source=MEASURED_REPLAY)
    env = SoftEnvironment.start(cfg_replay, measured_log=log)
    env.run(5)
    blob = env.snapshot()

    wrong = MeasuredInputLog(
        [replace(m, cpu_pct=0.99) for m in log])
    with pytest.raises(ValueError, match="与快照不匹配"):
        SoftEnvironment.restore(blob, measured_log=wrong)
    # 正确日志必须通过（否则上面那条断言可能只是"总是抛"）
    ok = SoftEnvironment.restore(blob, measured_log=log)
    assert ok.state.measured_cursor == 5


def test_restore_without_a_log_raises_when_the_snapshot_recorded_one():
    _, log = _recording_env(10)
    cfg_replay = replace(_measured_cfg(), measured_source=MEASURED_REPLAY)
    env = SoftEnvironment.start(cfg_replay, measured_log=log)
    env.run(5)
    blob = env.snapshot()
    with pytest.raises(ValueError, match="必须传 measured_log"):
        SoftEnvironment.restore(blob)


def test_record_source_requires_sequential_append():
    """record 必须严格顺序追加，否则日志会错位。"""
    rec = MeasuredInputRecorder(sampler=FakeSampler())
    rec.next(1, 0)
    with pytest.raises(ValueError, match="顺序追加"):
        rec.next(2, 0)


def test_make_measured_source_rejects_an_unknown_mode():
    class Cfg:
        measured_source = "nonsense"

    with pytest.raises(ValueError, match="未知 measured_source"):
        make_measured_source(Cfg())


def test_make_measured_source_picks_the_right_class_per_mode():
    log = MeasuredInputLog()
    assert make_measured_source(SoftEnvConfig()) is None
    assert isinstance(make_measured_source(_measured_cfg()), MeasuredInputRecorder)
    assert isinstance(
        make_measured_source(SoftEnvConfig(measured_source=MEASURED_REPLAY), log=log),
        MeasuredInputReplay)


# ==========================================================================
# E. RNG 隔离 —— 回放逐位一致的机制来源
# ==========================================================================
def test_measured_pressure_consumes_no_rng_at_all():
    """`tick()` 里只剩压力一个 RNG 消费者时，measured 模式跑 100 tick **RNG 不动**。

    simulated 模式每 tick 多消耗 2 次 `uniform`（cpu + memory）——
    所以"模式不能中途切换"是硬约束，不是洁癖。
    """
    env = SoftEnvironment.start(_no_rng_spawn_cfg())
    env._measured.sampler = FakeSampler()
    before = env._rng.getstate()
    env.run(100)
    assert env._rng.getstate() == before
    assert env.state.measured_cursor == 100          # 读数确实消费了


def test_simulated_pressure_does_consume_rng():
    """**teeth**：上一条不是因为"什么都没跑"。"""
    env = SoftEnvironment.start(_no_rng_spawn_cfg(pressure=PressureConfig(
        mode=PRESS_SIMULATED)))
    env._measured.sampler = FakeSampler()
    before = env._rng.getstate()
    env.run(100)
    assert env._rng.getstate() != before


def test_compute_from_measured_takes_no_rng_parameter():
    """契约级锁：`compute_from_measured` 的签名里**不许**出现 rng。

    拿不到 rng 就不可能消耗它 —— 比"跑一遍看状态变没变"更难被绕过。
    """
    params = inspect.signature(pr.compute_from_measured).parameters
    assert "rng" not in params
    assert list(params) == ["measured", "cfg"]


def test_compute_from_measured_is_a_pure_function():
    m = FakeSampler().sample(5).to_state_dict()
    cfg = _measured_cfg()
    first = pr.compute_from_measured(m, cfg)
    assert all(pr.compute_from_measured(m, cfg).to_dict() == first.to_dict()
               for _ in range(20))


def test_compute_from_measured_clamps_and_uses_the_declared_levels():
    cfg = _measured_cfg()
    hot = dict(FakeSampler().sample(1).to_state_dict(), cpu_pct=5.0, mem_used_frac=-1.0)
    p = pr.compute_from_measured(hot, cfg)
    assert p.cpu == 1.0 and p.memory == 0.0
    assert p.level == "EMERGENCY"                    # cpu 打到上限
    assert p.compute_availability == 0.0


def test_compute_from_measured_does_not_silently_default_missing_keys():
    """缺键 → `KeyError`。静默补 0 会把"日志损坏"变成"世界很闲"。"""
    with pytest.raises(KeyError):
        pr.compute_from_measured({"cpu_pct": 0.1}, _measured_cfg())


# ==========================================================================
# F. 依赖铁律
# ==========================================================================
def test_measured_module_does_not_import_psutil_at_module_level():
    """导入这个模块**不该**拉起 psutil —— 采样器里惰性 import。"""
    code = (
        "import sys, soft_environment.measured as m;"
        "print('psutil' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=str(PROJECT_ROOT),
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"


def test_measured_module_imports_neither_bridge_nor_life():
    code = (
        "import sys, soft_environment.measured, soft_environment.config,"
        " soft_environment.environment;"
        "bad=[n for n in ('bridge','life','ldm','torch') if n in sys.modules];"
        "print(','.join(bad))"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=str(PROJECT_ROOT),
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == ""


def test_backward_compatible_with_snapshots_taken_before_phase_4a():
    """Phase 4-A 之前的快照没有 `measured` 键 —— 读它必须给出明确语义，不是 AttributeError。

    pickle 反序列化**不调 `__init__`**，所以 dataclass 默认值不会自动补上。
    """
    import pickle

    env = SoftEnvironment.start(SoftEnvConfig(seed=0, population=0))
    env.run(20)
    payload = pickle.loads(env.snapshot())
    state = payload["state"]
    # 伪造一份"旧快照"的状态 dict：删掉两个新键
    del state.__dict__["measured"]
    del state.__dict__["measured_cursor"]
    old_blob = pickle.dumps({**payload, "state": state},
                            protocol=pickle.HIGHEST_PROTOCOL)

    restored = SoftEnvironment.restore(old_blob)
    assert restored.state.measured is None
    assert restored.state.measured_cursor == 0
    restored.run(10)                                  # 能继续跑
    assert restored.state.tick == 30
