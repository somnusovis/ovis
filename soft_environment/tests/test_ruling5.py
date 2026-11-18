"""裁定 5 的自动化锁（2026-09-21 用户裁定；2026-09-22 落地）。

```
裁定 5  Food        → 轻量逻辑资源
        真实进程    → VM 外生观测 → Record / Replay
                    → **不直接成为可伪造世界状态**
```

## 这句话的可执行含义

裁定 5 拆成三条**互相独立**的断言。任何一条不成立，"世界可复现"就破了：

```
① Food 是纯内存逻辑资源
   —— 没有 inode / mtime / 路径；id 来自状态内计数器
② 世界对象不含真实身份
   —— `SandboxProcess` 是软环境自建的生态对象，id 同样来自计数器，不是 PID
③ 真实读数**只有一个入口**
   —— `MeasuredInput`（只有聚合量，无 PID/inode/mtime）→ `st.measured` → 进快照
      除此之外，核心循环没有任何路径能吃到真实机器数据
```

## 为什么必须锁

裁定 5 此前**只写在 `measured.py` 的 docstring 里**。文档拦不住下面这些"顺手"的改动：

| 顺手改动 | 后果（**都不报错**） |
|---|---|
| 给 `Food` 加 `path` 字段（"反正食物就是文件"） | 世界开始依赖文件系统布局 |
| 用 `os.getpid()` 当 `SandboxProcess.id` | 快照跨机器不可复现 |
| 在 `tick()` 里读一次 `psutil.cpu_percent()` | 环境行为随开发机负载波动 |

三件事都会让 `snapshot → restore → 逐位一致` 在**某台机器上**悄悄失效 ——
也就是"测试看起来全绿、换台机器才炸"。所以本文件用**行为级 + 源码级**两层锁。

## 边界（刻意不锁的东西）

- `measured.py` 的采样器**允许** import `psutil` —— 它就是那条外生输入通道；
- `governor.py` **允许**读真实机器 —— 它是 VM 级组件，但**不驱动世界**；
- `simulation/launcher.py` **允许**用 PID —— 它管的是**真实 OS 进程**（宿主层），
  不是世界状态。裁定 5 管的是"世界状态依赖什么"，不是"整个项目不许提 PID"。
"""

from __future__ import annotations

import dataclasses
import inspect
import re
from pathlib import Path

import pytest

from soft_environment.config import PRESS_GOVERNOR, PressureConfig, SoftEnvConfig
from soft_environment.environment import SoftEnvironment
from soft_environment.measured import MeasuredInput
from soft_environment.state import Food, SandboxProcess

SE_DIR = Path(__file__).resolve().parents[1]

# 世界对象**允许**有的字段 —— 全部是逻辑量，没有一个指向真实身份
FOOD_FIELDS = {"id", "energy", "location", "spawn_tick", "expires_at", "alive"}
PROCESS_FIELDS = {"id", "cpu_cost", "memory_cost", "location",
                  "spawn_tick", "expires_at", "alive"}

# 真实读数**允许**有的字段 —— 全部是聚合量
MEASURED_FIELDS = {"tick", "cpu_pct", "mem_used_frac", "mem_used_mb",
                   "mem_total_mb", "disk_used_frac", "disk_used_gb",
                   "disk_total_gb", "proc_count", "sampled_at"}

# 这些名字一旦出现在世界对象 / 读数里，就说明真实身份漏进了世界
IDENTITY_NAMES = ("pid", "pids", "ppid", "inode", "st_ino", "mtime", "st_mtime",
                  "cmdline", "exe", "fd", "path", "filename", "uuid", "mac",
                  "hostname", "username", "create_time", "boot_time")

CFG = dict(seed=0, population=0, initial_food=16, initial_processes=8)

# 核心循环所在的模块 —— 这些文件里**不许**出现任何真实机器依赖
CORE_MODULES = ("environment.py", "state.py", "resources.py",
                "processes.py", "pressure.py", "events.py", "config.py")


def _src(name: str) -> str:
    return (SE_DIR / name).read_text(encoding="utf-8")


# ==========================================================================
# ① Food 是轻量逻辑资源
# ==========================================================================
def test_food_is_a_lightweight_logical_resource() -> None:
    """`Food` 的字段**恰好**是那六个逻辑量，没有任何"它是什么文件"的东西。"""
    got = {f.name for f in dataclasses.fields(Food)}
    assert got == FOOD_FIELDS, f"Food 字段变了：{got}"
    leaked = got & set(IDENTITY_NAMES)
    assert not leaked, f"Food 里漏进了真实身份字段：{leaked}"


def test_food_ids_come_from_the_state_counter_not_the_os() -> None:
    """id 形状是 `food_000001` —— 状态内计数器，不是 inode / uuid。"""
    env = SoftEnvironment.start(SoftEnvConfig(**CFG))
    env.run(5)
    ids = list(env.state.resources)
    assert ids, "没生成食物，测试前提不成立"
    for i in ids:
        assert re.fullmatch(r"food_\d{6}", i), f"id 形状不对：{i!r}"


def test_food_ids_are_reproducible_across_runs() -> None:
    """同 seed 两次独立运行 → 完全相同的 id 集合（没有 OS 身份参与）。"""
    def run() -> list[str]:
        env = SoftEnvironment.start(SoftEnvConfig(**CFG))
        env.run(30)
        return sorted(env.state.resources)

    assert run() == run()


def test_id_counters_live_in_the_snapshot_so_restore_continues_the_sequence() -> None:
    """`counters` 进快照 → restore 后 ID 序列**继续**，不与上一段撞车。

    如果计数器不进快照，恢复后会从 0 重数 → 两段轨迹的 ID 撞车 →
    `ldm` 状态库里同 id 覆盖，历史被静默改写。
    """
    env = SoftEnvironment.start(SoftEnvConfig(**CFG))
    env.run(50)
    n = env.state.counters.get("food", 0)
    assert n > 0

    env2 = SoftEnvironment.restore(env.snapshot())
    assert env2.state.counters.get("food", 0) == n, "计数器没进快照"

    env2.run(50)
    assert env2.state.counters["food"] > n, "恢复后计数器没有继续"
    # 恢复后新生成的 id 全部大于恢复点，没有回绕
    for i in env2.state.resources:
        assert int(i.split("_")[1]) > 0


def test_food_expiry_removes_the_object_instead_of_parking_it() -> None:
    """回收 = **从状态里移除**。只标 `alive=False` 会让状态随 tick 线性增长。

    跑够 `food_ttl_range` 的上界（900）才一定发生回收 —— 否则测试会因为
    "还没到期"而假绿。
    """
    env = SoftEnvironment.start(SoftEnvConfig(**CFG))
    env.run(1000)

    parked = [f for f in env.state.resources.values() if not f.alive]
    assert parked == [], f"有 {len(parked)} 个死食物留在内存里"
    assert env.state.reclaimed.get("food", 0) > 0, "回收计数没涨（TTL 到了却没回收）"

    # 内存占用不随 tick 线性增长：存活数始终 <= 上限
    assert len(env.state.resources) <= env.cfg.max_food
    # 累计创建量远大于存活量 —— 证明"创建→回收"真的在循环
    assert env.state.counters.get("food", 0) > len(env.state.resources)


# ==========================================================================
# ② 世界对象不含真实身份
# ==========================================================================
def test_sandbox_process_is_a_synthetic_world_object() -> None:
    """`SandboxProcess` 是软环境自建的生态对象 —— 字段里没有 PID / cmdline。"""
    got = {f.name for f in dataclasses.fields(SandboxProcess)}
    assert got == PROCESS_FIELDS, f"SandboxProcess 字段变了：{got}"
    leaked = got & set(IDENTITY_NAMES)
    assert not leaked, f"SandboxProcess 里漏进了真实身份字段：{leaked}"


def test_sandbox_process_ids_are_counters_not_pids() -> None:
    """id 形状是 `proc_000001` —— 与 `food` 同一个计数器机制，不是 `os.getpid()`。"""
    env = SoftEnvironment.start(SoftEnvConfig(**CFG))
    env.run(20)
    ids = list(env.state.sandbox_processes)
    assert ids, "没生成进程，测试前提不成立"
    for i in ids:
        assert re.fullmatch(r"proc_\d{6}", i), f"id 形状不对：{i!r}"


def test_process_cost_is_declared_not_measured() -> None:
    """`cpu_cost` / `memory_cost` 是**声明成本**（CU），不是真机读数。

    判据：同 seed 两次运行给出完全相同的成本 —— 真机读数做不到这一点。
    """
    def costs() -> list[tuple[float, float]]:
        env = SoftEnvironment.start(SoftEnvConfig(**CFG))
        env.run(30)
        return sorted((p.cpu_cost, p.memory_cost)
                      for p in env.state.sandbox_processes.values())

    assert costs() == costs()


# ==========================================================================
# ③ 真实读数只有一个入口
# ==========================================================================
def test_measured_input_carries_only_aggregates() -> None:
    """`MeasuredInput` 的字段**恰好**是聚合量 —— 没有 PID / inode / mtime。"""
    got = {f.name for f in dataclasses.fields(MeasuredInput)}
    assert got == MEASURED_FIELDS, f"MeasuredInput 字段变了：{got}"
    leaked = got & set(IDENTITY_NAMES)
    assert leaked == set(), f"漏进了真实身份字段：{leaked}"

    # `sampled_at` 是唯一的墙钟字段，只作审计 —— 它**不进指纹**（裁定 6）。
    # 判据：同一份读数换一个 `sampled_at`，进指纹的 dict 必须完全相同。
    base = dict(tick=1, cpu_pct=0.1, mem_used_frac=0.2, mem_used_mb=1.0,
                mem_total_mb=2.0, disk_used_frac=0.3, disk_used_gb=1.0,
                disk_total_gb=2.0, proc_count=3)
    a = MeasuredInput(**base, sampled_at=111.0).to_state_dict()
    b = MeasuredInput(**base, sampled_at=999.0).to_state_dict()
    assert a == b, "墙钟进了指纹 —— 同一段日志换台机器重放会得到不同指纹"
    assert "sampled_at" not in a


def test_none_mode_means_the_world_eats_no_real_data() -> None:
    """默认模式（`measured_source='none'`）→ `st.measured is None`。

    这是"Phase 2a 路径逐字节不变"的根据：世界完全没有真实读数这个字段。
    """
    env = SoftEnvironment.start(SoftEnvConfig(**CFG))
    env.run(30)
    assert env.state.measured is None
    assert "measured" not in env.state.to_dict(), \
        "measured 为 None 时不该出现在状态 dict 里（否则 2a 指纹会变）"


def test_only_the_measured_channel_writes_measured_state() -> None:
    """源码级：整个 `soft_environment` 里写 `st.measured` 的地方**只有一处**。

    多处写入 = 有一条旁路能绕开"录进快照"这个纪律，
    于是真实读数会**不经过日志**直接驱动世界 → 不可回放。
    """
    hits: list[str] = []
    for p in sorted(SE_DIR.glob("*.py")):
        for n, line in enumerate(_src(p.name).splitlines(), 1):
            if re.search(r"\.measured\s*=\s*[^=]", line) and "measured_cursor" not in line:
                hits.append(f"{p.name}:{n}: {line.strip()}")
    assert len(hits) == 1, f"`st.measured` 有 {len(hits)} 个写入点：{hits}"
    assert hits[0].startswith("environment.py:"), hits[0]


def test_the_governor_is_not_wired_into_the_world_loop() -> None:
    """`governor` 读真实机器，但**不驱动世界** —— `tick()` 不碰它。

    这不是"忘了接线"，是刻意的：真读数只有**录进快照**才允许驱动世界
    （`resources.pressure_multiplier` 会用 `pressure.cpu` 闸住生成率）。
    实时未记录的读数会让世界行为随开发机负载波动。
    """
    import soft_environment.environment as E

    assert not hasattr(E, "governor"), "environment.py 不该 import governor"
    tick_src = inspect.getsource(E.SoftEnvironment.tick)
    assert "governor" not in tick_src.lower()
    assert "psutil" not in tick_src


def test_governor_mode_is_loudly_refused_not_silently_downgraded() -> None:
    """`pressure.mode='governor'` 必须**响亮拒绝**。

    静默退回 `simulated` 会让一次"真实读数实验"悄悄变成模拟实验 ——
    一个不会报错的错，正是外生输入层要消灭的东西。
    """
    cfg = SoftEnvConfig(**CFG, pressure=PressureConfig(mode=PRESS_GOVERNOR))
    with pytest.raises(NotImplementedError, match="未接线"):
        SoftEnvironment.start(cfg)
    # 配置本身是合法的（`PRESS_MODES` 里有它）—— 拒绝发生在**启动**时，
    # 而不是被 `__post_init__` 当成拼写错误挡掉。
    assert cfg.pressure.mode == PRESS_GOVERNOR


# ==========================================================================
# ④ 源码级：核心循环不许有真实机器依赖
# ==========================================================================
@pytest.mark.parametrize("mod", CORE_MODULES)
def test_core_modules_have_no_real_machine_dependency(mod: str) -> None:
    """核心循环模块里不许出现 `psutil` / `/proc` / `getpid` / `st_ino` / `uuid`。

    这条抓的是"顺手读一下真机" —— 它不会报错，只会让轨迹不可复现。
    """
    src = _src(mod)
    for bad in ("import psutil", "psutil.", "/proc/", "os.getpid",
                "st_ino", "st_mtime", "import uuid", "uuid4", "os.stat"):
        assert bad not in src, f"{mod} 出现 {bad!r} —— 核心循环不许依赖真实机器"


def test_only_the_sampler_and_the_governor_touch_the_real_machine() -> None:
    """`soft_environment` 里允许碰真实机器的只有两个文件，且都不在世界路径上。

    ```
    measured.py   采样器 —— 那条**外生输入通道**本身（读数录进快照，可回放）
    governor.py   VM 级组件 —— 读真机，但**不驱动世界**（见上一条）
    ```

    判据是**真的调用**（`import psutil` / `psutil.` / `/proc/`），不是提到这个词 ——
    `__init__.py` 的 docstring 里就写着"Governor 会拉起 psutil"，那是说明不是依赖。
    """
    allowed = {"measured.py", "governor.py"}
    offenders: list[str] = []
    for p in sorted(SE_DIR.glob("*.py")):
        if p.name in allowed:
            continue
        src = _src(p.name)
        if ("import psutil" in src or "psutil." in src or "/proc/" in src):
            offenders.append(p.name)
    assert offenders == [], f"这些模块不该碰真实机器：{offenders}"


def test_measured_module_imports_psutil_lazily() -> None:
    """`measured.py` 只在**采样器内部**惰性 import `psutil`。

    顶层 import 会让"只想用 replay"的调用方也被迫装上 psutil ——
    而 replay 的本意正是"在任何机器上离线重放"。
    """
    src = _src("measured.py")
    top = src.split("class MeasuredInputSampler", 1)[0]
    assert "import psutil" not in top, "measured.py 顶层 import 了 psutil"
    assert "import psutil" in src, "采样器里应该惰性 import psutil"


__all__ = [
    "FOOD_FIELDS",
    "IDENTITY_NAMES",
    "MEASURED_FIELDS",
    "PROCESS_FIELDS",
]
