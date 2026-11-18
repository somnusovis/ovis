"""进程资源 → 宿主资源**投影**（Phase 2b-A）。

## 一句话

把软环境里一堆 `SandboxProcess` 的**声明成本**，投影成宿主侧还能用多少资源。

```
SandboxProcess[]  ──纯函数──▶  ProcessLoadProjection / HostResourceProjection
     （只读）                        （不可变纯数据）
```

## 方向：单向投影，不是双向绑定

```
soft_environment.SoftWorldState
        │  读（只读）
        ▼
bridge.metabolism.available_budget(...)
        │  写（只返回新对象）
        ▼
HostResourceProjection
```

**这个模块绝不反写。** 计划 §20.6 / §19.2 #5 的裁定：

| 禁止 | 原因 |
|---|---|
| 修改 `SandboxProcess` | 改了输入 = 改了世界状态，`restore` 确定性立刻失效 |
| 修改 `SoftWorldState` / `EnvironmentPressure` | 同上；压力重算属 `soft_environment` 自己的职责 |
| 修改 `life/host.py` | `life/` 是冻结的参考实现（sha256 基线 `life-baseline-phase13`） |
| 持有模块级可变状态 / 缓存 | 会让同一输入在不同时刻给出不同输出 |

`project_from_state()` 虽然接收 `SoftWorldState`，但它**只读**该对象，不写任何字段。

## 单位口径（Phase 2b-A 新定，之前没有定义）

`SandboxProcess.cpu_cost` / `memory_cost` 是**抽象成本单位 CU（cost unit）**，
**不是**真实 CPU 百分比，也**不是** MB。这是刻意的：

- Phase 2a 已裁定**不做**真实 CPU → 虚拟进程映射；
- 真实主机读数由 `soft_environment.governor` 独立采集，两者口径不同、不得混用；
- CU 只在"预算"语境里有意义：`used / budget` 才是可解释的量。

预算的口径由 `default_budgets(cfg)` 给出，定义是：

```
cpu_budget    = max_processes × 单进程 cpu_cost 均值
memory_budget = max_processes × 单进程 memory_cost 均值
```

也就是**"满池成本 = 预算"**。于是：

```
进程池满      → cpu_ratio = 1.0  → pressure = 1.0  → resource_ratio = 0.0
进程池空      → cpu_ratio = 0.0  → pressure = 0.0  → resource_ratio = 1.0
```

这个口径让数字自解释，而且**不依赖任何真机参数**，所以完全可复现。

## 与 `soft_environment.pressure` 的关系（**不要混淆**）

| | `soft_environment.pressure` | `bridge.metabolism` |
|---|---|---|
| 语义 | 给**生物看**的环境压力（含噪声、含事件） | 给**调度/预算**看的资源账 |
| 输入 | 整个 `SoftWorldState` + `SoftEnvConfig` | 只读 `SandboxProcess[]` + 预算 |
| 随机性 | 有（消耗 RNG） | **无**（纯确定性算术） |
| 阶段 | 2a 已有 | 2b-A 新增 |

2b-A **不**把本模块接进 `pressure.py`。接线是 **2b-B**（SandboxProcess ↔ 软环境资源模型）。
现在只提供投影，不改任何现有行为 —— 所以 2a 的 `restore` 逐位一致仍然成立。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable

from soft_environment.config import SoftEnvConfig
from soft_environment.state import EnvironmentPressure, SandboxProcess

# 预算为 0 时 used>0 的哨兵比例。取 1.0 而不是 inf —— 便于下游统一 clamp。
_SATURATED = 1.0


# --------------------------------------------------------------------------
# 输出类型：全部 frozen，输出即纯数据
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ProcessLoadProjection:
    """进程池的**负载侧**投影：用了多少，分布如何。

    全部是原始 CU 量，不含预算概念 —— 所以同一批进程永远得到同一个结果。
    """

    count: int                     # 计入的存活进程数
    skipped_dead: int              # 因 alive=False 被跳过的进程数
    skipped_invalid: int           # 成本字段非有限数（NaN/inf）被按 0 计的进程数
    cpu_used: float                # Σ cpu_cost（负值按 0 计）
    memory_used: float             # Σ memory_cost（负值按 0 计）
    cpu_cost_min: float
    cpu_cost_max: float
    cpu_cost_mean: float
    memory_cost_min: float
    memory_cost_max: float
    memory_cost_mean: float

    @property
    def empty(self) -> bool:
        return self.count == 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HostResourceProjection:
    """宿主侧**预算**投影：还剩多少、压力多大。

    `pressure` 与 `resource_ratio` 互补：`resource_ratio == 1 - pressure`。
    用 `max(cpu_ratio, memory_ratio)` 而不是均值 —— 资源闸门要认**最紧的那个**约束。
    """

    cpu_budget: float
    memory_budget: float
    cpu_used: float
    memory_used: float
    available_cpu: float           # max(0, budget - used)，**永不为负**
    available_memory: float
    cpu_ratio: float               # ∈ [0,1]，已 clamp
    memory_ratio: float
    resource_ratio: float          # 1 - pressure，∈ [0,1]
    pressure: float                # max(cpu_ratio, memory_ratio)，∈ [0,1]
    over_budget: bool              # 严格超出（used > budget）
    dominant: str                  # "cpu" | "memory" | "none"：哪个约束在卡
    process_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------
# 内部：把任意数值规整成可预测的有限非负数
# --------------------------------------------------------------------------
def _clean(v: Any) -> tuple[float, bool]:
    """返回 (规整后的值, 是否被规整过)。

    规则（必须"明确、可预测"）：
      - NaN / inf / 非数值      → 0.0，标记 invalid
      - 负值                    → 0.0，标记 invalid
      - 其余                    → 原值
    刻意**不抛异常**：一个坏字段不应该让整场实验挂掉，
    但必须被计数暴露出来（`skipped_invalid`），不能静默吞掉。
    """
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0, True
    if not math.isfinite(f):
        return 0.0, True
    if f < 0.0:
        return 0.0, True
    return f, False


def _ratio(used: float, budget: float) -> float:
    """used / budget，clamp 到 [0,1]。预算非正时的口径见下。

    预算 <= 0 的含义是"没有预算"：
      - used <= 0 → 0.0（什么都没用，也没得用 —— 视为未饱和）
      - used  > 0 → 1.0（有任何占用就是饱和）
    这样"cpu=0 / memory=0"这个边界有明确答案，而不是 ZeroDivisionError。
    """
    if budget <= 0.0:
        return 0.0 if used <= 0.0 else _SATURATED
    r = used / budget
    if r < 0.0:
        return 0.0
    return _SATURATED if r > _SATURATED else r


def _is_alive(p: Any) -> bool:
    """进程是否计入。

    **这是 2b-B 裁定 B 的落地点**：`SandboxProcess.expire()` 之后进程不再占资源。
    `expire()` 会把它从 dict 移除，所以正常路径下根本走不到这里；
    但本函数接受任意可迭代对象，所以必须也认 `alive=False`
    （否则"已死但仍挂在容器里"的对象会继续吃预算）。
    """
    return bool(getattr(p, "alive", True))


# --------------------------------------------------------------------------
# 对外纯函数
# --------------------------------------------------------------------------
def project_process_load(processes: Iterable[SandboxProcess]) -> ProcessLoadProjection:
    """进程池负载投影。**只读输入，不改任何对象。**

    只计 `alive=True` 的进程；已死的（`alive=False`）计入 `skipped_dead`
    且**不贡献**任何成本 —— 对应裁定 B：进程生命周期结束即释放资源。
    """
    cpu_vals: list[float] = []
    mem_vals: list[float] = []
    skipped_dead = 0
    skipped_invalid = 0

    for p in processes:
        if not _is_alive(p):
            skipped_dead += 1
            continue
        c, bad_c = _clean(getattr(p, "cpu_cost", 0.0))
        m, bad_m = _clean(getattr(p, "memory_cost", 0.0))
        if bad_c or bad_m:
            skipped_invalid += 1
        cpu_vals.append(c)
        mem_vals.append(m)

    n = len(cpu_vals)
    cpu_used = sum(cpu_vals)
    mem_used = sum(mem_vals)

    return ProcessLoadProjection(
        count=n,
        skipped_dead=skipped_dead,
        skipped_invalid=skipped_invalid,
        cpu_used=cpu_used,
        memory_used=mem_used,
        cpu_cost_min=min(cpu_vals) if n else 0.0,
        cpu_cost_max=max(cpu_vals) if n else 0.0,
        cpu_cost_mean=(cpu_used / n) if n else 0.0,
        memory_cost_min=min(mem_vals) if n else 0.0,
        memory_cost_max=max(mem_vals) if n else 0.0,
        memory_cost_mean=(mem_used / n) if n else 0.0,
    )


def available_budget(
    processes: Iterable[SandboxProcess],
    cpu_budget: float,
    memory_budget: float,
) -> HostResourceProjection:
    """核心投影：给定进程集合与预算，宿主还剩多少资源。

    ```
    available = max(0, budget - used)      ← 永不为负
    ratio     = clamp(used / budget, 0, 1)
    pressure  = max(cpu_ratio, memory_ratio)
    ```
    """
    load = project_process_load(processes)

    cpu_budget_f, _ = _clean(cpu_budget)
    mem_budget_f, _ = _clean(memory_budget)

    cpu_ratio = _ratio(load.cpu_used, cpu_budget_f)
    mem_ratio = _ratio(load.memory_used, mem_budget_f)
    pressure = max(cpu_ratio, mem_ratio)

    avail_cpu = max(0.0, cpu_budget_f - load.cpu_used)
    avail_mem = max(0.0, mem_budget_f - load.memory_used)

    over = load.cpu_used > cpu_budget_f or load.memory_used > mem_budget_f

    if load.count == 0:
        dominant = "none"
    elif cpu_ratio > mem_ratio:
        dominant = "cpu"
    elif mem_ratio > cpu_ratio:
        dominant = "memory"
    else:
        dominant = "none"          # 两侧等紧：没有单一约束

    return HostResourceProjection(
        cpu_budget=cpu_budget_f,
        memory_budget=mem_budget_f,
        cpu_used=load.cpu_used,
        memory_used=load.memory_used,
        available_cpu=avail_cpu,
        available_memory=avail_mem,
        cpu_ratio=cpu_ratio,
        memory_ratio=mem_ratio,
        resource_ratio=1.0 - pressure,
        pressure=pressure,
        over_budget=over,
        dominant=dominant,
        process_count=load.count,
    )


def default_budgets(cfg: SoftEnvConfig) -> tuple[float, float]:
    """从配置推导默认预算：**满池成本 = 预算**。

    返回 `(cpu_budget, memory_budget)`，单位是 CU。

    ⚠️ **这里不重写公式** —— 口径的唯一真相源是
    `soft_environment.config.derive_budgets()`，本函数只做委托。
    否则 bridge 和 soft_environment 会各有一份"满池成本"的定义，早晚漂掉。
    """
    from soft_environment.config import derive_budgets

    return derive_budgets(cfg.max_processes, cfg.spawn)


def resolve_budgets(cfg: SoftEnvConfig) -> tuple[float, float]:
    """配置解析后的实际预算：显式值优先，缺的走推导。

    与 `cfg.budgets()` 等价；提供本函数只是为了 bridge 侧调用点读起来更直白。
    """
    return cfg.budgets()


def project_from_state(
    state: Any,
    cfg: SoftEnvConfig | None = None,
    cpu_budget: float | None = None,
    memory_budget: float | None = None,
) -> HostResourceProjection:
    """便捷入口：从 `SoftWorldState` **只读**取进程，做投影。

    **不修改 `state` 的任何字段**（包括不重算 `state.pressure`）。
    预算优先级：显式参数 > `cfg.budgets()`（显式配置 > 满池成本推导）；两者都没有则报错。
    """
    if cpu_budget is None or memory_budget is None:
        if cfg is None:
            raise ValueError("必须给出 cfg 或显式的 cpu_budget / memory_budget")
        d_cpu, d_mem = cfg.budgets()
        cpu_budget = d_cpu if cpu_budget is None else cpu_budget
        memory_budget = d_mem if memory_budget is None else memory_budget

    procs = list(getattr(state, "sandbox_processes", {}).values())
    return available_budget(procs, cpu_budget, memory_budget)


def to_environment_pressure(proj: HostResourceProjection) -> EnvironmentPressure:
    """投影 → **新的** `EnvironmentPressure`（纯函数，不碰任何已有对象）。

    这是给 2b-B 预留的接线口：2b-B 才会决定要不要用它替代
    `pressure.compute_simulated`。**2b-A 不调用它**，只是把它摆在这里、
    并且用测试锁住语义，免得以后各写一份。

    映射口径（与 `EnvironmentPressure` 的文档一致）：

    ```
    cpu      ← cpu_ratio           算力占用
    memory   ← memory_ratio        内存占用
    resource ← pressure            稀缺度（**算力侧**）
    level    ← 按 pressure 走 warn / critical / emergency 阈值
    ```

    ⚠️ **两个必须知道的口径细节：**

    1. `resource` 这里填的是 **max(cpu_ratio, memory_ratio)**，即"最紧的那个约束"。
       于是 `resource_scarcity`（max）与 `environment_pressure`（mean）**不相等** ——
       这是有意的：均值回答"整体多忙"，max 回答"是否已经卡住"。
       但 bridge **不知道食物/能量稀缺度**，所以它给的是**算力侧**稀缺度。
       真正的资源稀缺度必须由软环境自己的资源模型填（2b-B）。
    2. `level` 的阈值 0.70/0.85/0.95 与 `PressureConfig` 的
       `warn`/`critical`/`emergency` 默认值一致。这里刻意**写死**
       而不读 config —— 本函数是纯函数，不接受 config 参数。
       若将来 config 改了阈值，2b-B 必须改成显式传参。
    """
    p = proj.pressure
    if p >= 0.95:
        level = "EMERGENCY"
    elif p >= 0.85:
        level = "CRITICAL"
    elif p >= 0.70:
        level = "WARNING"
    else:
        level = "NORMAL"
    return EnvironmentPressure(
        cpu=round(proj.cpu_ratio, 6),
        memory=round(proj.memory_ratio, 6),
        resource=round(p, 6),
        level=level,
    )


__all__ = [
    "HostResourceProjection",
    "ProcessLoadProjection",
    "available_budget",
    "default_budgets",
    "project_from_state",
    "project_process_load",
    "resolve_budgets",
    "to_environment_pressure",
]
