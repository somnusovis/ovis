"""压力模型。

三种来源，**默认模拟**：

```
simulated  —— 由世界状态（进程数 / 食物数）确定性算出，带 RNG 噪声。
              默认模式。可复现，进确定性测试。
measured   —— 由**外生输入读数**算出（Phase 4-A）。纯函数、不碰 RNG，
              所以同样逐位可复现。对应法则二"资源是真的"。
governor   —— 读真实机器读数（`GovernorPressureSource`）。
              **从未接线，且不该接线** —— 见该类的说明。Phase 4-A 起会被响亮拒绝。
```

## 压力确实会驱动生成（这点必须记住）

`resources.pressure_multiplier` 用 `state.pressure.cpu` **闸住生成率**：

```
cpu <= warn(0.70)       → 倍率 1.0（不干预）
cpu >= emergency(0.95)  → 倍率 0.0（生成归零）
```

所以压力**不是**纯遥测 —— 它是世界规则的一个输入。推论有两条：

1. `governor`（实时未记录）会让生成随开发机负载波动 → 不能接；
2. `measured`（读数录进快照）驱动生成是**安全的**，因为整段可回放。

Phase 2a 刻意**不做**真实 CPU → 虚拟进程的映射（Phase 2b）。
"""

from __future__ import annotations

import random
from typing import Any

from soft_environment.config import PressureConfig, SoftEnvConfig
from soft_environment.resources import food_abundance
from soft_environment.state import EnvironmentPressure, SoftWorldState


def level_for(value: float, pc: PressureConfig) -> str:
    """把单个压力分量映射到等级名（与 Governor 的等级口径一致）。"""
    if value >= pc.emergency:
        return "EMERGENCY"
    if value >= pc.critical:
        return "CRITICAL"
    if value >= pc.warn:
        return "WARNING"
    return "NORMAL"


_LEVEL_ORDER = {"NORMAL": 0, "WARNING": 1, "CRITICAL": 2, "EMERGENCY": 3, "HARD_LIMIT": 4}


def compute_simulated(state: SoftWorldState, rng: random.Random,
                      cfg: SoftEnvConfig) -> EnvironmentPressure:
    """确定性压力。**唯一随机来源是传入的 rng**，因此快照恢复后完全可复现。"""
    pc = cfg.pressure
    n_proc = len(state.alive_processes())
    n_food = len(state.alive_food())

    cpu = (pc.base_cpu
           + pc.cpu_per_process * n_proc
           + rng.uniform(-pc.noise, pc.noise))
    memory = (pc.base_memory
              + pc.mem_per_process * n_proc
              + pc.mem_per_food * n_food
              + rng.uniform(-pc.noise, pc.noise))
    cpu = min(1.0, max(0.0, cpu))
    memory = min(1.0, max(0.0, memory))

    # resource 的语义是**稀缺度**：食物越少越稀缺
    scarcity = 1.0 - food_abundance(state, cfg)

    levels = [level_for(cpu, pc), level_for(memory, pc), level_for(scarcity, pc)]
    level = max(levels, key=lambda n: _LEVEL_ORDER[n])

    return EnvironmentPressure(
        cpu=round(cpu, 4),
        memory=round(memory, 4),
        resource=round(scarcity, 4),
        level=level,
    )


class GovernorPressureSource:
    """读真实机器读数（**历史遗留，未接线**）。

    ⚠️ 这个类**从未被 `SoftEnvironment.tick()` 调用过** —— 它是一段死代码。
    历史上 `--pressure governor` 声称"读真机读数"，实际掉进 `compute_simulated`，
    等于**静默说谎**。Phase 4-A 起 `SoftEnvironment.start()` 会响亮地拒绝这个 mode。

    ## 为什么不该把它接上去

    `resources.pressure_multiplier` 会用 `state.pressure.cpu` **闸住生成率**
    （`cpu <= warn` 不干预，`>= emergency` 归零）。所以一旦压力来自"实时、未记录"
    的读数，**世界的资源生成就会随开发机负载波动**，实验无法复现 ——
    这正是本模块 docstring 开头那句纪律要禁止的事。

    ## 它的可复现版本叫 `measured`

    `measured_source="record"` + `pressure.mode="measured"` 读的是同一台机器，
    但读数**录进快照**、restore 时重放 —— 于是"真实"与"可复现"同时成立。
    见 `soft_environment/measured.py`。

    保留这个类是为了留下口径参考（`compute_from_measured` 的分量映射沿用它），
    不是因为它还能用。
    """

    def __init__(self, ecosystem_budget_mb: int = 2048) -> None:
        from soft_environment.governor import Governor, GovernorConfig

        self._gov = Governor(GovernorConfig(
            ecosystem_budget_mb=ecosystem_budget_mb,
            log_path="",              # 观察模式由 CLI 负责落盘，这里不写
        ))

    def read(self) -> EnvironmentPressure:
        """把"这台机器现在多挤"翻译成软环境的压力口径。**只读，不落任何状态。**"""
        s = self._gov.sample()
        level, _reasons = self._gov.classify(s)
        cpu = min(1.0, max(0.0, s.cpu_pct))
        # 用"生态预算占用"作为 memory 压力：整机还剩多少对生态没意义，
        # 生态自己吃了多少才是有意义的约束（计划 §10.1）
        memory = min(1.0, max(0.0, s.eco_budget_used_frac))
        # 磁盘占用作为 resource 稀缺度的代理
        resource = min(1.0, max(0.0, s.disk_used_frac))
        return EnvironmentPressure(cpu=round(cpu, 4), memory=round(memory, 4),
                                   resource=round(resource, 4), level=level.label)


# --------------------------------------------------------------------------
# 由外生输入读数算压力（Phase 4-A）
# --------------------------------------------------------------------------
def compute_from_measured(measured: dict[str, Any],
                          cfg: SoftEnvConfig) -> EnvironmentPressure:
    """**真实读数 → 压力**。纯函数：不碰 RNG，不看世界状态。

    ## 为什么是纯函数

    法则二要"资源是真的"，而 Phase 2a 的硬不变量是"快照恢复逐位一致"。
    两者能同时成立，靠的就是这个函数**只依赖读数**：

    ```
    读数已经录进快照  →  压力 = f(读数) 是确定性推导
                     →  restore 重放读数 → 压力自动复原
                     →  逐位一致，且 RNG 一次都没被动过
    ```

    对照 `compute_simulated()`：它消耗 RNG，所以它的确定性来自"RNG 状态进了快照"。
    两条路都能复现，但**消耗 RNG 的方式不同** —— 这也是 mode 不能中途切换的原因
    （见 `PressureConfig` 的说明）。

    ## 分量映射（沿用 `GovernorPressureSource` 的口径）

    ```
    cpu      ← measured["cpu_pct"]          整机 CPU 使用率
    memory   ← measured["mem_used_frac"]    整机内存占用比（法则三：8 GB 是物理常数）
    resource ← measured["disk_used_frac"]   磁盘占用比（法则四：resource ≠ pressure，
                                            这里量的是**真实磁盘**这个物理资源）
    ```

    刻意**不做平滑**（EMA / 滑窗）：真实 CPU 读数很尖，平滑会改变"世界有多挤"的
    时间尺度，而那是实验变量。与 `abundance_multiplier` 同口径 ——
    留作独立实验变量，不进默认路径（用户裁定 4）。

    缺失的键按 0.0 处理：读数格式由 `MeasuredInput.to_state_dict()` 定死，
    缺键意味着日志格式不对，而在这里静默补 0 只会让"日志损坏"变成"世界很闲"。
    → 所以缺键**抛 KeyError**，不兜底。
    """
    pc = cfg.pressure
    cpu = min(1.0, max(0.0, float(measured["cpu_pct"])))
    memory = min(1.0, max(0.0, float(measured["mem_used_frac"])))
    resource = min(1.0, max(0.0, float(measured["disk_used_frac"])))

    levels = [level_for(cpu, pc), level_for(memory, pc), level_for(resource, pc)]
    level = max(levels, key=lambda n: _LEVEL_ORDER[n])

    return EnvironmentPressure(
        cpu=round(cpu, 4),
        memory=round(memory, 4),
        resource=round(resource, 4),
        level=level,
    )


__all__ = [
    "GovernorPressureSource",
    "compute_from_measured",
    "compute_simulated",
    "level_for",
]
