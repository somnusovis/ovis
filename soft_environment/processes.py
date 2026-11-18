"""受控进程池 —— 生成、到期回收、容量控制、预算闸门。

**这不是真实主机进程。** 它是软环境自建的生态对象，带声明性的资源成本。

`cpu_cost` / `memory_cost` 的单位是 **CU（cost unit）**，不是 CPU% 也不是 MB
（口径见 `bridge/metabolism.py`）。它们做三件事：

  1. 参与模拟压力模型的聚合（`pressure.py`，**人头模型**）；
  2. 作为资源投影的输入（`bridge/metabolism.py`，**预算模型**）；
  3. 在 `cfg.enforce_budget=True` 时**真正约束生成**（Phase 2b-B，默认关）。

Phase 2a **不做**真实 CPU → 虚拟进程的映射；2b-B 也没有做 ——
2b-B 做的是"声明成本 ↔ 预算"的接通，不是"真机 CPU ↔ 虚拟进程"的映射。
后者需要真机读数，会破坏可复现性，目前仍然不做。

关于 kill 的红线（计划 C4 / §19）：
本模块提供的是 **`expire()` —— 到期自然回收**，不是"按条件杀一批"。
EMERGENCY 级的清理动作属于 Governor 的策略执行，且**只能作用于这个池子**，
需要显式打开 `enforce` 才会生效（目前不做）。
"""

from __future__ import annotations

import random

from soft_environment.config import SoftEnvConfig
from soft_environment.state import SandboxProcess, SoftWorldState


def process_load(state: SoftWorldState, cfg: SoftEnvConfig) -> float:
    """进程占用率 ∈ [0,1]，用于压力模型。"""
    if cfg.max_processes <= 0:
        return 0.0
    return min(1.0, len(state.alive_processes()) / cfg.max_processes)


def spawn_count(state: SoftWorldState, rng: random.Random,
                cfg: SoftEnvConfig) -> int:
    """本 tick 应创建几个进程。同样受丰度/压力调制（进程也算资源）。"""
    lo, hi = cfg.spawn.proc_spawn_batch
    k = rng.randint(lo, hi)
    if k <= 0:
        return 0
    from soft_environment.resources import pressure_multiplier

    m = pressure_multiplier(state, cfg)
    return sum(1 for _ in range(k) if rng.random() < m)


def try_spawn(state: SoftWorldState, rng: random.Random,
              cfg: SoftEnvConfig) -> SandboxProcess | None:
    """尝试创建一个受控进程。达到上限返回 None（**reject**）。

    ## 两道闸门

    1. **人头闸门**（`max_processes`）—— Phase 2a 就有，永远生效。
    2. **预算闸门**（Phase 2b-B）—— 仅当 `cfg.enforce_budget=True` 时生效。

    预算闸门回答的是人头闸门答不了的问题：池子没满，但**贵的进程**已经
    把 CU 预算吃光了。口径是"满池成本 = 预算"（见 `config.derive_budgets`），
    所以成本高于均值的进程会让池子在**满员之前**就撞到预算。

    ## 为什么默认关闭

    `enforce_budget=False`（默认）时，本函数的行为与 Phase 2a **逐位一致** ——
    预算检查整段被跳过，**不消耗任何 RNG**，所以指纹不变。
    打开它才是真正的行为变更，必须重新记录基线指纹。

    ## 预估用区间上界

    检查用 `proc_*_cost_range` 的**上界**预估，而不是先抽 RNG 再判 ——
    这样拒绝与否在抽随机数之前就定了，不会出现"抽了才发现要拒"导致
    RNG 流被无意义地推进。
    """
    if len(state.alive_processes()) >= cfg.max_processes:
        return None

    if cfg.enforce_budget:
        cpu_budget, mem_budget = cfg.budgets()
        _clo, chi = cfg.spawn.proc_cpu_cost_range
        _mlo, mhi = cfg.spawn.proc_mem_cost_range
        if (alive_cpu_cost_total(state) + chi > cpu_budget
                or alive_memory_cost_total(state) + mhi > mem_budget):
            return None

    clo, chi = cfg.spawn.proc_cpu_cost_range
    mlo, mhi = cfg.spawn.proc_mem_cost_range
    llo, lhi = cfg.spawn.proc_lifetime_range
    proc = SandboxProcess(
        id=state.next_id("proc"),
        cpu_cost=round(rng.uniform(clo, chi), 3),
        memory_cost=round(rng.uniform(mlo, mhi), 3),
        location=cfg.location_at(rng.randrange(len(cfg.locations))),
        spawn_tick=state.tick,
        expires_at=state.tick + rng.randint(llo, lhi),
    )
    state.sandbox_processes[proc.id] = proc
    return proc


def expire(state: SoftWorldState) -> list[str]:
    """到期自然回收：**标记 + 从状态里移除**，返回被回收的 id（确定性顺序）。

    与 `resources.expire` 同理 —— 只标记不移除会让状态随 tick 线性增长。
    这是"到期回收"，**不是**"按条件杀一批"；EMERGENCY 级清理属 Governor 策略，
    Phase 2a 不启用。
    """
    expired = [pid for pid, p in state.sandbox_processes.items()
               if p.alive and state.tick >= p.expires_at]
    for pid in expired:
        state.sandbox_processes.pop(pid, None)
    state.reclaim("proc", len(expired))
    return expired


def alive_cpu_cost_total(state: SoftWorldState) -> float:
    return sum(p.cpu_cost for p in state.alive_processes().values())


def alive_memory_cost_total(state: SoftWorldState) -> float:
    return sum(p.memory_cost for p in state.alive_processes().values())


__all__ = [
    "alive_cpu_cost_total",
    "alive_memory_cost_total",
    "expire",
    "process_load",
    "spawn_count",
    "try_spawn",
]
