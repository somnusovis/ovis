"""食物池 —— 生成、回收、容量控制。

全部是**作用在 `SoftWorldState` 上的纯函数**（除了会改写传入的 state）。
不持有自己的状态 —— 真相源只有 `SoftWorldState` 一个，快照才能干净。

生成规则（计划 §9.2 的朴素版）：

```
资源过剩（丰度高） → 生成率下降
资源过低（丰度低） → 生成率提高
CPU 压力高        → 生成率下降
达到 max_food     → spawn 被 reject（不是继续生成）
```
"""

from __future__ import annotations

import random

from soft_environment.config import SoftEnvConfig, SpawnConfig
from soft_environment.state import Food, SoftWorldState


def food_abundance(state: SoftWorldState, cfg: SoftEnvConfig) -> float:
    """食物丰度 ∈ [0,1]。"""
    if cfg.max_food <= 0:
        return 1.0
    return min(1.0, len(state.alive_food()) / cfg.max_food)


def abundance_multiplier(abundance: float, sc: SpawnConfig) -> float:
    """丰度 → 生成率倍率。丰度低时 1.0，丰度高时 0.0，中间线性。"""
    if abundance <= sc.abundance_low:
        return 1.0
    if abundance >= sc.abundance_high:
        return 0.0
    return 1.0 - (abundance - sc.abundance_low) / (sc.abundance_high - sc.abundance_low)


def pressure_multiplier(state: SoftWorldState, cfg: SoftEnvConfig) -> float:
    """CPU 压力 → 生成率倍率。低于 warn 不干预，高于 emergency 归零。"""
    pc = cfg.pressure
    cpu = state.pressure.cpu
    if cpu <= pc.warn:
        return 1.0
    if cpu >= pc.emergency:
        return 0.0
    return 1.0 - (cpu - pc.warn) / (pc.emergency - pc.warn)


def spawn_multiplier(state: SoftWorldState, cfg: SoftEnvConfig) -> float:
    """本 tick 的生成率倍率。两项：

    ```
    pressure   始终生效          CPU 压力闸生成率 —— 资源保护的硬边界
    abundance  只在 feedback=True 生效（**默认 OFF**）
                                生态负反馈：资源少 → 生成多
    ```

    ⚠️ `abundance_feedback` 默认 OFF（用户 2026-09-22 裁定 4）。
    世界规则是 **资源减少 → 稀缺 → 竞争加剧**，
    **不是** 资源减少 → 环境自动补充。后者会把"竞争"这个实验变量悄悄抹掉。

    关掉它只影响生态反馈；`pressure_multiplier` 不受影响。
    """
    m = pressure_multiplier(state, cfg)
    if cfg.spawn.abundance_feedback:
        m *= abundance_multiplier(food_abundance(state, cfg), cfg.spawn)
    return m


def spawn_count(state: SoftWorldState, rng: random.Random,
                cfg: SoftEnvConfig) -> int:
    """本 tick 应生成几个。先抽批大小，再按倍率逐个判定 —— 全程只用传入的 rng。"""
    lo, hi = cfg.spawn.food_spawn_batch
    k = rng.randint(lo, hi)
    if k <= 0:
        return 0
    m = spawn_multiplier(state, cfg)
    return sum(1 for _ in range(k) if rng.random() < m)


def try_spawn(state: SoftWorldState, rng: random.Random,
              cfg: SoftEnvConfig) -> Food | None:
    """尝试生成一个食物。达到上限返回 None（**reject**，不排队不重试）。"""
    if len(state.alive_food()) >= cfg.max_food:
        return None
    lo, hi = cfg.spawn.food_energy_range
    tlo, thi = cfg.spawn.food_ttl_range
    food = Food(
        id=state.next_id("food"),
        energy=round(rng.uniform(lo, hi), 3),
        location=cfg.location_at(rng.randrange(len(cfg.locations))),
        spawn_tick=state.tick,
        expires_at=state.tick + rng.randint(tlo, thi),
    )
    state.resources[food.id] = food
    return food


def expire(state: SoftWorldState) -> list[str]:
    """回收过期食物：**标记 + 从状态里移除**，返回被回收的 id（确定性顺序）。

    为什么必须移除而不是只标 `alive=False`：
    Phase 2a 实测发现，只标记的话 `state.resources` 会随 tick **线性增长** ——
    12000 tick 时 1374 个对象里只有 66 个存活，快照从 39.9 KB 涨到 377 KB。
    长跑（百万 tick 级）会直接击穿 8 GB 内存预算与 80–100 GB 磁盘配额。

    历史追溯由 `ldm` 状态库（`entity_adapter.sync` 已 upsert）承担，
    不在内存里堆死对象。累计创建/回收量由 `state.counters` / `state.reclaimed` 保留。
    """
    expired = [fid for fid, f in state.resources.items()
               if f.alive and state.tick >= f.expires_at]
    for fid in expired:
        state.resources.pop(fid, None)
    state.reclaim("food", len(expired))
    return expired


def alive_energy_total(state: SoftWorldState) -> float:
    return sum(f.energy for f in state.alive_food().values())


__all__ = [
    "abundance_multiplier",
    "alive_energy_total",
    "expire",
    "food_abundance",
    "pressure_multiplier",
    "spawn_count",
    "spawn_multiplier",
    "try_spawn",
]
