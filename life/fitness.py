"""适应度评估器 —— 对应架构里的 Fitness Evaluator。

**这里不是"攻击成功率"。** 是生存评分:

    fitness = 存活时间 × (基础分 + 环境适应 - 暴露风险 + 资源效率 + 行为稳定)
              + 副本奖励

之所以写成"存活时间 × 行为质量"而不是各项简单相加,是为了避免退化:
单纯"活得久但一直在高暴露下乱动"不应该和"活得久且低暴露高适应"拿同样的分;
而"行为质量"必须**在存活期间取平均**才有意义 —— 死得早就不该有质量可言。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from life.config import FitnessConfig


@dataclass
class EpisodeStats:
    """一个 episode 的原始统计量(适应度的原料)。"""

    ticks: int = 0
    alive: bool = True
    death_cause: str | None = None
    copies: int = 0

    total_resource_gain: float = 0.0
    total_energy_spent: float = 0.0
    sum_risk: float = 0.0
    sum_adaptation: float = 0.0
    sum_suspicion: float = 0.0
    posture_switches: int = 0
    action_counts: dict[str, int] = field(default_factory=dict)

    # 诊断用:个体处在各 regime 下时的时间占比(不进 fitness)
    regime_ticks: dict[str, int] = field(default_factory=dict)

    def mean_risk(self) -> float:
        return self.sum_risk / self.ticks if self.ticks else 0.0

    def mean_adaptation(self) -> float:
        return self.sum_adaptation / self.ticks if self.ticks else 0.0

    def mean_suspicion(self) -> float:
        return self.sum_suspicion / self.ticks if self.ticks else 0.0

    def efficiency(self) -> float:
        """资源效率:实际获取速率 / 理论最大获取速率(3.3/tick),截断到 [0,1]。"""
        if not self.ticks:
            return 0.0
        return min(1.0, (self.total_resource_gain / self.ticks) / 3.3)

    def stability(self) -> float:
        """行为稳定:策略切换频率越低越稳(1 = 全程没切)。"""
        if not self.ticks:
            return 0.0
        return max(0.0, 1.0 - self.posture_switches / max(1.0, self.ticks / 20.0))


def compute_fitness(stats: EpisodeStats, cfg: FitnessConfig) -> dict[str, Any]:
    """把原始统计量折算成适应度,并保留各项分量便于诊断。"""
    t = stats.ticks
    quality = (
        cfg.w_survival
        + cfg.w_adaptation * stats.mean_adaptation()
        - cfg.w_risk * stats.mean_risk()
        + cfg.w_efficiency * stats.efficiency()
        + cfg.w_stability * stats.stability()
    )
    quality = max(0.0, quality)
    fitness = t * quality + cfg.w_copies * stats.copies - cfg.death_penalty
    return {
        "fitness": round(fitness, 4),
        "ticks": t,
        "quality": round(quality, 4),
        "mean_risk": round(stats.mean_risk(), 4),
        "mean_adaptation": round(stats.mean_adaptation(), 4),
        "mean_suspicion": round(stats.mean_suspicion(), 4),
        "efficiency": round(stats.efficiency(), 4),
        "stability": round(stats.stability(), 4),
        "copies": stats.copies,
        "alive": stats.alive,
        "death_cause": stats.death_cause,
    }
