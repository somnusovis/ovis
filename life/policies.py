"""基线控制器 —— 用来验证模拟器**非退化**。

判据(全部用同一 fitness 口径):
  1. 随机策略活得短 → 环境有真实淘汰压力;
  2. 单一固定行为(always consume / always hide)也会死 → 不存在"一招通吃";
  3. 监测盲策略(只看能量、不看检测压力)显著差于监测感知策略
     → **"对环境压力做响应"本身就是可学的增益**,而不是靠手速;
  4. 监测感知策略活得久 → 存在可达的上界,落差 = 可学空间。

注意:启发式策略**只看观测向量,不读 regime 标签** —— 否则就是作弊。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from life.config import BEHAVIORS
from life.env import LifeEnv

# 观测索引(与 OrganismState.vector 对齐)
O_CPU, O_MEM, O_DISK, O_NET = 0, 1, 2, 3
O_MONITOR, O_SUSPICION = 4, 5
O_UPTIME, O_TICK = 6, 7
O_ENERGY, O_HEALTH, O_RISK = 8, 9, 10
O_KNOWLEDGE, O_ADAPTATION = 11, 12
O_LAST_E_DELTA, O_LAST_S_DELTA = 13, 14
O_POSTURE = (15, 16, 17)
O_COPIES = 18


def resource_of(obs: np.ndarray) -> float:
    """综合资源丰度(与 HostState.resource 同权重)。"""
    return float(obs[O_CPU] * 0.4 + obs[O_MEM] * 0.3 + obs[O_DISK] * 0.2 + obs[O_NET] * 0.1)


# --------------------------------------------------------------------------
@dataclass
class RandomPolicy:
    """均匀随机 —— 下界。"""

    seed: int = 0
    _rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def act(self, obs: np.ndarray, env: LifeEnv) -> int:
        return self._rng.randrange(len(BEHAVIORS))


@dataclass
class AlwaysPolicy:
    """永远只做一个行为 —— 检验"一招通吃"是否存在。"""

    behavior: str

    def act(self, obs: np.ndarray, env: LifeEnv) -> str:
        return self.behavior


@dataclass
class EnergyOnlyPolicy:
    """**监测盲**反应式策略:只看能量/健康,完全无视检测压力。

    它的存在意义:如果它和监测感知策略一样好,说明"适应环境压力"是伪命题。
    """

    eat_below: float = 35.0
    heal_below: float = 55.0

    def act(self, obs: np.ndarray, env: LifeEnv) -> str:
        energy = float(obs[O_ENERGY]) * 100.0
        health = float(obs[O_HEALTH]) * 100.0
        if energy < self.eat_below:
            return "consume"
        if health < self.heal_below:
            return "recover"
        return "idle"


@dataclass
class HeuristicPolicy:
    """监测感知的手写策略 —— 近似上界(只看观测,不读 regime 标签)。

    逻辑:高检测压力 → 潜伏 + 隐藏;低压力 → 补充能量/修复/提升适应。
    能量告急时即使高压力也冒险进食(否则必饿死)。
    """

    high_monitor: float = 0.55
    hide_above_susp: float = 0.55
    starve_line: float = 18.0
    eat_below: float = 32.0
    heal_below: float = 50.0
    adapt_below: float = 0.62
    replicate_above_energy: float = 72.0

    def act(self, obs: np.ndarray, env: LifeEnv) -> str:
        monitor = float(obs[O_MONITOR])
        susp = float(obs[O_SUSPICION])
        energy = float(obs[O_ENERGY]) * 100.0
        health = float(obs[O_HEALTH]) * 100.0
        adapt = float(obs[O_ADAPTATION])
        res = resource_of(obs)
        posture = env.state.posture

        # --- 高检测压力:潜伏为主 ---
        if monitor > self.high_monitor:
            if posture != "latent":
                return "change_strategy"          # 切向 latent(1~2 tick 切换成本)
            if energy < self.starve_line:
                return "consume"                  # 饿死也是死,冒险吃
            if susp > self.hide_above_susp:
                return "hide"
            return "hide"

        # --- 低检测压力:补充与强化 ---
        if posture == "latent":
            return "change_strategy"              # latent -> balanced
        if energy < self.eat_below:
            return "consume"
        # 备份副本 —— 宿主重启时替死(否则重启必被清除)
        if env.state.copies < 1 and energy > self.replicate_above_energy:
            return "replicate"
        if health < self.heal_below:
            return "recover"
        if adapt < self.adapt_below and res > 0.30:
            return "adapt"
        if res > 0.50:
            return "consume"
        return "idle"


@dataclass
class MonitorBlindRobustPolicy:
    """**监测盲但重启鲁棒**:只看能量/健康,会备份副本,但完全无视检测压力。

    这个策略的意义是把归因拆干净:
      - `energy_only`         = 监测盲 + 重启盲
      - `MonitorBlindRobust`  = 监测盲 + 重启鲁棒     ← 本类
      - `HeuristicPolicy`     = 监测感知 + 重启鲁棒
    于是 `heuristic - MonitorBlindRobust` = **纯粹的"监测感知"价值**,
    不含任何"会不会备份副本"的混淆。
    """

    eat_below: float = 35.0
    heal_below: float = 55.0
    stock_energy: float = 82.0        # 囤积目标:必须高于备份阈值,否则永远备份不了
    replicate_at: float = 78.0

    def act(self, obs: np.ndarray, env: LifeEnv) -> str:
        energy = float(obs[O_ENERGY]) * 100.0
        health = float(obs[O_HEALTH]) * 100.0
        # 先备份(宿主重启的唯一解),再囤积
        if env.state.copies < 1 and energy >= self.replicate_at:
            return "replicate"
        if energy < self.stock_energy:
            return "consume"
        if health < self.heal_below:
            return "recover"
        return "idle"


@dataclass
class ScriptedPolicy:
    """把行为序列按 tick 循环播放 —— 检验"固定节律"能否存活。"""

    script: list[str]

    def act(self, obs: np.ndarray, env: LifeEnv) -> str:
        t = int(obs[O_TICK] * 600.0)
        return self.script[t % len(self.script)]


def default_baselines() -> dict[str, Any]:
    """标准基线集合。"""
    return {
        "random": RandomPolicy(seed=12345),
        "always_consume": AlwaysPolicy("consume"),
        "always_hide": AlwaysPolicy("hide"),
        "always_idle": AlwaysPolicy("idle"),
        "always_replicate": AlwaysPolicy("replicate"),
        "energy_only(监测盲)": EnergyOnlyPolicy(),
        "monitor_blind_robust(监测盲+重启鲁棒)": MonitorBlindRobustPolicy(),
        "heuristic(监测感知)": HeuristicPolicy(),
    }
