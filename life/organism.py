"""个体(organism)状态与动力学 —— 对应架构里的 Internal State。

状态量刻意做成"生物式"而非"任务式":
  energy / health / risk / knowledge / adaptation / age / copies / posture

与 LDM 的 Decision 无关:这里没有 target_id、没有 tool_id,只有"我现在是什么状态"。
行为的作用是**改变这些量**,而这些量反过来决定能不能活到下一 tick。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from life.config import (
    BEHAVIORS,
    BEHAVIOR_SPECS,
    N_POSTURES,
    POSTURES,
    POSTURE_INDEX,
    POSTURE_MOD,
    BehaviorSpec,
    OrganismConfig,
)
from life.host import HostState, clamp

# 观测维度:4 资源 + 2 宿主信号 + 2 时间 + 5 自身 + 2 上步反馈 + 3 姿态 + 1 副本 = 19
OBS_DIM = 19


@dataclass
class OrganismState:
    """个体自身状态。"""

    energy: float = 62.0
    health: float = 100.0
    risk: float = 0.35            # 暴露度 ∈ [0,1]
    knowledge: float = 0.0        # 对宿主的认知 ∈ [0,1]
    adaptation: float = 0.0       # 对压力变化的适应 ∈ [0,1]
    age: int = 0                  # 存活 tick
    copies: int = 0               # 存活副本数
    posture: str = "balanced"
    alive: bool = True
    death_cause: str | None = None
    # 上一步反馈(给控制器的短期记忆)
    last_energy_delta: float = 0.0
    last_suspicion_delta: float = 0.0

    def vector(self, host: HostState, cfg: OrganismConfig) -> np.ndarray:
        """归一化观测向量 —— 控制器的输入(不含 regime 标签)。"""
        return np.array([
            host.cpu_free, host.mem_free, host.disk_free, host.net_free,
            host.monitor, host.suspicion,
            min(1.0, host.uptime / 250.0), min(1.0, host.tick / 600.0),
            self.energy / cfg.energy_max,
            self.health / cfg.health_max,
            self.risk,
            self.knowledge,
            self.adaptation,
            float(np.tanh(self.last_energy_delta / 3.0)),
            float(np.tanh(self.last_suspicion_delta / 0.05)),
            *[1.0 if self.posture == p else 0.0 for p in POSTURES],
            min(1.0, self.copies / 5.0),
        ], dtype=np.float32)

    def evasion(self, cfg: OrganismConfig) -> float:
        """适应度 → 规避能力:更适应环境 = 更懂得不被发现。"""
        return float(self.adaptation * cfg.adaptation_evasion)

    def to_dict(self) -> dict[str, Any]:
        return {
            "energy": round(self.energy, 3), "health": round(self.health, 3),
            "risk": round(self.risk, 4), "knowledge": round(self.knowledge, 4),
            "adaptation": round(self.adaptation, 4), "age": self.age,
            "copies": self.copies, "posture": self.posture,
            "alive": self.alive, "death_cause": self.death_cause,
        }


@dataclass
class Organism:
    """把行为作用到自身状态上。纯函数式推进,不碰宿主。"""

    cfg: OrganismConfig = field(default_factory=OrganismConfig)

    def reset(self) -> OrganismState:
        return OrganismState(
            energy=self.cfg.energy_start,
            health=self.cfg.health_start,
            risk=self.cfg.risk_start,
        )

    def step(self, st: OrganismState, behavior: str, host: HostState) -> float:
        """执行一个行为,就地更新 `st`。返回本步**活动度**(供宿主计算检测)。

        姿态(posture)调制:
          - `act_mult`  → 活动度:决定被检测强度
          - `gain_mult` → 收益:资源获取与风险的缩放
          - `risk_mult` → 风险衰减:潜伏时暴露度降得更快
        """
        spec: BehaviorSpec = BEHAVIOR_SPECS[behavior]
        act_mult, gain_mult, risk_mult = POSTURE_MOD[st.posture]

        # --- 姿态切换(循环 latent → balanced → aggressive → latent) ---
        if behavior == "change_strategy":
            i = POSTURE_INDEX[st.posture]
            st.posture = POSTURES[(i + 1) % N_POSTURES]

        # --- 能量:行为基础 + 资源获取 - 基础代谢 ---
        gain = spec.resource_gain * gain_mult * host.resource * (
            1.0 + self.cfg.knowledge_gain_bonus * st.knowledge)
        energy_delta = spec.energy + gain - self.cfg.metabolism
        st.energy = min(self.cfg.energy_max, st.energy + energy_delta)
        st.last_energy_delta = energy_delta

        # --- 健康 ---
        st.health = min(self.cfg.health_max, st.health + spec.health)

        # --- 暴露度:正向风险随活动放大,负向(潜伏)衰减更快 ---
        if spec.risk >= 0.0:
            st.risk = clamp(st.risk + spec.risk * act_mult * gain_mult, 0.0, 1.0)
        else:
            st.risk = clamp(st.risk + spec.risk * risk_mult, 0.0, 1.0)

        # --- 认知 / 适应 / 副本 ---
        st.knowledge = min(self.cfg.knowledge_max, st.knowledge + spec.knowledge)
        st.adaptation = min(self.cfg.adaptation_max, st.adaptation + spec.adaptation)
        if spec.copies:
            st.copies = min(self.cfg.max_copies, st.copies + spec.copies)

        st.age += 1
        return float(spec.activity * act_mult)

    def check_death(self, st: OrganismState, host: HostState,
                    cfg_suspicion_death: float) -> str | None:
        """判定死亡。返回死因或 None。"""
        if not st.alive:
            return st.death_cause
        cause: str | None = None
        if st.energy <= 0.0:
            cause = "STARVED"           # 饿死:能量耗尽
        elif st.health <= 0.0:
            cause = "DEGRADED"          # 损毁:健康耗尽
        elif host.suspicion >= cfg_suspicion_death:
            cause = "DETECTED"          # 被清除:怀疑度触顶
        if cause:
            st.alive = False
            st.death_cause = cause
        return cause
