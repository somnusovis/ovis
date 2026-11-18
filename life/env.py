"""LifeEnv —— 宿主 + 个体 + 行为的闭环。

    obs = env.reset(seed)
    while not done:
        a = controller(obs)                  # 行为选择(不是工具调用)
        obs, r, done, info = env.step(a)

接口刻意做成 Gym 风格(但零依赖),这样控制器可以插拔:
随机策略 / 手写启发式 / 线性策略 / MLP / 10M transformer —— 都在同一个 fitness 上比。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from life.config import BEHAVIORS, ACTION_INDEX, N_ACTIONS, LifeConfig
from life.fitness import EpisodeStats, compute_fitness
from life.host import HostSim, HostState, clamp
from life.organism import Organism, OrganismState

# 每 tick 的稠密奖励权重(与 FitnessConfig 口径一致,便于信用分配)
R_SURVIVE = 1.0
R_RISK = 0.5
R_ADAPT = 0.2
R_DANGER = 3.0          # suspicion 超过危险线后的惩罚系数
DANGER_LINE = 0.75
R_HUNGRY = 0.5
HUNGRY_LINE = 15.0


@dataclass
class LifeEnv:
    """生命环境。单个体、单宿主、离散行为空间。"""

    cfg: LifeConfig = field(default_factory=LifeConfig)
    seed: int = 0

    host: HostSim = field(init=False)
    organism: Organism = field(init=False)
    state: OrganismState = field(init=False)
    stats: EpisodeStats = field(init=False)
    done: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self.host = HostSim(cfg=self.cfg.host, rng=self._rng)
        self.organism = Organism(cfg=self.cfg.organism)
        self.reset(self.seed)

    # ---------------- 生命周期 ----------------
    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.seed = seed
        self._rng = random.Random(self.seed)
        self.host = HostSim(cfg=self.cfg.host, rng=self._rng)
        self.state = self.organism.reset()
        self.host.state.suspicion = self.cfg.host.suspicion_start
        self.stats = EpisodeStats()
        self.done = False
        return self.observe()

    def observe(self) -> np.ndarray:
        return self.state.vector(self.host.state, self.cfg.organism)

    # ---------------- 推进 ----------------
    def step(self, action: int | str) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        if self.done:
            raise RuntimeError("episode 已结束,请先 reset()")
        behavior = BEHAVIORS[action] if isinstance(action, int) else action
        if behavior not in ACTION_INDEX:
            raise ValueError(f"未知行为: {behavior}")

        st, host = self.state, self.host.state
        prev_energy = st.energy
        prev_susp = host.suspicion

        # 1) 行为作用于个体自身
        activity = self.organism.step(st, behavior, host)

        # 2) 宿主推进一 tick(检测累积 / regime 切换 / 重启)
        event = self.host.step(activity=activity, risk=st.risk,
                              evasion=st.evasion(self.cfg.organism))

        # 3) 宿主重启 → 有副本则替死,否则未持久化个体被清除
        if event["restart"]:
            if st.copies > 0:
                st.copies -= 1
                st.health = max(0.0, st.health - self.cfg.organism.restart_copy_health_cost)
                st.energy *= (1.0 - self.cfg.organism.restart_copy_energy_cost)
                event["copy_lost"] = True
            else:
                st.alive = False
                st.death_cause = "CLEARED"

        # 4) 死亡判定
        self.organism.check_death(st, host, self.cfg.organism.suspicion_death)

        # 5) 记账
        s = self.stats
        s.ticks += 1
        s.sum_risk += st.risk
        s.sum_adaptation += st.adaptation
        s.sum_suspicion += host.suspicion
        s.action_counts[behavior] = s.action_counts.get(behavior, 0) + 1
        if behavior == "change_strategy":
            s.posture_switches += 1
        gain = max(0.0, st.energy - prev_energy + self.cfg.organism.metabolism)
        s.total_resource_gain += gain
        s.total_energy_spent += max(0.0, prev_energy - st.energy)
        s.regime_ticks[host.regime_name] = s.regime_ticks.get(host.regime_name, 0) + 1
        s.copies = st.copies
        s.alive = st.alive
        s.death_cause = st.death_cause

        # 6) 奖励与终止
        reward = self._reward(host, st)
        if not st.alive or host.tick >= self.cfg.host.horizon:
            self.done = True

        info = {
            "tick": host.tick,
            "regime": host.regime_name,          # 仅用于分析,不进观测
            "behavior": behavior,
            "death_cause": st.death_cause,
            "suspicion": round(host.suspicion, 4),
            "restart": event["restart"],
            "copy_lost": bool(event.get("copy_lost")),
            "copies": st.copies,
            "susp_delta": round(host.suspicion - prev_susp, 5),
        }
        return self.observe(), reward, self.done, info

    def _reward(self, host: HostState, st: OrganismState) -> float:
        r = R_SURVIVE - R_RISK * st.risk + R_ADAPT * st.adaptation
        r -= R_DANGER * max(0.0, host.suspicion - DANGER_LINE)
        r -= R_HUNGRY * (1.0 if st.energy < HUNGRY_LINE else 0.0)
        return r

    # ---------------- 结算 ----------------
    def fitness(self) -> dict[str, Any]:
        return compute_fitness(self.stats, self.cfg.fitness)

    def render(self) -> str:
        st, host = self.state, self.host.state
        return (f"t={host.tick:>3} {host.regime_name:<9} "
                f"E={st.energy:6.2f} H={st.health:6.2f} risk={st.risk:.3f} "
                f"susp={host.suspicion:.3f} adapt={st.adaptation:.3f} "
                f"posture={st.posture:<10} alive={st.alive}")


def random_policy(env: LifeEnv, rng: random.Random | None = None) -> int:
    """均匀随机行为 —— 下界基线。"""
    r = rng or random.Random()
    return r.randrange(N_ACTIONS)


def rollout(env: LifeEnv, policy, seed: int | None = None,
            record: bool = False) -> dict[str, Any]:
    """跑一个 episode,返回 fitness 与轨迹摘要。

    `policy`: 可调用 `(env) -> int|str`,或带 `.act(obs, env)` 的对象。
    """
    obs = env.reset(seed)
    if hasattr(policy, "reset"):
        policy.reset()          # 有历史缓冲的控制器(如 transformer)需要清空
    trace: list[dict[str, Any]] = []
    while not env.done:
        a = policy.act(obs, env) if hasattr(policy, "act") else policy(env)
        obs, r, done, info = env.step(a)
        if record:
            trace.append({**info, "reward": round(r, 4)})
    out = env.fitness()
    out["regime_ticks"] = dict(env.stats.regime_ticks)
    out["action_counts"] = dict(env.stats.action_counts)
    if record:
        out["trace"] = trace
        out["regime_history"] = env.host.regime_history()
    return out
