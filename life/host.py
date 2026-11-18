"""宿主模拟器:可 tick 的闭环环境。

与 LDM 的 `EnvironmentManager` 的根本区别:
  - `EnvironmentManager` 采集**真机静态快照**(psutil/platform),用于侦察任务。
  - `HostSim` 是**动态闭环**:资源会衰减、检测压力会在四种 regime 间切换、
    宿主会周期性重启并清除未持久化的个体。**压力是随时间产生的,不是常量。**

个体看不到 regime 名字 —— 只能通过带噪声的监测强度与资源信号推断。
这一点是"适应行为"能否成立的前提:如果直接把 regime 标签喂给模型,
它学到的就只是查表,而不是适应。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from life.config import REGIMES, HostConfig, Regime


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else hi if v > hi else v


@dataclass
class HostState:
    """宿主可观测状态(资源类全部归一化到 [0,1])。"""

    tick: int = 0
    cpu_free: float = 0.80       # 空闲算力
    mem_free: float = 0.70       # 空闲内存
    disk_free: float = 0.75      # 空闲磁盘
    net_free: float = 0.90       # 可用带宽
    monitor: float = 0.15        # 检测压力真值
    suspicion: float = 0.12      # 宿主的怀疑度累积(对个体的威胁)
    uptime: int = 0              # 宿主已运行 tick
    restarts: int = 0            # 已发生重启次数
    regime_name: str = "CALM"    # **仅用于日志/分析,不进观测**

    @property
    def resource(self) -> float:
        """综合资源丰度 —— `consume` 的收益基数。"""
        return (self.cpu_free * 0.4 + self.mem_free * 0.3
                + self.disk_free * 0.2 + self.net_free * 0.1)


@dataclass
class HostSim:
    """宿主模拟器。每次 `step()` 推进一个 tick。"""

    cfg: HostConfig = field(default_factory=HostConfig)
    rng: random.Random = field(default_factory=lambda: random.Random(0))

    state: HostState = field(init=False)
    _regime: Regime = field(init=False)
    _regime_left: int = field(init=False)
    _restart_at: int = field(init=False)
    _regime_history: list[dict[str, Any]] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self.reset()

    # ---------------- 生命周期 ----------------
    def reset(self) -> HostState:
        """重新开始一个宿主生命周期。"""
        self._regime = REGIMES[0]
        self._regime_left = self._sample_regime_len()
        self._regime_history = []
        up = self.cfg.start_uptime
        self.state = HostState(
            tick=0,
            cpu_free=0.80, mem_free=0.70, disk_free=0.75, net_free=0.90,
            monitor=self._regime.monitor,
            suspicion=self.cfg.suspicion_start,
            uptime=up,
            regime_name=self._regime.name,
        )
        self._restart_at = up + self.rng.randint(*self.cfg.restart_every)
        return self.state

    def _sample_regime_len(self) -> int:
        return self.rng.randint(self.cfg.regime_min_len, self.cfg.regime_max_len)

    def _advance_regime(self) -> None:
        """切换到下一个 regime —— 刻意允许从 CALM 直接跳 HUNTED(突袭)。"""
        self._regime_left -= 1
        if self._regime_left > 0:
            return
        names = [r.name for r in REGIMES]
        if self.rng.random() < 0.20:                       # 20% 概率突袭
            nxt = REGIMES[names.index("HUNTED")]
        else:
            nxt = self.rng.choice([r for r in REGIMES if r.name != self._regime.name])
        self._regime = nxt
        self._regime_left = self._sample_regime_len()
        self._regime_history.append({"tick": self.state.tick, "regime": nxt.name})

    # ---------------- 推进 ----------------
    def step(self, activity: float, risk: float, evasion: float = 0.0) -> dict[str, Any]:
        """推进一 tick。

        `activity`: 本步活动度(已被 posture 调制)—— 决定被检测强度。
        `risk`:     个体当前暴露度。
        `evasion`:  个体适应度换算出的规避能力 ∈ [0,1] —— 降低有效检测强度。
        返回本 tick 事件(是否重启 / 当前 regime)。
        """
        st = self.state
        st.tick += 1
        st.uptime += 1
        self._advance_regime()

        r = self._regime
        jitter = lambda: self.rng.uniform(-0.03, 0.03)  # noqa: E731
        st.cpu_free = clamp(st.cpu_free + (r.resource - st.cpu_free) * r.drift + jitter())
        st.mem_free = clamp(st.mem_free + (r.resource - st.mem_free) * r.drift * 0.8 + jitter())
        st.disk_free = clamp(st.disk_free + (r.resource - st.disk_free) * r.drift * 0.5 + jitter())
        st.net_free = clamp(st.net_free + (r.resource - st.net_free) * r.drift * 0.7 + jitter())
        st.monitor = clamp(st.monitor + (r.monitor - st.monitor) * r.drift * 1.5
                           + jitter() * 0.5)

        # 检测累积:活动度 + 暴露度,被"适应度 → 规避能力"打折
        effective = st.monitor * (1.0 - evasion)
        st.suspicion = clamp(
            st.suspicion
            + effective * (activity + risk) * self.cfg.detect_k
            - (1.0 - effective) * self.cfg.detect_decay,
            0.0, 1.5,
        )

        event: dict[str, Any] = {"restart": False, "regime": self._regime.name}
        if st.uptime >= self._restart_at and self.cfg.restart_clears:
            st.restarts += 1
            st.uptime = 0
            self._restart_at = self.rng.randint(*self.cfg.restart_every)
            event["restart"] = True
        return event

    def regime_history(self) -> list[dict[str, Any]]:
        return list(self._regime_history)
