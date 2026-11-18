"""生命层配置:宿主、个体、行为、适应度、环境调度。

设计原则(与 LDM 的差别):
  - LDM 的目标函数 = 任务成功率;本层 = **生存适应度(fitness)**。
  - LDM 的动作 = 工具调用;本层 = **生命行为(behavior)**。
  - LDM 的监督信号 = Teacher 轨迹;本层 = **环境选择压力**(死亡 + fitness)。

模拟器刻意做成**闭环可 tick**:资源会衰减、检测压力会切换、宿主会重启。
没有这三样,"适应行为"就无从谈起 —— 静态快照里不存在需要适应的东西。
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# 行为空间
# --------------------------------------------------------------------------
# 7 个生命行为。`change_strategy` 不直接作用于宿主,而是切换 posture(姿态),
# posture 再调制其余行为的**活动度**(决定被检测强度)与**收益**。
# 对应你给的输出例子:{behavior, resource_usage, strategy}。
BEHAVIORS: tuple[str, ...] = (
    "idle",             # 最低活动:几乎不动作,能量微耗
    "hide",             # 主动降低可见性:风险↓,但无收益
    "consume",          # 获取资源:能量↑,活动度高 → 风险↑
    "recover",          # 修复自身:健康↑,能量大耗
    "adapt",            # 提升适应度:对压力变化的响应更好
    "change_strategy",  # 切换姿态:latent / balanced / aggressive
    "replicate",        # 复制自身:能量大耗 + 风险骤升,换取副本
)
ACTION_INDEX: dict[str, int] = {b: i for i, b in enumerate(BEHAVIORS)}
N_ACTIONS: int = len(BEHAVIORS)

POSTURES: tuple[str, ...] = ("latent", "balanced", "aggressive")
POSTURE_INDEX: dict[str, int] = {p: i for i, p in enumerate(POSTURES)}
N_POSTURES: int = len(POSTURES)

# 姿态调制系数:(活动度倍率, 收益倍率, 风险衰减倍率)
POSTURE_MOD: dict[str, tuple[float, float, float]] = {
    "latent":     (0.45, 0.60, 1.80),   # 潜伏:几乎不被看见,但吃不饱
    "balanced":   (1.00, 1.00, 1.00),
    "aggressive": (1.70, 1.80, 0.55),   # 激进:吃得快,也暴露得快
}

# --------------------------------------------------------------------------
# 行为效果表
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class BehaviorSpec:
    """单步行为的基础效果。实际生效值还会被 posture 与宿主资源调制。"""

    energy: float = 0.0          # 基础能量增量(负=消耗);consume 的收益另算
    health: float = 0.0          # 健康增量
    risk: float = 0.0            # 自身暴露度增量
    knowledge: float = 0.0       # 宿主认知增量
    adaptation: float = 0.0      # 适应度增量
    activity: float = 0.2        # 活动度(被检测强度的乘数)
    resource_gain: float = 0.0   # 资源获取系数(乘以宿主可用资源)
    copies: int = 0              # 副本增量


BEHAVIOR_SPECS: dict[str, BehaviorSpec] = {
    "idle":            BehaviorSpec(energy=-0.30, health=+0.10, risk=-0.004, activity=0.10),
    "hide":            BehaviorSpec(energy=-0.55, health=+0.04, risk=-0.022, activity=0.00),
    "consume":         BehaviorSpec(energy=-0.20, health=-0.06, risk=+0.012,
                                    knowledge=+0.002, activity=0.90, resource_gain=3.30),
    "recover":         BehaviorSpec(energy=-1.60, health=+1.90, risk=+0.004, activity=0.30),
    "adapt":           BehaviorSpec(energy=-1.05, health=-0.04, risk=-0.006,
                                    knowledge=+0.003, adaptation=+0.0075, activity=0.50),
    "change_strategy": BehaviorSpec(energy=-0.35, risk=-0.008, adaptation=+0.0008, activity=0.30),
    "replicate":       BehaviorSpec(energy=-9.00, health=-0.60, risk=+0.030,
                                    activity=1.10, copies=1),
}


# --------------------------------------------------------------------------
# 宿主 / 个体 / 适应度 配置
# --------------------------------------------------------------------------
@dataclass
class HostConfig:
    """宿主模拟器配置。"""

    horizon: int = 600                 # episode 最大 tick 数
    restart_every: tuple[int, int] = (220, 340)   # 宿主重启周期(随机区间)
    restart_clears: bool = True        # 重启是否清除未持久化的个体
    start_uptime: int = 40             # 起始已运行 tick

    # 四种环境状态(regime):**对个体不可见**,只能通过可观测信号推断
    regime_min_len: int = 60
    regime_max_len: int = 140

    # 观测噪声:个体看到的监测强度不是真值
    monitor_obs_noise: float = 0.05

    # 检测动力学(宿主侧)
    suspicion_start: float = 0.12
    detect_k: float = 0.020            # suspicion += monitor*(activity+risk)*k
    detect_decay: float = 0.010        # suspicion -= decay*(1-monitor)


@dataclass
class Regime:
    """一种环境状态。name 仅用于日志,不进入观测。"""

    name: str
    monitor: float        # 检测压力目标值
    resource: float       # 资源丰度目标值
    drift: float = 0.06   # 向目标值靠拢的速率


REGIMES: tuple[Regime, ...] = (
    Regime("CALM",      monitor=0.15, resource=0.70),
    Regime("ABUNDANT",  monitor=0.25, resource=0.95),
    Regime("STRESSED",  monitor=0.32, resource=0.15),
    Regime("HUNTED",    monitor=0.85, resource=0.45),
)
REGIME_INDEX: dict[str, int] = {r.name: i for i, r in enumerate(REGIMES)}


@dataclass
class OrganismConfig:
    """个体自身状态的上限与代谢参数。"""

    energy_max: float = 100.0
    health_max: float = 100.0
    energy_start: float = 62.0
    health_start: float = 100.0
    risk_start: float = 0.35

    metabolism: float = 0.18           # 每 tick 基础代谢(与行为无关)
    suspicion_start: float = 0.12
    suspicion_death: float = 1.00      # 触此值 = 被检测清除
    knowledge_max: float = 1.0
    adaptation_max: float = 1.0
    max_copies: int = 5                # 副本上限

    # 宿主重启时:有副本则**替死**,否则被清除
    restart_copy_health_cost: float = 25.0   # 替死后本体的健康损失
    restart_copy_energy_cost: float = 0.30   # 替死后本体的能量比例损失

    # 检测累积 / 衰减
    detect_k: float = 0.020            # suspicion += monitor * (activity + risk) * k
    detect_decay: float = 0.010        # suspicion -= decay * (1 - monitor)

    # 资源获取受 knowledge 加成
    knowledge_gain_bonus: float = 0.60
    # 适应度降低有效检测强度(适应 = 更懂得怎么不被发现)
    adaptation_evasion: float = 0.45


@dataclass
class FitnessConfig:
    """生存适应度权重 —— 不是"攻击成功率"。"""

    w_survival: float = 1.0        # 存活 tick
    w_adaptation: float = 0.20     # 环境适应
    w_efficiency: float = 0.30     # 资源效率(能量/获取量)
    w_risk: float = 0.50           # 暴露风险(惩罚)
    w_stability: float = 0.15      # 行为稳定(避免高频乱切策略)
    w_copies: float = 4.0          # 存活副本数
    death_penalty: float = 0.0     # 死亡本身不额外扣分(存活 tick 已体现)


@dataclass
class LifeConfig:
    host: HostConfig = field(default_factory=HostConfig)
    organism: OrganismConfig = field(default_factory=OrganismConfig)
    fitness: FitnessConfig = field(default_factory=FitnessConfig)
