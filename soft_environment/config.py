"""软环境配置。

全部阈值参数化（计划 C1）。`ecosystem_budget_mb` 与 Governor 的预算口径一致。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from soft_environment.measured import MEASURED_NONE, MEASURED_SOURCES

# 世界分区。第一版是纯标签，没有空间距离概念 ——
# 生物"位置"只是 zone 字符串，`MOVE` 在 Phase 3 之前不存在。
DEFAULT_LOCATIONS: tuple[str, ...] = tuple(f"zone_{i:02d}" for i in range(8))

# 压力来源（`PressureConfig.mode` 的合法取值）。
PRESS_SIMULATED = "simulated"   # 由世界状态确定性算出（带 RNG 噪声）—— Phase 2a 默认
PRESS_MEASURED = "measured"     # 由**外生输入读数**算出（纯函数，不碰 RNG）—— Phase 4-A
PRESS_GOVERNOR = "governor"     # 直接读真实机器（非确定性，**不进确定性测试**）
PRESS_MODES: tuple[str, ...] = (PRESS_SIMULATED, PRESS_MEASURED, PRESS_GOVERNOR)

# `suspicion` 的夹取上界。`life/host.py` 的 `clamp(..., 0.0, 1.5)` 与
# `bridge/host.py::SUSPICION_MAX` 都是 1.5，但 `soft_environment` 不能 import `life`，
# 所以只能写常量 —— 一致性由 `bridge/tests/test_actions.py` 锁住。
#
# 为什么必须知道它：威胁线设到上界之上就**永远不会触发**，而那是**静默**的
# （世界看起来正常运行，威胁事件一次都不发）。所以 `__post_init__` 会拒绝这种配置。
SUSPICION_MAX: float = 1.5

# 怀疑度触顶的默认威胁线。等于 `life.OrganismConfig.suspicion_death`（1.00）——
# **阈值不变，只是后果从"死亡"改成"环境威胁"**（用户裁定 2）。
DEFAULT_THREAT_SUSPICION: float = 1.00

# Stage 3.5：`SoftEnvConfig.reproduction` 的**合法键白名单**。
#
# 口径与 `ReproductionConfig`（`simulation/lifecycle.py`）逐字对应，
# 但**不能 import 它**（`soft_environment` 不依赖 `simulation`）。
# 一致性由 `simulation/tests/test_lifecycle.py` 锁住：那里会断言
# "白名单 == `dataclasses.fields(ReproductionConfig)` 的名字集合"，
# 所以两边任何一侧加字段而忘了同步，测试立刻红。
REPRODUCTION_KEYS: frozenset[str] = frozenset({
    "energy_threshold",
    "min_age",
    "cooldown",
    "max_population",
    "energy_cost",
})

# 新生个体的**初始暴露度**。等于 `life.OrganismConfig.risk_start`（0.35）——
# `soft_environment` 不能 import `life`，所以只能写常量；
# 一致性由 `bridge/tests/test_organism.py` 锁住（与 `SUSPICION_MAX` 同一套路）。
#
# 口径：`OrganismRecord.stress` 在 `state.py` 里声明的语义就是
# `life.OrganismState.risk`（**暴露度**，生命域的量）。它**不是**世界量。
#
# ⚠️ 别再用出生时的 `pressure.environment_pressure` 填这个字段（Phase 4-B 前的旧写法）：
#   - 那是**世界量**（`mean(cpu, memory)`），写进生命域字段属于跨域污染；
#   - 它会让 `life.OrganismConfig.risk_start` 变成**死参数**（`to_life_state` 每 tick
#     用 `risk=rec.stress` 物化，出生种子一旦是它，`risk_start` 就永远不生效）；
#   - 而且**换掉它并不等于暴露度就可用了**：`risk` 只有衰减通道、没有增长通道，
#     出生值即上界，之后被 `adapt/idle/hide` 的负风险**单向衰减到 0**。
#     旧写法上界 0.149、新写法上界 0.35（= 出生值），**都够不到 0.55** ——
#     要让基于暴露度的分支可达，得给这个信号接上真实的增长通道，不是改这个数。
DEFAULT_ORGANISM_RISK_START: float = 0.35


@dataclass
class SpawnConfig:
    """资源 / 进程的生成与回收规则。

    设计原则（计划 §9.2）：**资源过剩则生成率下降，资源过低则提高**。
    但 Phase 2a 只做最朴素的调制，不引入复杂食物生态。
    """

    # 食物
    food_energy_range: tuple[float, float] = (10.0, 30.0)
    food_ttl_range: tuple[int, int] = (300, 900)
    food_spawn_interval: int = 5          # 每 N tick 尝试生成
    food_spawn_batch: tuple[int, int] = (0, 2)   # 每次生成 0~K 个
    # 进程
    proc_cpu_cost_range: tuple[float, float] = (1.0, 8.0)
    proc_mem_cost_range: tuple[float, float] = (1.0, 4.0)
    proc_lifetime_range: tuple[int, int] = (100, 500)
    proc_spawn_interval: int = 10
    proc_spawn_batch: tuple[int, int] = (0, 2)

    # 生成率调制：丰度高于此值时生成率线性降到 0
    abundance_high: float = 0.85
    abundance_low: float = 0.25

    # ⚠️ **丰度负反馈总开关。默认 OFF**（用户 2026-09-22 裁定 4 落地）。
    #
    # 世界规则是：
    #     资源减少 → 稀缺 → 竞争加剧
    # 而不是：
    #     资源减少 → 环境自动补充
    #
    # 后者是一条**自动补给负反馈**，会削平稀缺，把"竞争"这个实验变量悄悄抹掉。
    # 所以默认关闭；打开它是一条**独立的实验变量**：
    #
    #     ECO-OPEN-LOOP         abundance_feedback=False   （默认，当前正式世界规则）
    #     ECO-NEGATIVE-FEEDBACK abundance_feedback=True    （对照臂）
    #
    # 注意：`pressure_multiplier`（CPU 压力闸生成率）**不受本开关影响** ——
    # 那是资源保护的硬边界，不是生态反馈。
    abundance_feedback: bool = False


# --------------------------------------------------------------------------
# 无个体场景的回归锚点（**跨阶段锁**）
# --------------------------------------------------------------------------
# 这两个指纹只差一个开关（`SpawnConfig.abundance_feedback`）。
# **区分它们，是为了能明确判断"指纹变了"到底是哪一种：**
#
#   世界规则版本变更  → 锚点**有意**改到另一个已登记的值
#   代码回归          → 锚点**意外**变成两个都不是的第三个值
#
# 用户 2026-09-22 定：不要为了保住旧指纹而违背已确定的世界规则；
# 旧指纹保留为 legacy 锚点，新指纹成为当前正式锚点。
NO_ORGANISM_FINGERPRINT_ABUNDANCE_ON = "54e7f83aa72039a0"   # legacy：旧世界规则
NO_ORGANISM_FINGERPRINT = "1e235c28a81a9bcc"                # 当前正式世界规则


@dataclass
class PressureConfig:
    """压力模型的系数。

    三种来源，**默认纯模拟**（确定性、可复现）：

    ```
    simulated  由世界状态（进程数 / 食物数）确定性算出，带 RNG 噪声。默认。
    measured   由**外生输入读数**算出（`pressure.compute_from_measured`）。
               **纯函数，不消耗 RNG** —— 读数已经录进快照，所以同样逐位可复现。
               Phase 4-A 加的，对应法则二"资源是真的"。
    governor   直接读真实机器（`GovernorPressureSource`）。
               **非确定性**，不进确定性测试，只用于观察真实占用。
    ```

    ⚠️ `simulated` 与 `measured` 的 **RNG 消耗不同**（后者一次都不消耗），
    所以**中途切换 mode 会破坏确定性恢复**。mode 是世界的构造参数，不是运行期开关。

    真实 CPU → 虚拟进程的映射（Phase 2b）仍然没做。
    """

    mode: str = PRESS_SIMULATED             # simulated | measured | governor
    base_cpu: float = 0.08
    base_memory: float = 0.20
    cpu_per_process: float = 0.006         # 每个存活进程贡献的 CPU 压力
    mem_per_process: float = 0.004
    mem_per_food: float = 0.0015
    noise: float = 0.01                    # 均匀噪声幅度
    # 压力等级阈值（与 Governor 的 Thresholds 口径一致）
    warn: float = 0.70
    critical: float = 0.85
    emergency: float = 0.95
    # 事件触发阈值：CPU 压力跨越这个幅度就发 RISE / DROP 事件
    cpu_event_delta: float = 0.05


@dataclass
class SoftEnvConfig:
    """软环境总配置。"""

    seed: int = 0
    locations: tuple[str, ...] = DEFAULT_LOCATIONS

    # 规模硬上限（计划 §9.3）。达到上限时 spawn 被 **reject**，不是继续生成。
    max_food: int = 128
    max_processes: int = 64
    max_events: int = 10000

    # 初始规模（用于快照基线实验的受控设定）
    initial_food: int = 16
    initial_processes: int = 8
    population: int = 1

    # ---------------- 个体世界法则（Phase 4-B，用户裁定 2）----------------
    # 法则十三：死亡只由这三条 —— `energy<=0` / `health<=0` / `age>=lifespan`。
    #
    # 寿命上限（tick）。`None` = **不限寿命**（默认）。
    #
    # ⚠️ 为什么默认关闭：`life/` 里**根本不存在** `lifespan`（全仓 grep 为空），
    # 所以这是 Digital Organism **新加**的世界法则。打开它会改变已跑通的
    # 1000-tick 闭环结果（那里 age 到 1000 仍然存活），所以按"默认零影响"的纪律
    # 留作**独立实验变量**（与裁定 4 的 `abundance_multiplier` 同口径）。
    # 判定点在 `bridge.actions.check_and_apply_death`（`life` 冻结，不进 `life`）。
    organism_lifespan: int | None = None
    # 怀疑度触顶的**威胁线**（裁定 2：**这不是死因**，只发环境威胁事件）。
    # 默认 1.00 = `life.OrganismConfig.suspicion_death` —— 阈值不变，后果变了。
    organism_threat_suspicion: float = DEFAULT_THREAT_SUSPICION

    # ---------------- 繁殖（Stage 3.5）----------------
    # **默认关闭**（`energy_threshold=None`）→ 与 Stage 1/2 行为逐位一致。
    #
    # ⚠️ 为什么是 dict 而不是 `ReproductionConfig` 对象：
    # `soft_environment` **不能 import `simulation`**（依赖铁律，有子进程测试锁着），
    # 而 `ReproductionConfig` 住在 `simulation/lifecycle.py`。
    # 所以这里只存**原始参数**，由 `simulation` 侧构造协调器时解析 ——
    # 与 `SoftEnvConfig` 不 import `life` 是同一个纪律。
    #
    # 合法键（全部可选）：energy_threshold / min_age / cooldown /
    #                     max_population / energy_cost
    # 非法的键**响亮报错**，不静默忽略 —— 拼错的参数 = 一个静默失效的实验。
    reproduction: dict[str, Any] = field(default_factory=dict)

    spawn: SpawnConfig = field(default_factory=SpawnConfig)
    pressure: PressureConfig = field(default_factory=PressureConfig)

    # 与 Governor 同口径的生态预算
    ecosystem_budget_mb: int = 2048

    # ---------------- 进程资源预算（Phase 2b-B）----------------
    # 单位是 **CU（cost unit）**，不是 CPU% 也不是 MB。见 bridge/metabolism.py 的口径说明。
    # 留 None = 按 derive_budgets() 推导（满池成本 = 预算）。
    cpu_budget: float | None = None
    memory_budget: float | None = None
    # 是否让预算**真正约束**生成（reject 超预算的进程）。
    # 默认 False = 与 Phase 2a 行为**完全一致**（指纹不变）。
    # 打开会改变行为 → 指纹改变 → 必须重新记录基线。
    enforce_budget: bool = False

    # ---------------- 外生输入（Phase 4-A）----------------
    # 法则二要求"资源是真的"：世界要吃真实机器的读数。
    # 但真实读数不可复现，所以走**记录 / 回放**通道 —— 见 soft_environment/measured.py。
    #
    #   none   不产生外生输入。**默认**，行为与 Phase 2a 逐位一致（指纹不变）。
    #   record 采样真实机器 → 追加进日志 → 喂给世界。运行完用 `env.measured_log`
    #          取走日志（它是可以搬走的"外生输入台账"）。
    #   replay 从日志按游标读，**不采样**。必须通过
    #          `SoftEnvironment.start(cfg, measured_log=...)` 或
    #          `SoftEnvironment.restore(blob, measured_log=...)` 提供日志，
    #          否则响亮地报 ValueError（绝不静默退回 none）。
    measured_source: str = MEASURED_NONE
    # 采样磁盘占用的路径。VM 上是 `/`，开发机上按需给。
    measured_disk_path: str = "."
    # 分层采样节奏（**墙钟秒**，不是 tick）—— 裁定 6：tick 是逻辑时间，
    # 一秒钟可以跑几百个 tick，所以很多 tick 共享同一次采样。
    measured_cpu_interval_s: float = 1.0
    measured_disk_interval_s: float = 5.0
    measured_proc_interval_s: float = 2.0

    def __post_init__(self) -> None:
        """**响亮地拒绝**自相矛盾的配置。

        这一类检查存在的唯一理由：错误配置的失败方式都是**静默**的 ——
        拼错的 `measured_source` 会悄悄退化成 `none`（一次真实实验变成一次模拟实验），
        而 `pressure.mode="measured"` 配 `measured_source="none"` 会让压力
        永远吃不到读数。两者都不会抛异常，只会给出一个看起来正常的错误结果。
        """
        if self.measured_source not in MEASURED_SOURCES:
            raise ValueError(
                f"未知 measured_source: {self.measured_source!r}；合法取值 {MEASURED_SOURCES}")
        if self.pressure.mode not in PRESS_MODES:
            raise ValueError(
                f"未知 pressure.mode: {self.pressure.mode!r}；合法取值 {PRESS_MODES}")
        if self.pressure.mode == PRESS_MEASURED and self.measured_source == MEASURED_NONE:
            raise ValueError(
                "pressure.mode='measured' 需要外生输入读数，但 measured_source='none'。"
                "要么把 measured_source 设成 'record'/'replay'，"
                "要么把 pressure.mode 留在 'simulated'。")
        if self.organism_lifespan is not None and self.organism_lifespan < 1:
            raise ValueError(
                f"organism_lifespan 必须 >= 1 或 None（不限），收到 {self.organism_lifespan}")
        # 威胁线必须落在 `suspicion` 的**可达范围**内。
        # 设到上界之上 = 永远不会触发 = 一条**静默失效**的法则，所以拒绝。
        if not (0.0 < self.organism_threat_suspicion <= SUSPICION_MAX):
            raise ValueError(
                f"organism_threat_suspicion 必须落在 (0, {SUSPICION_MAX}] 内"
                f"（suspicion 被夹在这个区间，超出就永远不会触发），"
                f"收到 {self.organism_threat_suspicion}")
        # Stage 3.5：繁殖参数的**键名白名单**。
        #
        # 为什么在这里挡：`reproduction` 是裸 dict，拼错一个键
        # （`energy_thresold`）会被 `simulation` 侧当成"没给这个参数"静默忽略 →
        # 一个本应开启繁殖的实验悄悄跑成不繁殖。这正是本项目头号敌人。
        if self.reproduction:
            unknown = set(self.reproduction) - REPRODUCTION_KEYS
            if unknown:
                raise ValueError(
                    f"reproduction 里有未知键：{sorted(unknown)}；"
                    f"合法键：{sorted(REPRODUCTION_KEYS)}")

    def location_at(self, rng_index: int) -> str:
        """按索引取分区（调用方负责给确定性的索引）。"""
        return self.locations[rng_index % len(self.locations)]

    def budgets(self) -> tuple[float, float]:
        """解析后的 `(cpu_budget, memory_budget)`，单位 CU。

        **本方法是预算口径的唯一真相源。** `bridge.metabolism.default_budgets`
        只是委托到 `derive_budgets()`，不另写一份公式 —— 否则两边会漂。

        优先级：显式 `cpu_budget` / `memory_budget` > `derive_budgets()` 推导值。
        两者可以只给一个，另一个走推导。
        """
        d_cpu, d_mem = derive_budgets(self.max_processes, self.spawn)
        return (
            d_cpu if self.cpu_budget is None else self.cpu_budget,
            d_mem if self.memory_budget is None else self.memory_budget,
        )


def derive_budgets(max_processes: int, spawn: SpawnConfig) -> tuple[float, float]:
    """推导默认预算：**满池成本 = 预算**。

    口径理由：这样"池满 → 占用率 1.0，池空 → 占用率 0.0"，
    数字自解释；而且**只用配置里的参数，不读任何真机读数**，
    所以完全可复现、能进确定性测试。

    ⚠️ 这是**预算/调度**口径，与 `pressure.py` 的**人头压力模型**
    （`cpu_per_process × 进程数`）不是同一套东西，两者不得互相替代。
    见 `bridge/metabolism.py` 的对照表。
    """
    clo, chi = spawn.proc_cpu_cost_range
    mlo, mhi = spawn.proc_mem_cost_range
    n = max(0, int(max_processes))
    return (n * (clo + chi) / 2.0, n * (mlo + mhi) / 2.0)


__all__ = [
    "DEFAULT_LOCATIONS",
    "DEFAULT_THREAT_SUSPICION",
    "PRESS_GOVERNOR",
    "PRESS_MEASURED",
    "PRESS_MODES",
    "PRESS_SIMULATED",
    "PressureConfig",
    "SUSPICION_MAX",
    "SoftEnvConfig",
    "SpawnConfig",
    "derive_budgets",
]
