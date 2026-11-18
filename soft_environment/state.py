"""软环境状态对象 —— **单一真相源**。

Phase 2a 只做容器，不做行为。这里的每个对象都是纯数据：
没有方法去"驱动"环境，没有引用外部对象，没有打开的文件句柄。
这样做的唯一理由是 **快照 / 恢复的确定性**：

  - 状态全部集中在 `SoftWorldState` 一个 dataclass 里 → `pickle` 即可完整捕获；
  - 所有随机数来自环境持有的**单个 `random.Random`** → 恢复时连 RNG 状态一起存；
  - ID 用**状态里的计数器**生成，不用 uuid / 全局计数器 → 恢复后 ID 序列连续；
  - 容器用 `dict`（插入序确定），不用 `set` → 迭代顺序可复现。

与 `life/` 的边界（Phase 2a 裁定）：**不复用 `life/host.py` 的 resource / fitness 语义**。
`life` 是冻结的参考实现，新软环境有自己的世界规则。

与 `ldm.world.Entity` 的边界：本模块**不认识** `Entity`。
Entity 是协议层的状态表示，由 `adapters/entity_adapter.py` **单向**生成。
方向永远是 `SoftWorldState → Entity`，不允许反过来。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

# --------------------------------------------------------------------------
# 环境对象
# --------------------------------------------------------------------------
@dataclass
class Food:
    """一份环境资源。极简：不含营养类型 / 质量 / 腐败曲线等生态细节。"""

    id: str
    energy: float
    location: str
    spawn_tick: int
    expires_at: int
    alive: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SandboxProcess:
    """软环境**自己创建、自己管理**的受控进程。

    注意：这不是真实主机进程，也不是 `ldm/environment/process.py` 采集到的进程。
    它只是一个带资源成本的生态对象。Phase 2a **不做**真实 CPU → 虚拟进程的映射。

    `cpu_cost` / `memory_cost` 是**声明成本**，不驱动任何真实资源消耗 ——
    它们是给 Phase 2b 的映射层预留的接口。
    """

    id: str
    cpu_cost: float
    memory_cost: float
    location: str
    spawn_tick: int
    expires_at: int
    alive: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OrganismRecord:
    """个体状态。**Phase 3 起是 `life.OrganismState` 的无损存储形式。**

    ## 为什么存成 Record 而不是直接存 `life.OrganismState`

    依赖铁律：`soft_environment` **不得 import `bridge`，也不得 import `life`**
    （有子进程测试锁着）。所以本模块不能持有 `life` 的类型，只能提供一份
    **字段等价的存储形式**，由 `bridge/organism.py` 双向转换。

    ```
    life.OrganismState  ←── bridge.organism ──→  OrganismRecord（本类）
          权威语义                                      存储形式
    ```

    两者字段**一一对应、无重复真相源**。唯一的改名是
    `life.OrganismState.risk` ↔ `OrganismRecord.stress`（同一语义：暴露度）。

    ## 字段对应表

    | `life.OrganismState` | 本类 | 说明 |
    |---|---|---|
    | `energy` / `health` / `age` / `alive` | 同名 | |
    | `risk` | `stress` | **改名**：软环境侧叫 stress，`life` 侧叫 risk |
    | `knowledge` / `adaptation` / `copies` / `posture` | 同名 | Phase 3 补齐 |
    | `death_cause` / `last_energy_delta` / `last_suspicion_delta` | 同名 | Phase 3 补齐 |
    | — | `id` / `generation` / `location` / `hunger` | 软环境独有 |
    | — | `flagged` | 软环境独有：已被宿主标记（Phase 4-B 裁定 2） |
    | `life.HostState.suspicion` | `suspicion` | **宿主侧每-个体量**，见下 |

    `hunger` 是派生量（`1 - energy / energy_max`），存下来是为了台账可读。

    ## `suspicion` 为什么在这里（Phase 3.3 定案）

    `life` 是 **1 宿主 ↔ 1 个体**（`LifeEnv` docstring："单个体、单宿主"），
    所以"宿主对这个个体的怀疑度"在 Digital Organism 里是**个体侧状态**。
    它对应的是 `life.HostState.suspicion`，**不是** `life.OrganismState` 的字段。

    于是本类是 `life.OrganismState` 的**超集**：12 个同名字段 + 软环境独有 +
    这一个宿主侧量。推进它的公式在 `bridge/host.py::update_suspicion`
    （`life/host.py` 检测动力学的逐字移植）。

    默认值 `0.12` 必须与 `life.HostConfig.suspicion_start` 一致 ——
    `soft_environment` 不能 import `life`，所以只能写常量，
    一致性由 `bridge/tests/test_host.py` 锁住。

    Phase 2a 的占位语义（"没有行为、没有 brain"）**已随 Phase 3 结束**：
    现在这些字段由 `bridge` 每 tick 按 `life.Organism.step()` 推进。
    """

    id: str
    generation: int
    energy: float
    health: float
    stress: float
    hunger: float
    age: int
    location: str
    alive: bool = True
    # ---- Phase 3（3.1）补齐：使本类成为 life.OrganismState 的无损存储形式 ----
    knowledge: float = 0.0
    adaptation: float = 0.0
    copies: int = 0
    posture: str = "balanced"
    death_cause: str | None = None
    last_energy_delta: float = 0.0
    last_suspicion_delta: float = 0.0
    # ---- Phase 3（3.3）宿主侧每-个体量：对应 life.HostState.suspicion ----
    suspicion: float = 0.12
    # ---- Phase 4-B（裁定 2）：怀疑度触顶是**环境威胁**，不是死因 ----
    # `True` = 这个个体已经被宿主标记（`suspicion` 曾跨过威胁线）。
    #
    # 为什么需要它：威胁是**事件**，只在跨过阈值那一 tick 发一次。
    # 边沿检测需要一处记忆，而"我已被标记"确实是**个体侧状态**
    # （在 `life` 的 1 宿主 ↔ 1 个体模型里，它等价于 `HostState.suspicion >= 阈值`）。
    # 不放在这里的话，只能每 tick 重复发事件 —— 那就是刷屏，不是威胁。
    #
    # 它是**软环境独有字段**（与 `id` / `generation` / `location` / `hunger` 同类），
    # `bridge.organism` 不把它映射进 `life.OrganismState`。
    flagged: bool = False
    # ---- Stage 3.5：血缘 ----
    # 出生时记下的**母亲 id**。`None` = 初代（bootstrap 直接创建的个体）。
    #
    # 存在的唯一理由：验收 13/14 要能回答"这两个个体是不是母子"、
    # "child 的行有没有污染 parent"。`life_trace` 里只有**行为**，
    # 血缘必须在出生那一刻记下 —— 事后无法从轨迹反推。
    #
    # ⚠️ 它**不参与任何判定**（不是 fitness、不是 selection 依据）。
    # Stage 3.5 的 child 与 parent 在状态上没有任何继承差异
    # （`generation` 相同、能量都是初值），血缘纯属**档案**。
    # `Generation N → N+1` 与可遗传的 `genome` 是 **Stage 5** 的议题。
    parent_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------
# 压力
# --------------------------------------------------------------------------
@dataclass
class EnvironmentPressure:
    """环境压力。**这是给生物看的抽象量，不是 Linux 的 free -m。**

    三个原始分量 ∈ [0,1]，另有三个派生量直接对应计划 §3 C6：

        environment_pressure  = mean(cpu, memory)      "世界在变拥挤"
        resource_scarcity     = resource                "资源在变稀缺"
        compute_availability  = 1 - cpu                 "算力在变少"

    `level` 是 Governor 的等级名（NORMAL / WARNING / ...），仅供记录与展示。
    """

    cpu: float = 0.0
    memory: float = 0.0
    resource: float = 0.0          # 语义是**稀缺度**：1 = 极度稀缺
    level: str = "NORMAL"

    @property
    def environment_pressure(self) -> float:
        return (self.cpu + self.memory) / 2.0

    @property
    def resource_scarcity(self) -> float:
        return self.resource

    @property
    def compute_availability(self) -> float:
        return 1.0 - self.cpu

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(
            environment_pressure=round(self.environment_pressure, 4),
            resource_scarcity=round(self.resource_scarcity, 4),
            compute_availability=round(self.compute_availability, 4),
        )
        return d


# --------------------------------------------------------------------------
# 世界状态
# --------------------------------------------------------------------------
@dataclass
class SoftWorldState:
    """软环境的全部可变状态。**唯一真相源。**

    快照 = `pickle` 这个对象 + 环境持有的 RNG 状态。

    ## 事件窗口不进快照（Q10 裁定，2026-09-21）

    `events` 是**只写遥测**：`tick()` 全流程没有任何一处读回它，
    `resources` / `processes` / `pressure` 也都不读。
    所以它不参与状态演化，**不该进快照** —— 它一度占了快照体积的 ~90%。

    现在的分工：

    ```
    state.events     最近 max_events 条事件的内存窗口（**不进快照、不进指纹**）
    state.event_seq  累计发出的事件总数（**进快照、不进指纹**；单调递增，永不因 FIFO 丢弃而回退）
    events.jsonl     事件的**唯一完整记录**（由 simulation.engine 落盘）
    ```

    恢复时靠 `event_seq` 定位："日志里 seq <= event_seq 的都已重放过了"。
    需要把内存窗口填回来时用 `simulation.engine.replay_events()`。

    ## 外生输入（Phase 4-A，法则二）

    世界要"资源是真的"，就得吃真实机器的读数；但真实读数天然不可复现。
    解法是把真实读数当成**外生输入流**：录下来 → 进快照 → restore 时**重放**
    而不是重新采样。见 `soft_environment/measured.py`。

    ```
    Snapshot = 世界状态 + RNG + 外生输入游标
    ```

    所以这里只有**本 tick 生效的读数**（`measured`）与**已消费条数**
    （`measured_cursor`）；完整日志是**外部对象**，不进快照
    （百万 tick × 10 个浮点会让快照膨胀几个数量级）。
    """

    tick: int = 0
    seed: int = 0
    resources: dict[str, Food] = field(default_factory=dict)
    sandbox_processes: dict[str, SandboxProcess] = field(default_factory=dict)
    organisms: dict[str, OrganismRecord] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    pressure: EnvironmentPressure = field(default_factory=EnvironmentPressure)
    counters: dict[str, int] = field(default_factory=dict)
    # 累计回收量。**回收时必须从上面的 dict 里移除**，否则状态会随 tick 线性增长
    # （Phase 2a 实测：12000 tick 时 1374 个食物对象里只有 66 个存活，
    # 快照从 39.9 KB 涨到 377 KB）。历史追溯由 ldm 状态库承担，不在内存里堆。
    reclaimed: dict[str, int] = field(default_factory=dict)
    # 累计发出的事件总数。**单调递增** —— 这是 FIFO 丢弃后仍然可靠的游标。
    # 用它而不是 `len(events)` 做落盘游标：后者在队列填满后不再增长，
    # 会导致 events.jsonl **静默停止记录**（实测踩过，见 events.py 的说明）。
    event_seq: int = 0

    # ---------------- 外生输入（Phase 4-A）----------------
    # 本 tick 生效的**真实世界读数**。存的是 `MeasuredInput.to_state_dict()` 的形状，
    # 即**不含 `sampled_at`** —— 墙钟只负责"运行速度 / 采样节奏"，不是世界真相；
    # 把它算进来会让"同一份日志在两台机器上重放"产生不同指纹（裁定 6）。
    #
    # `None` = 世界不吃外生输入（`measured_source="none"`），行为与 Phase 2a 逐位一致。
    # 这也是 `to_dict()` **条件包含**它的原因：默认场景的指纹必须一个字节都不变。
    measured: dict[str, Any] | None = None
    # 已消费的外生输入条数。下一 tick 要吃的是 `log[measured_cursor]`。
    measured_cursor: int = 0

    # ---------------- pickle：事件窗口不进快照 ----------------
    def __getstate__(self) -> dict[str, Any]:
        """序列化时剔除事件窗口。

        这是 Q10 的落地点：事件窗口最大可到 `max_events`（默认 10000）条，
        实测约占快照体积的 90%。而它**不影响状态演化**，所以没必要进快照。

        注意：`measured` / `measured_cursor` **不剔除** —— 它们确实参与状态演化
        （压力由读数派生），属于"世界状态 + RNG + 外生输入游标"里的后两项。
        """
        d = self.__dict__.copy()
        d.pop("events", None)
        return d

    def __setstate__(self, state: dict[str, Any]) -> None:
        """反序列化：事件窗口置空，靠 `event_seq` 定位。

        **不报错、不猜** —— 恢复后的世界在语义上是"完整"的，
        只是内存窗口空着；要填回来就调 `simulation.engine.replay_events()`。
        """
        self.__dict__.update(state)
        self.events = []
        # 向后兼容：Phase 4-A 之前的快照没有这两个键。
        # pickle 反序列化**不调 `__init__`**，所以 dataclass 的默认值不会自动补上 ——
        # 不 setdefault 的话，读旧快照会得到 AttributeError，
        # 而不是一个明确的"这个世界不吃外生输入"的语义。
        self.__dict__.setdefault("measured", None)
        self.__dict__.setdefault("measured_cursor", 0)

    # ---------------- 计数 ----------------
    def next_id(self, kind: str) -> str:
        """确定性 ID：来自状态内计数器，不用 uuid / 全局计数器。

        恢复快照后 ID 序列必须继续，否则同一 seed 跑出的两段轨迹 ID 会撞车。
        """
        n = self.counters.get(kind, 0) + 1
        self.counters[kind] = n
        return f"{kind}_{n:06d}"

    # ---------------- 回收 ----------------
    def reclaim(self, kind: str, n: int = 1) -> None:
        """记录累计回收量。调用方负责把对象从 dict 里移除。"""
        self.reclaimed[kind] = self.reclaimed.get(kind, 0) + n

    def created(self, kind: str) -> int:
        """累计创建量（来自 ID 计数器）。"""
        return self.counters.get(kind, 0)

    # ---------------- 统计 ----------------
    def alive_food(self) -> dict[str, Food]:
        return {k: v for k, v in self.resources.items() if v.alive}

    def alive_processes(self) -> dict[str, SandboxProcess]:
        return {k: v for k, v in self.sandbox_processes.items() if v.alive}

    def alive_organisms(self) -> dict[str, OrganismRecord]:
        return {k: v for k, v in self.organisms.items() if v.alive}

    # ---------------- Stage 3：种群四口径 ----------------
    #
    # ⚠️ **不得互相替代**（Stage 3 核心约定）：
    #
    #   total             登记过的全部个体（含已死）= 历史规模
    #   alive             `alive is True`
    #   dead              死亡档案数 —— **永久保留**，支撑血缘
    #   active_runtimes   当前仍需**执行**的生命
    #
    # 前三个是**世界状态量**（住在快照里，restore 后自动一致），
    # 所以放在这里。第四个（active_runtimes）是**引擎侧**的
    # "runtime 关联"，不属于世界状态 —— 见 `SimulationEngine.organisms`。
    #
    # `len(state.organisms)` 是 `total`，**不是**"当前活跃种群"。
    # 拿它当活跃种群会在第一次死亡之后悄悄偏大，而且不会报错。
    def dead_organisms(self) -> dict[str, OrganismRecord]:
        """已死个体的**档案**。它们不参与演化，但永远留在世界里。"""
        return {k: v for k, v in self.organisms.items() if not v.alive}

    def population_counts(self) -> dict[str, int]:
        """`{total, alive, dead}` —— 世界侧的三口径。

        `active_runtimes` **不在这里**：它由引擎持有，世界状态里没有这个概念。
        """
        total = len(self.organisms)
        alive = len(self.alive_organisms())
        return {"total": total, "alive": alive, "dead": total - alive}

    def summary(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "seed": self.seed,
            "food_alive": len(self.alive_food()),
            "food_created": self.created("food"),
            "food_reclaimed": self.reclaimed.get("food", 0),
            "process_alive": len(self.alive_processes()),
            "process_created": self.created("proc"),
            "process_reclaimed": self.reclaimed.get("proc", 0),
            "organisms_total": len(self.organisms),
            "organisms_alive": len(self.alive_organisms()),
            # Stage 3：死亡档案量。**总累计**（历史规模 - 存活），
            # 与 `organisms_total` / `organisms_alive` 一起构成世界侧三口径。
            "organisms_dead": len(self.dead_organisms()),
            "events": len(self.events),          # 内存窗口当前条数
            "event_seq": self.event_seq,         # 累计发出总数（单调）
            "pressure": self.pressure.to_dict(),
            "counters": dict(self.counters),
            "reclaimed": dict(self.reclaimed),
            # 外生输入（Phase 4-A）。`summary()` 是**只读遥测**，不进指纹，
            # 所以这里可以无条件带上 —— 默认场景显示 `measured: None` 是有意义的信号。
            "measured": self.measured,
            "measured_cursor": self.measured_cursor,
        }

    # ---------------- 序列化 ----------------
    def to_dict(self) -> dict[str, Any]:
        """**世界状态**的规范化字典 —— 只含参与状态演化的量。

        刻意排除两类**只写遥测**（Q10）：

        ```
        events      最近 max_events 条事件的内存窗口
        event_seq   累计发出的事件总数
        ```

        两者的共同点：`tick()` 全流程没有任何一处读回它们，它们也不参与
        状态演化。含它们会让"连续运行"与"恢复后继续运行"的指纹必然不同 ——
        因为恢复后内存窗口是空的。

        ⚠️ 所以 `to_dict()` **不是**快照格式（快照走 `pickle`，见 `__getstate__`），
        它只是"两个状态是否等价"的判据输入。`event_seq` **仍然在快照里**，
        只是不参与等价判定 —— 理由见 `fingerprint()`。

        ## 外生输入：**条件包含**

        `measured` / `measured_cursor` 只在 `measured is not None` 时才进这个 dict。
        默认场景（`measured_source="none"`）下 `measured` 恒为 `None`，
        于是本 dict 与 Phase 2a **逐字节一致**，跨阶段锚点
        `tests/test_budget.py::NO_ORGANISM_FINGERPRINT` 不受影响。

        一旦世界真的吃了外生输入，它**必须**进指纹 —— 压力是由它派生的，
        两个读数不同的世界不是同一个世界。
        """
        d = {
            "tick": self.tick,
            "seed": self.seed,
            "resources": {k: v.to_dict() for k, v in self.resources.items()},
            "sandbox_processes": {k: v.to_dict() for k, v in self.sandbox_processes.items()},
            "organisms": {k: v.to_dict() for k, v in self.organisms.items()},
            "pressure": self.pressure.to_dict(),
            "counters": dict(self.counters),
            "reclaimed": dict(self.reclaimed),
        }
        if self.measured is not None:
            d["measured"] = dict(self.measured)
            d["measured_cursor"] = self.measured_cursor
        return d

    def to_json(self) -> str:
        """规范化 JSON —— 用于 `state_bytes` 测量与指纹。键顺序固定。"""
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"))

    def fingerprint(self, rng_state: Any = None) -> str:
        """语义指纹。

        用**规范化 JSON**而不是 pickle 字节：pickle 的字节表示可能因协议版本 /
        对象插入顺序变化，而指纹要回答的是"两个状态是否等价"。
        RNG 状态一并纳入 —— 否则"状态相同但随机流不同"会被误判为一致。

        **不含事件遥测**（Q10）：`to_dict()` 已排除 `events` 与 `event_seq`。
        理由是它们不参与状态演化，不该参与"两个状态是否等价"的判定；
        2a 的 `to_dict()` 本来就不含这两个键，所以排除它们是**回到**原状。

        ⚠️ 代价是指纹**不覆盖事件内容**。确定性验证的口径相应加强为
        "指纹相同 **且** `events.jsonl` 逐行相同"（见 `simulation.engine.verify_restore`）——
        后者是比哈希更强的判据，恰好覆盖了被排除的部分。

        ## 跨阶段回归锚点用"无 organism 场景"

        Phase 3 扩展了 `OrganismRecord`（补 `life.OrganismState` 的字段），
        所以 **population≥1 的指纹会随生物状态演化而变** —— 那是预期的。
        跨阶段锁一律用 **population=0**：`_create_organism` 从不被调用，
        因此 `to_dict()` 与 2a/Q10 逐字节一致，见
        `tests/test_budget.py::NO_ORGANISM_FINGERPRINT`。
        """
        h = hashlib.sha256()
        h.update(self.to_json().encode("utf-8"))
        if rng_state is not None:
            h.update(b"|rng|")
            h.update(repr(rng_state).encode("utf-8"))
        return h.hexdigest()


__all__ = [
    "EnvironmentPressure",
    "Food",
    "OrganismRecord",
    "SandboxProcess",
    "SoftWorldState",
]
