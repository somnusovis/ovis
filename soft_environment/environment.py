"""SoftEnvironment —— 软环境最小可运行骨架（Phase 2a）。

## 做什么

```
启动 → 生成 Food / SandboxProcess → tick 推进 → 压力更新 → 事件记录 → snapshot / restore
```

## 不做什么（Phase 2a 明确排除）

```
繁殖 / 进化 / 学习
真实 CPU → 虚拟进程映射
复杂食物生态（营养类型、腐败曲线、空间距离）
root 能力
生物行为决策（个体只是状态占位，见 state.OrganismRecord）
```

## 确定性（Phase 2a 的核心验收项）

`restore(seed=X, state=S)` 之后继续跑，结果必须与"直接连续运行"**逐位一致**。
这条不是锦上添花 —— 后面的学习 / hard example / 进化 / 行为回放**全部依赖它**。

保证手段：

1. 全部可变状态集中在 `SoftWorldState`（单一真相源）；
2. 全部随机数来自**环境持有的单个 `random.Random`**，快照连 RNG state 一起存；
3. tick 内部步骤顺序**固定**（见 `tick()` docstring）；
4. ID 来自状态内计数器，不用 uuid / 全局计数器；
5. 遍历用 dict（插入序），不用 set。

## 外生输入（Phase 4-A，法则二）

世界要吃真实机器的读数，但真实读数不可复现。解法是把读数当**外生输入流**：

```
Snapshot = 世界状态 + RNG + 外生输入游标
```

**不是** `Snapshot = 试图冻结整个 Linux`。日志本身是**外部对象**（不进快照），
快照只带"已消费前缀"的 sha256 摘要，`restore` 时校验传入的日志确实是当初那一份。
"""

from __future__ import annotations

import pickle
import random
from dataclasses import dataclass
from typing import Any

from soft_environment import events as ev
from soft_environment import pressure as pr
from soft_environment import processes as proc_mod
from soft_environment import resources as res_mod
from soft_environment.config import (
    DEFAULT_ORGANISM_RISK_START,
    PRESS_GOVERNOR,
    PRESS_MEASURED,
    SoftEnvConfig,
)
from soft_environment.measured import (
    MeasuredInput,
    MeasuredInputLog,
    make_measured_source,
)
from soft_environment.state import (
    EnvironmentPressure,
    OrganismRecord,
    SoftWorldState,
)

SNAPSHOT_VERSION = 1


@dataclass
class SoftEnvironment:
    """软环境。构造即启动；`tick()` 推进一帧。"""

    cfg: SoftEnvConfig
    state: SoftWorldState
    _rng: random.Random
    # 外生输入源：`MeasuredInputRecorder` / `MeasuredInputReplay` / `None`。
    # 用 `Any` 而不是联合类型，是为了让本模块**不依赖** measured 的具体类 ——
    # 只有 `make_measured_source()` 知道该造哪个。
    _measured: Any = None

    # ---------------- 构造 ----------------
    @classmethod
    def start(cls, cfg: SoftEnvConfig | None = None,
              measured_log: MeasuredInputLog | None = None) -> "SoftEnvironment":
        """从零启动一个新世界。

        `measured_log` 只在 `measured_source="replay"` 时必需（回放不能凭空产生
        外生输入）；`record` 模式下传入则**追加**到这份日志上。
        """
        cfg = cfg or SoftEnvConfig()
        if cfg.pressure.mode == PRESS_GOVERNOR:
            # 见 `pressure.GovernorPressureSource` 的说明：这条路**从未接线**，
            # 而且**不该**接线 —— `resources.pressure_multiplier` 会用 `pressure.cpu`
            # 闸住生成率，所以实时未记录的读数会让世界行为随开发机负载波动。
            # `measured` 模式正是它的可复现版本（读数录进快照，可回放）。
            raise NotImplementedError(
                "pressure.mode='governor' 未接线（历史遗留）。"
                "要读真实机器请用 measured_source='record' + pressure.mode='measured' —— "
                "同样是真读数，但录进快照、可逐位回放。")
        rng = random.Random(cfg.seed)
        state = SoftWorldState(seed=cfg.seed)
        env = cls(cfg=cfg, state=state, _rng=rng,
                  _measured=make_measured_source(cfg, log=measured_log))
        env._bootstrap()
        return env

    @classmethod
    def restore(cls, blob: bytes, cfg: SoftEnvConfig | None = None,
                measured_log: MeasuredInputLog | None = None) -> "SoftEnvironment":
        """从快照恢复。cfg 若给则覆盖快照里的配置（用于只改展示参数）。

        ## 外生输入日志必须由调用方传回来

        日志**不在快照里**（`Snapshot = 世界状态 + RNG + 外生输入游标`），
        所以 measured 模式下 `restore` 必须拿到当初那份日志：

        - 快照里存了"已消费前缀"的 sha256 摘要 → 拿错日志会**响亮地报错**，
          而不是静默跑出另一条轨迹；
        - `replay` 模式不给日志 → `ValueError`（绝不静默退回 none）。
        """
        payload = pickle.loads(blob)
        if payload.get("version") != SNAPSHOT_VERSION:
            raise ValueError(
                f"快照版本不匹配: {payload.get('version')} != {SNAPSHOT_VERSION}"
            )
        cfg = cfg or payload["cfg"]
        rng = random.Random()
        rng.setstate(payload["rng_state"])

        _verify_measured_digest(payload.get("measured_digest"),
                                payload["state"].measured_cursor,
                                measured_log)

        return cls(cfg=cfg, state=payload["state"], _rng=rng,
                   _measured=make_measured_source(cfg, log=measured_log))

    def _bootstrap(self) -> None:
        """初始填充：食物 → 进程 → 个体。顺序固定，RNG 消耗可复现。

        ⚠️ 初始压力**一律用 `compute_simulated`**，即使 `pressure.mode="measured"`。
        理由：tick 0 是世界的**初始条件**，不是一次观测 —— 那时还没有外生输入读数
        （读数是 `tick()` 里按 tick 索引消费的）。而且这样 bootstrap 的 RNG 消耗
        在三种 mode 下**完全相同**，跨 mode 比较"第 0 帧"才有意义。
        第一个 tick 起，压力就由 mode 决定。
        """
        self.state.pressure = pr.compute_simulated(self.state, self._rng, self.cfg)
        for _ in range(self.cfg.initial_food):
            res_mod.try_spawn(self.state, self._rng, self.cfg)
        for _ in range(self.cfg.initial_processes):
            proc_mod.try_spawn(self.state, self._rng, self.cfg)
        for _ in range(self.cfg.population):
            self._create_organism()

    def _create_organism(self, *, parent_id: str | None = None,
                         generation: int = 0,
                         location: str | None = None) -> OrganismRecord:
        """创建一个**状态占位**个体。没有行为、没有 brain。

        字段口径来自计划 §8.1 的最小状态集；`hunger` 是派生量
        （`1 - energy/max`），这里存下来只是为了占位测量，Phase 3 会改成派生属性。

        `stress` = **生命域的初始暴露度**（`DEFAULT_ORGANISM_RISK_START`，镜像
        `life.OrganismConfig.risk_start`），与同处的 `energy=62.0` / `health=100.0`
        一样属于"照抄 life 初值"。**不要**再填 `pressure.environment_pressure` ——
        那是世界量，会让 `risk_start` 成死参数、且没有增长通道
        （理由全文见 `soft_environment/config.py` 里该常量的注释）。

        ## Stage 3.5：三个可选参数（**纯加法，默认零影响**）

        | 参数 | bootstrap 用 | 繁殖用 |
        |---|---|---|
        | `parent_id` | `None`（初代） | 母亲 id |
        | `generation` | `0` | `parent.generation`（**同代**，Stage 5 才 +1） |
        | `location` | `None` → 消耗 RNG 选一个 | parent 所在区（**不消耗 RNG**） |

        ⚠️ **`location=None` 才会消耗 RNG**（`randrange`）。
        繁殖路径必须显式传 `location`，否则每生一个孩子就多吃一个随机数 →
        "开不开繁殖"会改变世界的食物/进程随机流 → Stage 1/2 的确定性锚点全废。
        这条纪律由 `test_lifecycle.py::TestReproductionDeterminism` 锁住。

        ⚠️ 本方法**只写世界状态**。它不建 runtime、不挂 policy、不碰 Brain ——
        那是 `simulation` 侧的职责（架构铁律：Environment 不直接创建"智能 child"）。
        """
        st = self.state
        energy = 62.0
        if location is None:
            location = self.cfg.location_at(
                self._rng.randrange(len(self.cfg.locations)))
        org = OrganismRecord(
            id=st.next_id("org"),
            generation=generation,
            energy=energy,
            health=100.0,
            stress=DEFAULT_ORGANISM_RISK_START,
            hunger=round(1.0 - energy / 100.0, 4),
            age=0,
            location=location,
            parent_id=parent_id,
        )
        st.organisms[org.id] = org
        return org

    def create_child(self, *, parent_id: str, generation: int,
                     location: str) -> OrganismRecord:
        """**繁殖的落账原语**（Stage 3.5）—— 纯数据，**不消耗 RNG**。

        与 `_create_organism()` 的区别就是它**强制**要求 `location`，
        从签名上堵死"繁殖路径漏传位置 → 静默吃随机数"这条错。

        ## 为什么不是一个 `reproduce()` 方法

        "谁有资格生"是**规则**（`simulation.lifecycle`），"生下来是什么状态"
        是**世界**（这里）。把规则塞进软环境会让 `soft_environment` 依赖
        `ReproductionConfig` 的语义 —— 而软环境的职责是"世界如何变化"，
        不是"生命的繁殖条件是什么"。

        分开之后，`SoftEnvironment` 依然可以被 `simulation.cli verify`
        （纯软环境路径）单独使用，不需要知道繁殖规则存在。
        """
        if location not in self.cfg.locations:
            raise ValueError(
                f"child 位置 {location!r} 不在世界分区里：{self.cfg.locations}")
        rec = self._create_organism(
            parent_id=parent_id, generation=generation, location=location)
        return rec

    # ---------------- 推进 ----------------
    def tick(self) -> dict[str, Any]:
        """推进一帧。**步骤顺序固定，不得重排**（重排会改变 RNG 消耗序列）。

        ```
        1.   tick += 1
        1.5  消费外生输入读数（Phase 4-A；只在 measured 模式下有）
        2.   食物到期回收          → FOOD_EXPIRED
        3.   进程到期回收          → PROCESS_KILLED
        4.   重算压力（simulated 消耗 RNG / measured 不消耗）
        5.   压力事件              → CPU_PRESSURE_RISE / CPU_PRESSURE_DROP
        6.   生成食物（消耗 RNG）  → FOOD_SPAWNED
        7.   生成进程（消耗 RNG）  → PROCESS_CREATED
        8.   资源短缺事件          → RESOURCE_SHORTAGE
        9.   个体老化 —— **已移除**，见下方长注释
        ```
        """
        st = self.state
        st.tick += 1

        # 1.5 外生输入（Phase 4-A，法则二）
        #
        # **位置是契约，不得挪动**：
        #   - 在 `tick += 1` 之后 —— 日志按 tick 索引，读数必须带本 tick 号；
        #   - 在算压力之前     —— 本 tick 的压力要吃本 tick 的读数。
        #
        # 只写 `st.measured` / `st.measured_cursor`，**不消耗 RNG** ——
        # 这正是"回放逐位一致"的来源：同样的日志 ⇒ 同样的读数 ⇒ 同样的压力。
        if self._measured is not None:
            m = self._measured.next(st.tick, st.measured_cursor)
            st.measured = m.to_state_dict()
            st.measured_cursor += 1

        spawned: dict[str, int] = {"food": 0, "process": 0, "rejected": 0}

        # 2. 食物到期
        for fid in res_mod.expire(st):
            ev.append_event(st, ev.make_event(st.tick, "FOOD_EXPIRED", food_id=fid),
                            self.cfg.max_events)

        # 3. 进程到期
        for pid in proc_mod.expire(st):
            ev.append_event(st, ev.make_event(st.tick, "PROCESS_KILLED", process_id=pid),
                            self.cfg.max_events)

        # 4. 压力
        #
        # 两条路**消耗 RNG 的方式不同**（simulated 消耗 2 次 uniform，measured 0 次），
        # 所以 mode 是世界的构造参数、不是运行期开关 —— 中途切换会破坏确定性恢复。
        prev_cpu = st.pressure.cpu
        if self.cfg.pressure.mode == PRESS_MEASURED:
            if st.measured is None:
                # `SoftEnvConfig.__post_init__` 已经拒绝过 "measured + none" 这个组合，
                # 能走到这里只可能是"旧快照 + 新配置"之类的错配。
                # 静默退回 simulated 会让一次"真实读数实验"悄悄变成模拟实验 —— 宁可停。
                raise RuntimeError(
                    "pressure.mode='measured' 但本 tick 没有外生输入读数："
                    "measured_source 必须同时是 'record' 或 'replay'")
            st.pressure = pr.compute_from_measured(st.measured, self.cfg)
        else:
            st.pressure = pr.compute_simulated(st, self._rng, self.cfg)

        # 5. 压力事件
        delta = st.pressure.cpu - prev_cpu
        if abs(delta) >= self.cfg.pressure.cpu_event_delta:
            kind = "CPU_PRESSURE_RISE" if delta > 0 else "CPU_PRESSURE_DROP"
            ev.append_event(st, ev.make_event(
                st.tick, kind, cpu=st.pressure.cpu, delta=round(delta, 4)),
                self.cfg.max_events)

        # 6. 生成食物
        if st.tick % self.cfg.spawn.food_spawn_interval == 0:
            for _ in range(res_mod.spawn_count(st, self._rng, self.cfg)):
                food = res_mod.try_spawn(st, self._rng, self.cfg)
                if food is None:
                    spawned["rejected"] += 1          # 达到上限：reject，不重试
                else:
                    spawned["food"] += 1
                    ev.append_event(st, ev.make_event(
                        st.tick, "FOOD_SPAWNED", food_id=food.id,
                        location=food.location, energy=food.energy),
                        self.cfg.max_events)

        # 7. 生成进程
        if st.tick % self.cfg.spawn.proc_spawn_interval == 0:
            for _ in range(proc_mod.spawn_count(st, self._rng, self.cfg)):
                proc = proc_mod.try_spawn(st, self._rng, self.cfg)
                if proc is None:
                    spawned["rejected"] += 1
                else:
                    spawned["process"] += 1
                    ev.append_event(st, ev.make_event(
                        st.tick, "PROCESS_CREATED", process_id=proc.id,
                        location=proc.location, cpu_cost=proc.cpu_cost),
                        self.cfg.max_events)

        # 8. 资源短缺
        abundance = res_mod.food_abundance(st, self.cfg)
        if abundance < self.cfg.spawn.abundance_low:
            ev.append_event(st, ev.make_event(
                st.tick, "RESOURCE_SHORTAGE", abundance=round(abundance, 4)),
                self.cfg.max_events)

        # 9. 个体老化 —— **Phase 3.4 起已从这里移除**
        #
        # 这里曾是 Phase 2a 的占位，原文注释："个体老化（Phase 2a 只有这一条'行为'）"。
        # 那时没有生物生命周期，`age` 只能由世界推进。
        #
        # Phase 3.4 之后 `age` 有了**权威写入者**：`life.Organism.step()` 里的
        # `st.age += 1`，由 `bridge.actions._apply_life_step()` 每 tick 调用一次。
        # 而 `OrganismRecord.age` 只是 `life.OrganismState.age` 的存储形式（3.1 定案）。
        #
        # 保留上面那三行会让 `age` 有**两个写入者** → 每 tick 翻倍
        # （实测：跑 1000 tick 后 age == 2000）。任何基于 age 的机制
        # （寿命、世代、老化曲线）都会偏 2×，而且偏得静默。
        #
        # `soft_environment` 不得 import `life`（依赖铁律，有子进程测试锁着），
        # 所以老化只能由 bridge 侧驱动 —— 世界的职责到"提供环境"为止。
        # 不变量由 `bridge/tests/test_loop.py::test_age_advances_exactly_once_per_tick` 锁住。
        #
        # ⚠️ 后果（已知且已接受）：只跑 `env.run(N)` 而不挂 Runtime 时，
        # 个体的 `age` 不再增长。这正是 Phase 2a 结束的标志 ——
        # "没有 brain、没有行为"的世界不再自行编造生物的时间。

        return {"tick": st.tick, **spawned,
                "food_alive": len(st.alive_food()),
                "process_alive": len(st.alive_processes()),
                "pressure": st.pressure.level}

    def run(self, ticks: int, on_tick: Any = None) -> dict[str, Any]:
        """连续跑 N 帧。`on_tick(env, info)` 可选，用于采样。"""
        for _ in range(ticks):
            info = self.tick()
            if on_tick is not None:
                on_tick(self, info)
        return self.summary()

    # ---------------- 快照 ----------------
    def snapshot(self) -> bytes:
        """全量快照。含 RNG 状态 —— 少了它就不可复现。

        ## 外生输入：只带游标 + 摘要，**不带日志**

        `Snapshot = 世界状态 + RNG + 外生输入游标`。日志是外部对象，
        进来会让快照膨胀几个数量级（百万 tick × 10 个浮点），而它**本来就不变**。
        为了让 `restore` 能确认"传回来的确实是当初那一份日志"，
        这里额外存一段 **已消费前缀的 sha256**（64 字节，可忽略不计）。

        旧快照没有这个键 → `restore` 里 `.get()` 得到 `None` → 跳过校验。
        所以 **`SNAPSHOT_VERSION` 不用升**：这是纯加法，且向后兼容。
        """
        payload: dict[str, Any] = {
            "version": SNAPSHOT_VERSION,
            "cfg": self.cfg,
            "state": self.state,
            "rng_state": self._rng.getstate(),
        }
        log = self.measured_log
        if log is not None:
            payload["measured_digest"] = log.digest(self.state.measured_cursor)
        return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)

    def fingerprint(self) -> str:
        return self.state.fingerprint(self._rng.getstate())

    # ---------------- 查询 ----------------
    def summary(self) -> dict[str, Any]:
        s = self.state.summary()
        s["fingerprint"] = self.fingerprint()[:16]
        return s

    @property
    def pressure(self) -> EnvironmentPressure:
        return self.state.pressure

    # ---------------- 外生输入（Phase 4-A）----------------
    @property
    def measured_log(self) -> MeasuredInputLog | None:
        """外生输入日志。**只有 `record` 模式有**（replay 的日志是调用方给的）。

        record 跑完之后 `env.measured_log.to_jsonl(path)` 就是可以搬走的
        "外生输入台账" —— 搬到任何机器上都能用 `replay` 复现这一整段。
        """
        return getattr(self._measured, "log", None)

    @property
    def measured(self) -> MeasuredInput | None:
        """本 tick 生效的读数（`MeasuredInput`），没吃外生输入时为 `None`。

        `sampled_at` 恒为 0.0 —— 它不进世界状态（墙钟不是世界真相，裁定 6）。
        需要原始墙钟请查日志文件。
        """
        if self.state.measured is None:
            return None
        return MeasuredInput.from_dict(self.state.measured)

    def entity_count(self) -> int:
        """将要暴露给 `ldm.world` 的 Entity 数量（不实际构造）。"""
        return (len(self.state.alive_food())
                + len(self.state.alive_processes())
                + len(self.state.alive_organisms()))


def _verify_measured_digest(expected: str | None, cursor: int,
                            log: MeasuredInputLog | None) -> None:
    """校验传回来的外生输入日志确实是快照当初录的那一份。

    拿错日志**不会报错**，只会跑出另一条看起来正常的轨迹 ——
    正是这类"不会报错的错"要在这一层消灭掉。
    """
    if expected is None:
        return                       # 旧快照 / none 模式：没有摘要可比
    if log is None:
        raise ValueError(
            "快照是在外生输入模式下存的，restore 必须传 measured_log —— "
            "日志不进快照（Snapshot = 世界状态 + RNG + 外生输入游标）")
    actual = log.digest(cursor)
    if actual != expected:
        raise ValueError(
            f"外生输入日志与快照不匹配：快照记录的前 {cursor} 条摘要 {expected[:12]}…，"
            f"传入日志给出 {actual[:12]}…。"
            "拿错日志会静默产生另一条轨迹，所以这里必须报错。")


__all__ = ["SNAPSHOT_VERSION", "SoftEnvironment"]
