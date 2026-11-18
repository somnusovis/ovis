"""SimulationEngine —— 跑软环境、写台账、验证确定性恢复。

## 产出文件（`<out_dir>/`）

```
events.jsonl       环境事件，一条一行
population.jsonl   每 tick 一条种群/资源汇总
metrics.jsonl      每 tick 一条压力与规模指标（对应计划 C7 的资源台账）
life_trace.jsonl   每 tick × 每个体一条（含完整行为链，见下）
snapshot/          周期快照
```

Phase 2a 的 `life_trace` 只有状态、没有决策 —— 个体是占位记录。
**Phase 3.5 起，挂上 `OrganismRuntime` 后每行带完整行为链**：
`observation` / `decision` / `validation` / `executed_action` /
`observation_result` / `energy_before` / `energy_after` / `health_before` /
`health_after` / `action_cost` / `brain_cost` / `state_delta`。

**没有挂 runtime 时，行与 Phase 2a 逐字节相同**（只是"世界里有生物"这个事实，
不是"生物做了什么"）。所以这个扩展对既有实验是零影响。

## 三个日志的职责边界（**不得合并**）

```
life_trace.jsonl   生物行为历史
events.jsonl       世界事件历史
snapshot/          可恢复状态
```

`life_trace` 不进快照、不进指纹、不参与 `tick()` —— 它是**只写遥测**。
所以 `trajectory_every` 降采样它**不会改变世界**：生物每 tick 照样走一步
（`_drive_organisms` 在 `_record` 之前、且不受降采样影响），
降采样只决定"记不记这一行"。

## 确定性恢复验证（Phase 2a 的核心验收）

`verify_restore()` 做三件事：

```
A: 连续跑 N tick                    → fingerprint_A
B: 跑 N/2 → 存快照 → 恢复 → 跑完 N/2 → fingerprint_B
比较 A == B
```

这条不通过，后面的学习 / hard example / 进化 / 行为回放全部无从谈起 ——
因为它们都建立在"同一状态 + 同一随机流 ⇒ 同一未来"之上。
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from bridge import metabolism as mb
from simulation.clock import TickClock
from simulation.snapshot import SnapshotStore
from soft_environment.config import SoftEnvConfig
from soft_environment.environment import SoftEnvironment
from soft_environment.events import append_event, make_event
from soft_environment.measured import MEASURED_RECORD, MEASURED_REPLAY, MeasuredInputLog


@dataclass
class EngineConfig:
    out_dir: Path = Path("runs/experiments/e000")
    snapshot_every: int = 0          # 0 = 不快照
    max_snapshots: int = 20
    write_events: bool = True
    write_population: bool = True
    write_metrics: bool = True
    write_trajectory: bool = True
    flush_every: int = 200           # 每 N tick flush 一次，兼顾 IO 与安全
    # Stage 1：**正式实验的持久性档位**。
    # `durable=False`（默认）→ 沿用 2a 时代行为，`flush_every` 控制缓冲，
    #                        产物逐字节不变（老实验/老测试不受影响）。
    # `durable=True`          → 每条 JSONL 行 `write → flush → fsync`，
    #                        进程异常退出也不会丢已提交事件。**正式实验与
    #                        restore 正确性验收必须用这一档。**
    durable: bool = False
    # Stage 2：**批量 Brain 决策**（基础设施，非正式实验路径）。
    #
    # ## ★ Stage 4.0 Ruling（用户 2026-09-25）：**implementation capability switch**
    #
    # ⚠️ 名字保留（现在改名只会制造接口兼容问题），但语义已明确：
    #
    # ```
    # batch_brain = implementation capability switch
    # ≠
    # batch_brain = scientific experiment factor
    # ```
    #
    # ★ **实验语义由 manifest 承担，不由变量名承担**：
    #   `observation_semantics` / `execution_mode`（`simulation/persistence.py`）。
    #   Stage 4.0 冻结的是 **tick observation semantics**，不是变量名字。
    #
    # - Stage 2 正式实验继续：`batch_brain = false`
    # - Stage 4 才定义它代表：`serial implementation` vs `batch implementation`
    #
    # ## 为什么语义变了
    #
    # Stage 2 实测过两条路径的 observation boundary **不同**：
    #
    # ```
    # 旧 serial（交错）：A.observe → A.commit → B.observe
    #                     B 看得到 A 吃完后的世界
    # batch            ：A.observe ┐
    #                     B.observe ┴→ decide → A.commit → B.commit
    #                     B 看的是同一份 World(T)
    # ```
    #
    # 实测（seed=11, tick 7）：同 zone 抢食时 serial 下 `org_000002/3/4`
    # 分别看到 15/14/13 个食物，batch 下三者都看到 16。
    #
    # Stage 4.0 契约（`runs/stage4.0-shared-brain-contract.md`）裁定
    # **`World(T)` 同步观察是唯一正确语义**，并让 serial 向 batch 对齐
    # （`_drive_organisms_serial` 已改为两阶段实现）。
    # 于是两值现在**产出同一个 `World(T+1)`** —— 不等价 = bug。
    #
    # ★ **任何用 `batch_brain` 作为自变量做消融的旧实验，结论都要重新审视。**
    #
    # 语义本身记在 manifest 的 `execution_mode` / `observation_semantics`
    # （`simulation/persistence.py`），**不靠默认值推断**。
    batch_brain: bool = False
    # Q9 裁定（§17.3）：trajectory **默认降采样**，完整轨迹按需开启。
    # 这里默认 1 是刻意的：**引擎自身的契约不变**（每 tick 都写），
    # 降采样由 Runtime / 实验配置层决定（`configs/environments/*.yaml`
    # 默认给 10）。这样单元测试的确定性不被静默改变，
    # 而真实实验默认就是降采样的。
    trajectory_every: int = 1

    def __post_init__(self) -> None:
        self.out_dir = Path(self.out_dir)
        if self.trajectory_every < 1:
            raise ValueError(f"trajectory_every 必须 >= 1，收到 {self.trajectory_every}")


def _jline(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"


class SimulationEngine:
    """把一个 `SoftEnvironment` 跑起来并记账。"""

    def __init__(self, env: SoftEnvironment, cfg: EngineConfig | None = None):
        self.env = env
        self.cfg = cfg or EngineConfig()
        self.clock = TickClock(start_tick=env.state.tick)
        self.snapshots = SnapshotStore(self.cfg.out_dir,
                                       max_snapshots=self.cfg.max_snapshots)
        self.cfg.out_dir.mkdir(parents=True, exist_ok=True)

        self._fh: dict[str, Any] = {}
        for name, enabled in (
            ("events", self.cfg.write_events),
            ("population", self.cfg.write_population),
            ("metrics", self.cfg.write_metrics),
            ("life_trace", self.cfg.write_trajectory),
        ):
            if enabled:
                self._fh[name] = (self.cfg.out_dir / f"{name}.jsonl").open(
                    "a", encoding="utf-8")
        self._since_flush = 0
        # Phase 3.5：挂上来的生物 runtime（鸭子类型，见 `attach_organism`）。
        # 默认空 → 纯世界场景，与 Phase 2a 逐字节一致。
        #
        # ⚠️ Stage 3 起：这是**当前仍要被驱动的 runtime 集合**，
        # 不是"世界里所有生物的 runtime"。个体死亡后由 `_prune_dead_runtimes()`
        # 从这里摘除（见 `_active_organism_ids` 与 Stage 3 的 death ownership 裁定）。
        self._organisms: list[Any] = []
        # Stage 3：每 tick 真正被驱动过的 organism_id（稳定序，去重）。
        # 本 tick 死亡（"终态那一步"）的那个个体**在集合里** —— 因为它确实被执行了；
        # 下个 tick 起它既不在 `_organisms` 里，也不在这里。
        # **只做诊断/测试观测用，不进指纹、不进台账。**
        self._driven_last_tick: list[str] = []
        # Stage 3：累计摘除的 runtime 数（诊断；生物档案仍在 WorldState 里）。
        self._detached_count: int = 0
        # Stage 3 裁剪：要不要驱动**已经死掉的记录**。
        #
        # 生产语义 = `False`（与 Stage 1/2 的观测结果完全一致：死生物从不下一次 action）。
        # 设为 `True` 只用于**观测既有的 dead-skip 去重契约**
        # （`bridge.tests.test_loop` 直接构造 runtime 测它，那不受引擎裁剪影响；
        #   但引擎侧的观察口需要有办法保留旧行为）。
        # 默认 False 是刻意的：**"已经死了"不等于"还需要驱动"**。
        self.drive_dead_records: bool = False
        # Stage 3.5：生命周期协调器（**懒构造**）。
        #
        # 懒构造的理由：`simulation/lifecycle.py` 会 import `simulation.lifecycle`
        # 里的 `ReproductionConfig`，而 `simulation.cli verify`（纯软环境路径）
        # 不该被拖进任何新模块。只在第一次访问 `.lifecycle` 时构造。
        self._lifecycle: Any = None
        # Stage 3.5：本 tick 的繁殖台账量（**关繁殖时恒为 0**）。
        self._births_last_tick: int = 0
        self._proposed_last_tick: int = 0
        self._blocked_last_tick: int = 0
        # Stage 2：最近一次决策调用的诊断四元组。
        #
        # ⚠️ **这不是科学结论，只是诊断字段。** 尤其注意 `batch_fallback=True`
        # 的意思是「**没有**批量前向」，绝不能读成"批量 Brain 生效了"。
        #
        # Stage 2 Batch Semantics Final Ruling（用户 2026-09-25）：
        # 规则策略没有 `decide_batch` → 4 个 context 会退化成 4 次逐条调用；
        # 那时必须报 `batch_capable=False / batch_fallback=True`，
        # **不得把逐条调用伪装成 batch inference**。
        self.batch_stats: dict[str, Any] = {
            "batch_requested": False,
            "batch_capable": False,
            "batch_fallback": False,
            "batch_size": 0,
        }
        # 事件落盘游标 = 已记录的**最大 seq**。
        # 从 `state.event_seq` 起步：engine 只记录**它自己跑出来的**事件。
        # 构造前就已存在的事件属于上一段，应由上一段那个 engine 负责落盘 ——
        # 这正是"快照恢复后继续往同一个日志文件追加"所要求的语义
        # （否则恢复后会从 0 重写，日志里出现重复）。
        self._event_cursor = env.state.event_seq

    # ---------------- 生物（Phase 3.5）----------------
    def attach_organism(self, runtime: Any) -> None:
        """挂上一个生物 runtime。引擎在每 tick 驱动它并把行为链写进 `life_trace`。

        **鸭子类型**，只要求三个成员：

        ```
        runtime.organism_id    -> str
        runtime.step_organism() -> dict     # 不含 env.tick()，不消耗 RNG
        runtime.trace_fields()  -> dict|None # 行为链投影
        ```

        即 `bridge.loop.OrganismRuntime`。**引擎刻意不 import `bridge.loop`** ——
        依赖这三个名字就够了，这样 `simulation.cli verify`（纯软环境路径）
        不会被拖进 `ldm` / `life`。

        两条去重规则（刻意不同）：

        ```
        同一个 runtime 对象再挂一次   → 静默忽略（幂等）
        另一个 runtime 用同一个 oid  → 抛 ValueError（配置错误，不能静默）
        ```

        第二条必须是错误而不是忽略：两个不同策略的 runtime 抢一个生物，
        静默忽略一个 = 实验跑的不是你以为的那个策略。
        """
        oid = runtime.organism_id
        for rt in self._organisms:
            if rt is runtime:
                return
            if rt.organism_id == oid:
                raise ValueError(
                    f"organism_id 已被另一个 runtime 占用：{oid}。"
                    f"同一个生物只能有一个 runtime —— 否则每 tick 会走两步。")
        self._organisms.append(runtime)

    def resume_organism(self, trace_path: Path | str, *,
                        organism_id: str | None = None,
                        policy: Any = None,
                        max_history: int = 8,
                        **kwargs: Any) -> Any:
        """**`restore` 之后重建生物的唯一正确入口。**

        ```
        life_trace.jsonl
            ↓ read_life_trace            读回最近 max_history 行
            ↓ runtime_from_trace         建 runtime 并把 history 喂进去
            attach_organism(runtime)     挂上，下个 tick 就继续跑
        ```

        ## 为什么必须走这个，而不是自己 `OrganismRuntime(env=...)`

        `OrganismRuntime._history` 住在 bridge，**不进 `SoftWorldState` 快照**。
        `SoftEnvironment.restore()` 之后直接构造 runtime → history 为空 →
        任何**读 history 的策略**（Phase 4 的 LDM 就会读）看到不同的 context →
        决策分叉。这个分叉**不报错、不抛异常**，只让"恢复后的轨迹"与
        "连续跑的轨迹"悄悄不同 —— 也就是"测试看起来全绿，下一阶段一接入就炸"。

        所以这里把整条链封成一个调用：**对的那条路就是最容易走的那条路。**

        ## 关于 `import`

        `from bridge.loop import runtime_from_trace` 是**函数内局部 import**，
        刻意不放到模块顶部 —— `simulation.cli verify`（纯软环境路径）不能被
        拖进 `bridge.loop` / `ldm` / `life` / `torch`。这是架构约束，不是测试技巧。

        ## 参数

        - `trace_path`：上一段跑出来的 `life_trace.jsonl`。**不存在也不报错**
          （`read_life_trace` 返回空 → history 为空），等价于"全新开始"。
        - `organism_id`：省略时**取世界里第一个生物**（保持既有单生物语义，
          返回值是那个 runtime）。要一次挂上全部生物请用 `resume_all_organisms()`。
        - `policy`：省略则用 `bridge.loop.survive_policy`。
        - `max_history`：与 runtime 的 `max_history` 一致才有意义。

        ## 返回值

        单个 `OrganismRuntime` —— **形状与 Stage 1 一致**，既有调用方不受影响。

        多生物场景请用 `resume_all_organisms()`（Stage 2）。
        """
        from bridge.loop import runtime_from_trace

        if organism_id is None:
            ids = list(self.env.state.organisms)
            if not ids:
                raise KeyError("世界里没有可接续的生物")
            organism_id = ids[0]

        rows = read_life_trace(trace_path, organism_id, last=max_history)
        runtime = runtime_from_trace(
            self.env, organism_id, rows,
            policy=policy, max_history=max_history, **kwargs)
        self.attach_organism(runtime)
        return runtime

    def resume_all_organisms(self, trace_path: Path | str, *,
                             policy: Any = None,
                             max_history: int = 8,
                             **kwargs: Any) -> list[Any]:
        """**挂上世界里的全部生物**（Stage 2），返回 runtime 列表。

        ## 与 `resume_organism()` 的关系

        `resume_organism()` 保持 Stage 1 语义（省略 id → 取第一个，返回单个）。
        本方法是一次挂上全部 —— 多生物世界的正确入口。

        分开两个方法而不是改返回值形状，是因为 **`resume_organism()` 的返回
        已经在既有测试与调用方里被当成单个 runtime 用**。把返回值悄悄改成
        list，会让 `rt.organism_id` 类型错误地变成 `AttributeError`
        —— 或者更糟：某些调用方直接不报错但拿到错误的东西。
        新能力走新方法名，老契约不动。

        ## 顺序

        固定为 `state.organisms` 的插入序（= organism_id 序），
        与 `_drive_organisms` 的执行顺序一致 —— 顺序是确定性的一部分。

        ## 每个生物各自读自己的 history

        `read_life_trace(trace_path, oid, ...)` 按 `organism_id` 过滤，
        所以 4 个生物从**同一份日志**里各取各的行。history 不会串。

        ## Stage 3：**已死个体的 runtime 重建了，但不挂**

        `restore` 之后世界里可能已经有死掉的个体（它们的档案必须保留）。
        本方法**仍然从它的 `life_trace` 重建 runtime**（runtimes 列表里会有它），
        但**不 `attach` 进活跃集合** —— 因为活跃集合的定义是
        「当前仍需执行的生命」，而它不再需要执行（Stage 3 death ownership）。

        于是 `engine.organisms` 在 restore 前后是**同一个集合**
        （连续跑时被摘除的，restore 时也不会挂上），不需要额外持久化。

        ## 幂等且可撤销

        本方法对已挂的 runtime 走 `attach_organism` 的幂等规则（同对象再挂 → 静默）。
        所以"跑一段 → resume 再挂一次"不会重复驱动，
        而且可以把被摘除的 runtime **手动挂回来**（诊断用）。
        """
        from bridge.loop import runtime_from_trace

        ids = list(self.env.state.organisms)
        if not ids:
            raise KeyError("世界里没有可接续的生物")

        out: list[Any] = []
        for oid in ids:
            rows = read_life_trace(trace_path, oid, last=max_history)
            runtime = runtime_from_trace(
                self.env, oid, rows,
                policy=policy, max_history=max_history, **kwargs)
            out.append(runtime)
            # Stage 3：只有**活着**的个体进活跃集合。
            # 死个体的档案在 `state.organisms` 里，但它的 runtime 不参与驱动。
            rec = self.env.state.organisms.get(oid)
            if rec is not None and rec.alive:
                self.attach_organism(runtime)
        return out

    @property
    def organisms(self) -> list[Any]:
        """**当前活跃的** runtime（只读视图）。

        Stage 3：不包括已被摘除的死亡个体 runtime —— 那些生物的档案
        仍在 `state.organisms` 里（世界历史），但它们不再被驱动。
        """
        return list(self._organisms)

    @property
    def detached_count(self) -> int:
        """Stage 3：累计被摘除的 runtime 数（= 本段运行中死亡并停止驱动的个体数）。"""
        return self._detached_count

    def active_organism_ids(self) -> list[str]:
        """本 tick 将被驱动的 organism_id（**稳定序**）。

        公开只读入口，供 `WorldSession` 的不变量断言与测试观测。
        返回的是"下一 tick 会驱动谁"——因为 `step()` 末尾已经摘除过死 runtime，
        所以正常运行中它与"当前活跃 runtime 的 id 序"逐字相同。
        """
        return self._active_organism_ids()

    def active_runtimes_last_tick(self) -> list[str]:
        """**上一 tick 实际被驱动过**的 organism_id（稳定序）。

        与 `active_organism_ids()` 的区别：本 tick 刚死的那个**在这里**
        （它确实被执行了），但不在 `active_organism_ids()` 里。
        """
        return list(self._driven_last_tick)

    def _active_organism_ids(self) -> list[str]:
        """本 tick 应当被驱动的 organism_id（**稳定序** = `_organisms` 插入序）。

        Stage 3 death ownership 的一句话实现：

        ```
        WorldState.dead organism record     → 保留（历史档案）
        Engine active runtime.dead organism → 不再 drive（本方法过滤掉）
        ```

        为什么在**驱动入口**过滤、而不是在死亡发生时就 `list.remove()`：

        - 摘除本身是 O(n) 且会在"死亡那一 tick"改变 `_organisms` 的迭代 ——
          在遍历中途改列表是这类 bug 的经典温床；
        - 过滤版**没有任何跨 tick 状态**：这个个体被跳过的唯一理由是
          `rec.alive is False`，而这个字段住在快照里（`SoftWorldState`），
          所以 `restore` 之后**自动一致**，不需要额外持久化"谁被摘除了"；
        - 摘除是**幂等且可撤销的**：`resume_all_organisms()` 再挂一次即可
          （见 `resume_all_organisms` 的 Stage 3 说明）。

        ⚠️ `drive_dead_records=True` 时不过滤（只用于观测既有 dead-skip 契约）。
        """
        state = self.env.state
        out: list[str] = []
        for rt in self._organisms:
            if not self.drive_dead_records:
                rec = state.organisms.get(rt.organism_id)
                if rec is None or not rec.alive:
                    continue
            out.append(rt.organism_id)
        return out

    def _prune_dead_runtimes(self) -> int:
        """**Stage 3：把已死个体的 runtime 从活跃集合里摘除。**

        返回摘除个数。幂等：再调一次返回 0。

        ## 为什么现在做而不是在死亡当 tick 做

        死亡发生在 `_drive_organisms()` **内部**（`bridge.actions.check_and_apply_death`）。
        如果那时就地摘除，会改动正在被遍历的 `_organisms` 列表 ——
        而且"谁先死"取决于 `_organisms` 顺序，摘除时机就成了世界动力学的一部分。
        放在 tick 末尾（记账已完、快照之前）做，**不影响任何生物这一 tick 的行为**：
        过滤版在下一个 tick 才生效，效果完全一样。

        ## 为什么还要真的摘除（既然 `_active_organism_ids()` 已经过滤）

        两个理由，都不是性能：

        1. **语义**：`_organisms` 的公开读法是"当前活跃 runtime"。
           留一堆死 runtime 在里面，`engine.organisms` 就会说谎
           （`world_session._assert_population_attached` 正要断言它）。
        2. **可观测**：`detached_count` 让"这一跑死了几个个体"在引擎侧可读，
           不必去数 `life_trace` 里的 death_cause。

        ## 摘除 ≠ 销毁

        runtime 对象仍然活着（调用方可能还持着它），只是引擎不再驱动它。
        它的 `SqliteStateStore` 需要调用方自己 `close()` —— 引擎**不**替它收尾，
        因为引擎没有"这个 runtime 归我管"的授权（它只是被 `attach_organism` 借来驱的）。
        """
        state = self.env.state
        kept: list[Any] = []
        dropped = 0
        for rt in self._organisms:
            rec = state.organisms.get(rt.organism_id)
            if rec is None or not rec.alive:
                dropped += 1
                continue
            kept.append(rt)
        if dropped:
            self._organisms = kept
            self._detached_count += dropped
        return dropped

    # ---------------- Stage 3.5：生命周期协调 ----------------
    @property
    def lifecycle(self) -> Any:
        """生命周期协调器（死亡调度面已在别处，这里是繁殖调度面）。

        Stage 3.5 只把它**挂上来**，不改 death 那条链：
        死亡仍然是 `life` 判定 → `bridge` 翻译 → engine 摘除。
        """
        if self._lifecycle is None:
            from simulation.lifecycle import (
                LifecycleCoordinator, ReproductionConfig)

            raw = dict(getattr(self.env.cfg, "reproduction", {}) or {})
            self._lifecycle = LifecycleCoordinator(
                ReproductionConfig(**raw) if raw else ReproductionConfig())
        return self._lifecycle

    def _apply_reproduction(self) -> list[Any]:
        """**繁殖落账**：提案 → 建 child 记录 → 发事件 → 通知协调器。

        返回本 tick 出生的 `OrganismRecord` 列表（诊断 / 测试观测）。

        ## 为什么落账在引擎，判定在协调器

        架构铁律：**不让 `Environment` 直接创建"智能 child"**。
        世界只会建一个**纯数据**的 `OrganismRecord`（`env.create_child`）；
        "谁有资格生"由协调器判（`simulation.lifecycle`）；
        "什么时候落账、发什么事件"由引擎定（这里）。

        三方各管一段，任何一方都不能替另一方做决定。

        ## child 不挂 runtime（**这是裁定，不是遗漏**）

        Stage 3.5 的 child 只有**世界记录**，没有 runtime ——
        于是它下个 tick **不会被驱动**（`_active_organism_ids()` 只遍历 `_organisms`）。

        为什么这样是对的：
        - **Stage 3 的边界**是"资格与事件边界"，不是"新个体立刻参与竞争"。
        - child 的 policy / brain 是 `simulation` 侧调用方的决定 ——
          引擎不替它选一个"默认脑"（那会静默给新个体一个从未被裁定的行为来源）。
        - `world_session._assert_population_attached()` 断言
          `alive == attached`，所以**钩子必须显式挂**：由
          `WorldSession` 在 `_apply_reproduction` 之后同步 attach，
          否则下一次 create/resume 的断言会当场炸（**我们宁可它炸**）。
        """
        if not self.lifecycle.enabled:
            self._births_last_tick = 0
            self._proposed_last_tick = 0
            self._blocked_last_tick = 0
            return []
        st = self.env.state
        plan = self.lifecycle.plan_births(st, tick=st.tick)
        self._proposed_last_tick = plan.n
        self._blocked_last_tick = len(plan.blocked)
        # 事件上限取自**世界配置**（与 `bridge.actions._emit` 同一口径）。
        st_max_events = self.env.cfg.max_events
        born: list[Any] = []
        for b in plan.births:
            rec = self.env.create_child(
                parent_id=b.parent_id, generation=b.generation,
                location=b.location)
            # 母亲付出的代价（默认 0.0 = 不扣，保持"默认零影响"）
            cost = self.lifecycle.cfg.energy_cost
            if cost > 0:
                parent = st.organisms.get(b.parent_id)
                if parent is not None:
                    parent.energy = max(0.0, parent.energy - cost)
            append_event(st, make_event(
                st.tick, "REPRODUCTION",
                parent_id=b.parent_id, child_id=rec.id), st_max_events)
            append_event(st, make_event(
                st.tick, "ORGANISM_BORN",
                organism_id=rec.id, parent_id=b.parent_id,
                generation=rec.generation), st_max_events)
            self.lifecycle.note_born(b.parent_id, st.tick)
            born.append(rec)
        self._births_last_tick = len(born)
        return born

    def _drive_organisms(self) -> dict[str, dict[str, Any]]:
        """驱动所有生物，返回 `{organism_id: 行为链}`。

        ⚠️ **每 tick 都调，与 `trajectory_every` 无关。**
        降采样只决定"记不记这一行"，不决定"生物走不走这一步" ——
        否则 `trajectory_every=10` 会让生物每 10 tick 才动一次，
        `WorldState` 与 `RNG` 都会跟着变。这是 3.5 第 6 条硬验收。

        ## Stage 2：稳定顺序 + 批量决策

        顺序**固定为 `_organisms` 的插入序**（也就是 organism_id 序）。
        执行会改共享资源（食物、进程），谁先吃谁吃得到 —— 顺序不定则
        resource competition 不可复现。所以这里是**确定性的一部分**。

        如果所有 runtime 都支持 `step_organisms_batch()`（`OrganismRuntime` 支持），
        走**批量路径**：`N × observe → 1 × batch_decide(N) → N × commit`。
        否则逐个 `step_organism()` —— 两条路径共用同一套 bridge 内部阶段，
        结果应当一致（有测试锁着）。

        ## Stage 3：只驱动**还活着**的个体

        `_active_organism_ids()` 提供本 tick 的驱动名单（按稳定序）。
        已死个体既不再 action，也不再产生 dead-skip 行 ——
        它的死亡已经在"终态那一 tick"由真实记录表达了。
        见 `_prune_dead_runtimes()` 与类顶部的 death ownership 说明。
        """
        active = self._active_organism_ids()
        if not active:
            self._driven_last_tick = []
            return {}
        allowed = set(active)
        todo = [rt for rt in self._organisms if rt.organism_id in allowed]

        plan = self.cfg.batch_brain and self._might_batch(todo)
        if plan:
            out = self._drive_organisms_batched(todo)
        else:
            out = self._drive_organisms_serial(todo)
        # ⚠️ `_driven_last_tick` = **本 tick 实际进入了驱动名单的个体**，
        # 不是"产出了 trace 行的个体"。死亡发生在这条链的**内部**
        # （`_commit_one` 的终态判定），所以刚死的那个**在这里**、
        # 但可能没有 trace 行（它最后一次"动作"的表达是死亡记录）。
        # 这个差值正是验收 7/10 要看的证据。
        self._driven_last_tick = list(active)
        return out

    def _might_batch(self, organisms: list[Any] | None = None) -> bool:
        """是否所有 runtime 都提供批量三件套。**少了任何一个就不批量**。

        Stage 3：接受显式名单，这样"批量能力"是按**本 tick 实际要驱动的个体**
        判定的，而不是按 `_organisms`（其中可能有刚死掉还没摘除的）。
        """
        rts = self._organisms if organisms is None else organisms
        if not rts:
            return False
        return all(
            hasattr(rt, "step_organisms_batch")
            and hasattr(rt, "commit_plan")
            and hasattr(rt, "note_dead_skip")
            for rt in rts
        )

    def _drive_organisms_serial(self, organisms: list[Any] | None = None
                                ) -> dict[str, dict[str, Any]]:
        """**串行路径**：N × observe → N × decide → N × commit（稳定序）。

        ## ★ Stage 4.0：从"交错"改为"两阶段"（行为变更，语义修正）

        Stage 1/2 的原实现是**逐个** `observe → decide → commit`：

        ```text
        旧（legacy-serial-interleaved）:
            for rt in order:  observe(rt) → decide(rt) → commit(rt)
            # 后位 rt 的 observe 看得到前位 rt 的 commit  ← 违反 Rule 1
        ```

        Stage 4.0 契约（`runs/stage4.0-shared-brain-contract.md`）冻结了
        **`World(T)` 同步观察**（Rule 1）：一个 tick 内所有 organism 的
        observation 必须来自**同一份** `World(T)`。于是本方法改成两阶段：

        ```text
        新（synchronous）:
            phase 1:  for rt in order:  plan[rt] = observe(rt)   # 全部在 World(T)
            phase 2:  for rt in order:  raw[rt] = policy(ctx)    # 决策
            phase 3:  for rt in order:  commit(plan[rt])         # 稳定序执行
        ```

        ⚠️ **后果（诚实记录）**：官方路径的世界结果**会变**。`e001` 的
        死 tick `383/312/307` 是在**旧语义**下跑出的，新语义下会不同。
        **这是语义修正，不是回归** —— `e001` 已在其 manifest 里标为
        `legacy-serial-interleaved`。

        ## 与 `_drive_organisms_batched` 的关系（Rule 4）

        两者**必须语义等价**（产出同一个 `World(T+1)`），差别只在
        **决策怎么来**：

        ```
        serial  :  N 次 policy(context)          —— 逐个问
        batch   :  1 次 decode_batch([ctx...])   —— 一次前向
        ```

        执行/感知/写回**共用同一套 bridge 方法**（`step_organisms_batch` /
        `commit_plan` / `note_dead_skip`），**不复制任何 organism logic**。
        等价性由 `test_serial_batch_equivalence.py` 锁死。
        """
        rts = self._organisms if organisms is None else organisms
        out: dict[str, dict[str, Any]] = {}

        # ---- 阶段 1：感知 + 建 context（稳定序，逐个；**全部先做完**）----
        plans: list[tuple[Any, dict[str, Any]]] = []
        for rt in rts:
            p = rt.step_organisms_batch()
            if p is None:
                # 已死 / 缺失 → 补一条 skip（去重规则在 bridge 侧，只有一处实现）
                rt.note_dead_skip()
                fields = rt.trace_fields()
                if fields is not None:
                    out[rt.organism_id] = fields
                continue
            plans.append((rt, p))

        if not plans:
            return out

        # ---- 阶段 2：决策（**逐条 policy 调用**；世界仍冻结在 World(T)）----
        for rt, p in plans:
            # 决策来源：本 runtime 自己的 policy。
            # ⚠️ 这里**不碰世界状态** —— `policy(context)` 只读 context。
            p["raw"] = dict(rt.policy(p["context"]))

        # ---- 阶段 3：执行 + 写回（**严格按 plans 的顺序** = organism_id 序）----
        for rt, p in plans:
            rt.commit_plan(p)
            fields = rt.trace_fields()
            if fields is not None:
                out[rt.organism_id] = fields
        return out

    def _drive_organisms_batched(self, organisms: list[Any] | None = None
                                 ) -> dict[str, dict[str, Any]]:
        """**批量路径**：N × perceive → 1 × decide(N) → N × commit（稳定序）。"""
        rts = self._organisms if organisms is None else organisms
        out: dict[str, dict[str, Any]] = {}

        # ---- 阶段 1：感知 + 建 context（稳定序，逐个）----
        plans: list[tuple[Any, dict[str, Any]]] = []
        for rt in rts:
            p = rt.step_organisms_batch()
            if p is None:
                # 已死 / 缺失 → 补一条 skip（去重规则在 bridge 侧，只有一处实现）
                rt.note_dead_skip()
                fields = rt.trace_fields()
                if fields is not None:
                    out[rt.organism_id] = fields
                continue
            plans.append((rt, p))

        if not plans:
            return out

        # ---- 决策：**一次前向**（或退化为逐个 policy 调用）----
        raws = self._batch_decide([p for _rt, p in plans])

        # ---- 阶段 2：执行 + 写回（**严格按 plans 的顺序** = organism_id 序）----
        for (rt, p), raw in zip(plans, raws):
            p["raw"] = raw
            rt.commit_plan(p)
            fields = rt.trace_fields()
            if fields is not None:
                out[rt.organism_id] = fields
        return out

    def _batch_decide(self, plans: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """把 N 个 context 一次性交给 Brain；不支持批量的策略**显式退化**。

        ## 为什么显式退化而不是静默

        规则策略（`survive_policy`）是单参 `Policy`，没有批量接口。
        如果这里静默地逐个调用，日志上看不出"这一轮其实没批量" ——
        实验报告就可能把"批量推理"写成已生效的能力。所以：

        ```
        策略有 decide_batch   → 真批量，batch_capable=True,  batch_fallback=False
        策略只有单参 __call__ → 逐个调，batch_capable=False, batch_fallback=True
        ```

        诊断写进 `self.batch_stats`，供台账/测试断言，**不靠猜也不靠读代码**。
        """
        contexts = [p["context"] for p in plans]
        # Stage 3：策略来源必须取**本 tick 真正在跑的那批**，
        # 不能取 `self._organisms[0]` —— 那个 runtime 可能已经死了、还没摘除，
        # 于是批量能力判定就用了一个"本轮不参与的个体的策略"。
        policy = getattr(self._batch_policy_owner(), "policy", None)
        batch_fn = getattr(policy, "decide_batch", None)

        if batch_fn is not None:
            raws = list(batch_fn(contexts))
            self.batch_stats = {
                "batch_requested": True,
                "batch_capable": True,
                "batch_fallback": False,
                "batch_size": len(contexts),
            }
            return raws

        # 显式退化：仍然按稳定序逐个调，只是**没有**一次前向。
        # `batch_size` 记 1 并配 `batch_fallback=True` —— 读的人一眼能看出
        # "这 N 个 context 是逐条过的，不是批的"。
        raws = [policy(c) for c in contexts] if policy is not None else []
        self.batch_stats = {
            "batch_requested": True,
            "batch_capable": False,
            "batch_fallback": True,
            "batch_size": 1,
        }
        return raws

    # ---------------- 主循环 ----------------
    def run(self, ticks: int) -> dict[str, Any]:
        for _ in range(ticks):
            self.step()
        self.close()
        return self.summary()

    def _batch_policy_owner(self) -> Any:
        """批量决策时"用谁的 policy"。

        取**当前活跃集合里的第一个**（稳定序）—— 这是 Stage 1/2 的行为，
        只是 Stage 3 起要跳过已死的 runtime：否则一个死掉的、还没摘除的
        runtime 会决定"这一轮算不算真批量"，而它这一轮根本没参与。

        没有活跃 runtime 时返回 `None`（`_batch_decide` 会退化成空列表）。
        """
        for rt in self._organisms:
            rec = self.env.state.organisms.get(rt.organism_id)
            if rec is not None and rec.alive:
                return rt
        return None

    def step(self) -> dict[str, Any]:
        info = self.env.tick()
        self.clock.advance()
        # Phase 3.5：生物在**世界推进之后、记账之前**走一步。
        # 顺序固定：`env.tick()` 是唯一消耗 RNG 的地方，生物链一个随机数都不碰。
        traces = self._drive_organisms()
        # Stage 3：**驱动之后立刻**摘除已死个体的 runtime。
        #
        # 放在这里的理由（三条，见 `_prune_dead_runtimes` 的 docstring）：
        #   ① 不在遍历 `_organisms` 的过程中改它；
        #   ② 不影响本 tick 任何人的行为（过滤在下个 tick 才生效，等价）；
        #   ③ 在记账之前 —— 台账里的 `active_runtimes_attached` 才是"下 tick 的真实活跃数"。
        self._prune_dead_runtimes()
        # Stage 3.5：繁殖落账。**在摘除之后、记账之前。**
        #
        # 顺序理由（三段都必要）：
        #   - 摘除在前 → `alive_organisms()` 已经干净（死者不占容量、不能当 parent）；
        #   - 记账在后 → 本 tick 出生的个体**出现在本 tick 的台账行里**
        #     （否则要等到下一 tick，读者无法把"出生"与"这一 tick"对齐）；
        #   - 快照在最后 → 新个体进本 tick 的快照。
        self._apply_reproduction()
        self._record(info, traces)
        if (self.cfg.snapshot_every
                and self.env.state.tick % self.cfg.snapshot_every == 0):
            self.snapshots.save(self.env)
        return info

    # ---------------- 记账 ----------------
    def _record(self, info: dict[str, Any],
                traces: dict[str, dict[str, Any]] | None = None) -> None:
        st = self.env.state

        if "events" in self._fh:
            fh = self._fh["events"]
            # 游标是**单调 seq**，不是 `len(st.events)`。
            # 用长度做游标有个真 bug：队列是**有界 FIFO**，填满后长度不再增长，
            # `st.events[cursor:]` 恒为空 → **日志静默停止记录**
            # （实测 max_events=200 跑 3000 tick 只写 200 行，之后 2600 tick 全丢）。
            for e in st.events:
                if e.get("seq", 0) > self._event_cursor:
                    fh.write(_jline(e))
            self._event_cursor = st.event_seq

        if "population" in self._fh:
            # Stage 3 的四口径（**不得互相替代**）：
            #
            #   total             世界里登记过的全部个体（含已死）= 历史规模
            #   alive              `alive is True` 的个体
            #   active_runtimes    本 tick 真的被 engine 驱动过的 runtime 数
            #                      = "当前仍需执行的生命"
            #   dead               total - alive = 死亡档案数（**保留，不删**）
            #
            # ⚠️ `total = alive + dead` 恒成立；而 `alive >= active_runtimes`
            # 只在"某个体这一 tick 刚死"时取等号以外的值 —— 死亡发生在驱动**内部**，
            # 所以它本 tick 被驱动过（计入 active），但记这行时已经 `alive=False`。
            # 这个差值正是"终态那一 tick"的证据，不是统计口径不一致。
            alive = len(st.alive_organisms())
            total = len(st.organisms)
            self._fh["population"].write(_jline({
                "tick": st.tick,
                # ---- Stage 1/2 既有列：口径**不变**（total / alive），下游不用改 ----
                "organisms": total,
                "organisms_alive": alive,
                # ---- Stage 3 新增列 ----
                "organisms_total": total,
                "organisms_dead": total - alive,
                "active_runtimes": len(self._driven_last_tick),
                "active_runtimes_attached": len(self._organisms),
                "food_alive": len(st.alive_food()),
                "process_alive": len(st.alive_processes()),
                # ---- Stage 3.5 新增列（默认关繁殖时全部为 0，与 Stage 3 逐字节一致）----
                #
                # `births` 是本 tick **真的落到世界**的出生数（不是提案数）；
                # `proposed_births` 是资格通过的提案数 —— 正常情况下两者相等。
                # 不相等只可能来自"提案后落账失败"，那是 bug，不是统计差异。
                "births": self._births_last_tick,
                "proposed_births": self._proposed_last_tick,
                "blocked_reproductions": self._blocked_last_tick,
            }))

        if "metrics" in self._fh:
            p = st.pressure
            # Phase 2b-B：把资源投影也记进台账。
            # 只读投影，不改状态 —— 所以不影响指纹，也不影响确定性。
            proj = mb.project_from_state(st, self.env.cfg)
            row = {
                "tick": st.tick,
                "cpu": p.cpu, "memory": p.memory, "resource": p.resource,
                "level": p.level,
                "environment_pressure": round(p.environment_pressure, 4),
                "resource_scarcity": round(p.resource_scarcity, 4),
                "compute_availability": round(p.compute_availability, 4),
                "food_alive": len(st.alive_food()),
                "process_alive": len(st.alive_processes()),
                "events": len(st.events),
                # ---- 资源投影（预算口径，CU）----
                "budget_pressure": round(proj.pressure, 6),
                "budget_resource_ratio": round(proj.resource_ratio, 6),
                "budget_dominant": proj.dominant,
                "budget_over": proj.over_budget,
                "cpu_used_cu": round(proj.cpu_used, 4),
                "memory_used_cu": round(proj.memory_used, 4),
            }
            # 外生输入（Phase 4-A）：**只在世界真的吃了读数时才加这几列**，
            # 所以默认场景的 metrics.jsonl 与 Phase 2a 逐字节一致。
            # 记的是世界吃到的值（不含 sampled_at）—— 台账要能复现世界，不是复现墙钟。
            if st.measured is not None:
                row["measured"] = dict(st.measured)
                row["measured_cursor"] = st.measured_cursor
            self._fh["metrics"].write(_jline(row))

        if "life_trace" in self._fh:
            # Q9：降采样。`trajectory_every=1` 时每 tick 都写（引擎默认契约）。
            # 降采样只影响**遥测**，不影响状态演化 —— life_trace 不参与 tick()，
            # 也不进指纹，所以调它不会破坏确定性。
            if self.cfg.trajectory_every <= 1 or st.tick % self.cfg.trajectory_every == 0:
                fh = self._fh["life_trace"]
                for oid, org in st.organisms.items():
                    # Phase 3.5：`traces` 里没有 = 这一 tick 没有行为链
                    # （2a 占位个体，或已死且无 runtime）。那种情况下沿用
                    # "活着的才记"的老规则，所以 2a 路径**逐字节不变**。
                    fields = (traces or {}).get(oid)
                    if not org.alive and fields is None:
                        continue
                    row = {
                        "tick": st.tick,
                        "organism_id": oid,
                        "generation": org.generation,
                        # tick 结束时的状态块（Phase 2a 就有，保持兼容）。
                        # `energy` == `energy_after`、`health` == `health_after`；
                        # 保留是为了不破坏 2a 时代的读取方与测试。
                        "energy": org.energy,
                        "health": org.health,
                        "stress": org.stress,
                        "hunger": org.hunger,
                        "age": org.age,
                        "location": org.location,
                    }
                    if fields is not None:
                        row.update(fields)
                    fh.write(_jline(row))

        self._since_flush += 1
        # durable 档：**每 tick 都落盘**，不等 `flush_every` 攒批。
        # 代价是 IO 次数上升；收益是「进程被强杀，已写的事件一条不少」。
        # 正式实验与 restore 验收用这一档，性能测试可显式关掉。
        if self.cfg.durable or self._since_flush >= self.cfg.flush_every:
            self._flush()

    def _flush(self) -> None:
        for fh in self._fh.values():
            fh.flush()
        # Stage 1 durable：flush 只把数据交给 OS，掉电/强杀仍可能丢。
        # fsync 才是「已经提交的事件不会停在 user-space buffer」的保证。
        if self.cfg.durable:
            for fh in self._fh.values():
                os.fsync(fh.fileno())
        self._since_flush = 0

    # ---------------- 收尾 ----------------
    def close(self) -> None:
        self._flush()
        for fh in self._fh.values():
            fh.close()
        self._fh.clear()

    def file_stats(self) -> dict[str, dict[str, float]]:
        """各产物的字节数。基线实验用 —— 每 tick 归一化到 1000 tick。"""
        self._flush()
        out: dict[str, dict[str, float]] = {}
        for name in ("events", "population", "metrics", "life_trace"):
            p = self.cfg.out_dir / f"{name}.jsonl"
            if p.exists():
                out[name] = {"bytes": p.stat().st_size, "lines": _count_lines(p)}
        out["snapshot"] = self.snapshots.stats()
        return out

    def summary(self) -> dict[str, Any]:
        s = self.env.summary()
        s["clock"] = self.clock.stats()
        s["out_dir"] = str(self.cfg.out_dir)
        return s

    def __enter__(self) -> "SimulationEngine":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _count_lines(p: Path) -> int:
    with p.open("rb") as fh:
        return sum(1 for _ in fh)


# --------------------------------------------------------------------------
# 事件日志重放（Q10）
# --------------------------------------------------------------------------
def replay_events(env: SoftEnvironment, path: Path,
                  upto: int | None = None, max_events: int | None = None) -> int:
    """从 `events.jsonl` 把事件窗口重放回 `env.state.events`。

    Q10 的配套：快照不再携带事件窗口，恢复后窗口是空的。
    需要窗口内容时（比如接续分析、把"最近发生了什么"喂给生物），
    就从事件日志重放 —— 日志才是事件的**唯一完整记录**。

    `upto` 缺省用 `env.state.event_seq`，即"重放到快照记录的位置"。
    返回重放进窗口的事件条数。

    语义边界（三条，都有测试锁着）：

    - **日志不存在 → 原样返回 0，不动内存窗口。** 对齐不了时宁可什么都不做，
      清空窗口会销毁一份还没落盘的数据。
    - **日志比状态新 → 截断。** 事件按 `seq` 升序落盘，遇到第一条
      `seq > limit` 就停（`break`）—— 后面的属于"这个状态之后才发生的事"。
    - **不修改 `event_seq`。** 重放是"把已经发生过的事读回来"，不是"又发生了一遍"。
    """
    path = Path(path)
    if not path.exists():
        return 0

    limit = env.state.event_seq if upto is None else upto
    cap = env.cfg.max_events if max_events is None else max_events

    window: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            seq = ev.get("seq", 0)
            if seq > limit:
                break                      # 日志比快照新，后面的不属于这个状态
            window.append(ev)

    env.state.events = window[-cap:] if cap > 0 else []
    return len(env.state.events)


# --------------------------------------------------------------------------
# Life Trace 读取（Phase 3.5）
# --------------------------------------------------------------------------
def read_life_trace(path: Path, organism_id: str | None = None,
                    last: int | None = None) -> list[dict[str, Any]]:
    """读回 `life_trace.jsonl`（可按个体过滤 / 只取末尾 N 条）。

    存在的理由：**行为历史不在内存里，在日志里。**
    `OrganismRuntime._history` 只是最近 8 条的缓存，它不进快照；
    所以 `restore` 之后要让读 history 的策略看到同样的 context，
    就得从这里读回来（配 `bridge.loop.history_from_trace`）。

    坏行（半行 / JSON 错）**跳过不抛** —— 日志是追加写的，
    崩在半行是正常现象，不该让分析脚本一起崩。
    """
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if organism_id is not None and r.get("organism_id") != organism_id:
                continue
            rows.append(r)
    return rows[-last:] if last else rows


# --------------------------------------------------------------------------
# 确定性恢复验证
# --------------------------------------------------------------------------
def verify_restore(cfg: SoftEnvConfig, ticks: int,
                   split: int | None = None,
                   check_event_log: bool = True,
                   measured_log: MeasuredInputLog | None = None) -> dict[str, Any]:
    """验证 `restore()` 后继续运行与连续运行**结果一致**。

    返回 dict：`match` 是唯一需要看的字段。

    ## Q10 之后的口径（**加强了，不是放松**）

    指纹不再覆盖事件内容（事件窗口不进快照，见 `state.SoftWorldState`）。
    所以这里补上一道更强的检查：把两边的 `events.jsonl` 落盘后**逐行比对**。

    ```
    match = (指纹相同) and (事件日志逐行相同)
    ```

    B 的日志是**跨快照连续追加**的（前一半 → 快照 → 恢复后同一个目录继续写），
    这正是真实"断点续跑"的形态，所以两边的日志应当完全一致。

    ## 外生输入（Phase 4-A）

    `measured_source="record"` 时，A 段采样的读数就是 B 段要回放的那一份 ——
    所以这个函数顺带证明了一件事：**录下来的读数能无损重放**。

    ```
    A: record 跑满 N tick          → 拿到日志 L
    B: replay(L) 跑 N/2 → 快照 → 恢复(带 L) → 跑完 N/2
    A.fingerprint == B.fingerprint ?
    ```

    两边指纹相同 ⇒ 通道无损。这不是"顺便测一下"：如果它不成立，
    整条"法则二 + 确定性"的路线就是假的。

    `measured_source="replay"` 时必须由调用方传 `measured_log`。
    """
    split = split if split is not None else max(1, ticks // 2)
    tmp_root = Path(tempfile.mkdtemp(prefix="verify_restore_"))
    record_mode = cfg.measured_source == MEASURED_RECORD

    try:
        t0 = time.perf_counter()

        # ---- A：连续跑，带事件日志 ----
        a = SoftEnvironment.start(cfg)
        eng_a = SimulationEngine(a, _event_only_cfg(tmp_root / "A"))
        eng_a.run(ticks)
        fp_continuous = a.fingerprint()
        summary_a = a.summary()

        # ---- 外生输入：record 的日志就是 B 要回放的那一份 ----
        if record_mode:
            measured_log = a.measured_log
            cfg_b = replace(cfg, measured_source=MEASURED_REPLAY)
        else:
            cfg_b = cfg

        # ---- B：跑一半 → 快照 → 恢复 → 接着跑（日志追加到同一个文件）----
        b = SoftEnvironment.start(cfg_b, measured_log=measured_log)
        eng_b1 = SimulationEngine(b, _event_only_cfg(tmp_root / "B"))
        eng_b1.run(split)
        blob = b.snapshot()
        c = SoftEnvironment.restore(blob, measured_log=measured_log)
        eng_b2 = SimulationEngine(c, _event_only_cfg(tmp_root / "B"))
        eng_b2.run(ticks - split)
        fp_restored = c.fingerprint()
        summary_c = c.summary()

        result: dict[str, Any] = {
            "ticks": ticks,
            "split": split,
            "snapshot_bytes": len(blob),
            "fingerprint_continuous": fp_continuous,
            "fingerprint_restored": fp_restored,
            "tick_continuous": summary_a["tick"],
            "tick_restored": summary_c["tick"],
            "food_alive_continuous": summary_a["food_alive"],
            "food_alive_restored": summary_c["food_alive"],
            "process_alive_continuous": summary_a["process_alive"],
            "process_alive_restored": summary_c["process_alive"],
            "event_seq_continuous": summary_a["event_seq"],
            "event_seq_restored": summary_c["event_seq"],
            "event_log_lines": _count_lines(tmp_root / "A" / "events.jsonl")
            if (tmp_root / "A" / "events.jsonl").exists() else 0,
            # ---- 外生输入（Phase 4-A）----
            "measured_source": cfg.measured_source,
            "measured_log_len": len(measured_log) if measured_log is not None else 0,
            "measured_cursor_continuous": summary_a["measured_cursor"],
            "measured_cursor_restored": summary_c["measured_cursor"],
        }

        fp_ok = fp_continuous == fp_restored
        log_ok = True
        if check_event_log:
            log_ok = _same_bytes(tmp_root / "A" / "events.jsonl",
                                 tmp_root / "B" / "events.jsonl")
        result["event_log_match"] = log_ok
        result["match"] = bool(fp_ok and log_ok)
        result["elapsed_s"] = round(time.perf_counter() - t0, 3)
        return result
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def _event_only_cfg(out_dir: Path) -> EngineConfig:
    """只写事件日志的引擎配置 —— 比对只需要这一份。"""
    return EngineConfig(out_dir=out_dir, snapshot_every=0,
                        write_events=True, write_population=False,
                        write_metrics=False, write_trajectory=False)


def _same_bytes(p: Path, q: Path) -> bool:
    if not p.exists() or not q.exists():
        return p.exists() == q.exists()
    return p.read_bytes() == q.read_bytes()


__all__ = [
    "EngineConfig",
    "SimulationEngine",
    "read_life_trace",
    "replay_events",
    "verify_restore",
]
