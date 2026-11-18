"""持久世界会话（Stage 1）。

## 这个模块解决什么

Stage 0 之前，一次实验的形态是：

```
with tempfile.TemporaryDirectory():     # ← 进程退出，世界消失
    run()
```

Stage 1 要求：

```
start  → run N → snapshot → stop process
                              ↓
                          new process
                              ↓
                      load snapshot → run M
```

`WorldSession` 就是这个生命周期的 **typed 载体** —— 它回答
「这个世界的 id / 目录 / tick / 状态」，而不回答「世界怎么演化」。

## 职责边界

`WorldSession` 负责 **编排**（打开哪个实验、跑多少 tick、何时快照、何时收尾），
**不负责实现**：

```
世界规则        → soft_environment/
写入 jsonl      → SimulationEngine
快照内容        → SoftEnvironment.snapshot()
organism 恢复   → SimulationEngine.resume_organism()
```

★ Stage 1 唯一运行数据写盘与 snapshot/restore 权威 = `SimulationEngine`。
本模块**不新增第二套 writer / snapshot pipeline**。

## 双通道恢复（重要，别当成缺陷）

恢复一个「带生物的世界」需要**两条**通道，缺一不可：

```
世界状态   ← SoftEnvironment.restore(snapshot_blob)      (RNG / 资源 / tick / event_seq)
生物历史   ← SimulationEngine.resume_organism(life_trace) (_history 住在 bridge，不进快照)
```

第二条**不是**冗余：`OrganismRuntime._history` 刻意不进 `SoftWorldState`。
漏掉它 → 读 history 的策略看到不同 context → **静默分叉**（不抛异常，
只是恢复后的轨迹与连续跑的不同）。详见 `engine.resume_organism` 的文档。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from simulation.persistence import (
    EXECUTION_MODE_BATCH,
    EXECUTION_MODE_SERIAL,
    OBSERVATION_SEMANTICS_SYNCHRONOUS,
    ExperimentExistsError,
    ExperimentManifest,
    ExperimentNotFoundError,
    ExperimentStore,
)

if TYPE_CHECKING:  # pragma: no cover
    from soft_environment.config import SoftEnvConfig
    from soft_environment.environment import SoftEnvironment
    from simulation.engine import EngineConfig, SimulationEngine


class SessionStatus(str, Enum):
    """会话状态。**字符串枚举**，落盘可读且不依赖 pickle。"""

    NEW = "new"
    RUNNING = "running"
    STOPPED = "stopped"
    CLOSED = "closed"


class WorldSessionError(RuntimeError):
    """会话层错误基类。"""


@dataclass
class WorldSession:
    """一次持久世界的运行会话。

    `root_dir` 是**实验根目录**（`runs/experiments/e001/`），
    所有产物由 `SimulationEngine` 写在它下面。

    ★ 这里**不用** `dict[str, Any]` 作协议 —— 契约 §9 要求新增主链模块 typed。
    """

    experiment_id: str
    root_dir: Path
    status: SessionStatus = SessionStatus.NEW
    _store: ExperimentStore | None = field(default=None, repr=False)
    _manifest: ExperimentManifest | None = field(default=None, repr=False)
    _env: "SoftEnvironment | None" = field(default=None, repr=False)
    _engine: "SimulationEngine | None" = field(default=None, repr=False)
    _engine_cfg: "EngineConfig | None" = field(default=None, repr=False)
    _resumed_from: Path | None = field(default=None, repr=False)
    # Stage 3.5：新出生的个体要不要**自动**挂 runtime。
    #
    #   True（默认）  —— 用**与母亲同款**的 policy 建 runtime 并挂上。
    #                    保证 `alive == attached` 不变量在繁殖开启时继续成立。
    #   False         —— 新个体只有世界记录、不被驱动。
    #                    ⚠️ 这会让 `_assert_population_attached()` 在下次
    #                    create/resume 时**当场炸**（我们宁可它炸，不要静默空转）。
    #                    只在"刻意观察'没有 runtime 的新个体'长什么样"时用。
    #
    # 为什么默认 True：繁殖的意义就是"新个体参与世界"。默认不参与会让
    # 一个开繁殖的实验跑出"生了一堆但什么都没发生"的结果，且不报错。
    attach_new_births: bool = True
    # 建 child runtime 用的 policy（None → `bridge.loop.survive_policy`）。
    # ⚠️ 刻意不给它一个"聪明的默认值" —— 那等于引擎替调用方选脑。
    child_policy: Any = None

    # ------------------------------------------------------------ 属性
    @property
    def tick(self) -> int:
        """当前世界 tick。**唯一真相源是 env**，不是本地计数器。"""
        return 0 if self._env is None else int(self._env.state.tick)

    @property
    def event_seq(self) -> int:
        """当前事件序号。恢复后必须**继续单调递增**（契约 Gate 8）。"""
        return 0 if self._env is None else int(self._env.state.event_seq)

    @property
    def env(self) -> "SoftEnvironment":
        if self._env is None:
            raise WorldSessionError("会话尚未打开世界")
        return self._env

    @property
    def manifest(self) -> ExperimentManifest:
        if self._manifest is None:
            raise WorldSessionError("会话尚未绑定 manifest")
        return self._manifest

    @property
    def resumed_from(self) -> Path | None:
        """本会话是从哪个快照恢复的（None = 全新开始）。"""
        return self._resumed_from

    # ------------------------------------------------------------ 生命周期
    @classmethod
    def create(cls, store: ExperimentStore, experiment_id: str, *,
               cfg: "SoftEnvConfig",
               snapshot_every: int = 0,
               brain_mode: str = "rule",
               contract_version: int = 1,
               scenario: str | None = None,
               ticks_planned: int | None = None,
               engine_cfg: "EngineConfig | None" = None,
               attach_organism: bool = True,
               exist_ok: bool = False) -> "WorldSession":
        """登记一个新实验并起一个全新世界。

        ## `attach_organism` —— 必须与 `resume()` 对称

        新建时挂 organism、恢复时也从 `life_trace` 重建 organism，
        两边才可比。**不对称就是静默分叉**：一边有生物吃食物，一边没有，
        指纹必然不同，而错误信息只会说"指纹不一致"，指不到真正的原因。

        ## ★ Stage 4.0：批量路径的禁令已解除，理由变了

        Stage 2 在这里**响亮地拒绝** `batch_brain=True`，因为当时两条路径
        **语义不同**（observation boundary 分叉）。Stage 4.0 契约
        （`runs/stage4.0-shared-brain-contract.md`）已把 `World(T)` 同步观察
        冻结为**唯一正确语义**，并要求 `serial ≡ batch` 逐位一致。

        → `batch_brain` 从"实验因子"变成 **execution implementation selector**：
        两个取值必须给出同一个 `World(T+1)`，由等价测试锁死。
        **所以官方入口不再禁止它**；但语义选择必须**显式写进 manifest**
        （`observation_semantics` / `execution_mode`），不能再靠默认值推断。

        ★ 老实验（Stage 4 之前）走的是 `legacy-serial-interleaved` —— 那不是本方法建出的，
        这里不负责追溯；`e001` 由补标方式显式记录（见其 manifest）。
        """
        # Stage 4.0：官方语义 = 同步观察。manifest 必须写明。
        if engine_cfg is not None and engine_cfg.batch_brain:
            execution_mode = EXECUTION_MODE_BATCH
        else:
            execution_mode = EXECUTION_MODE_SERIAL

        manifest = store.register(
            experiment_id,
            seed=int(cfg.seed),
            snapshot_every=int(snapshot_every),
            brain_mode=brain_mode,
            contract_version=contract_version,
            scenario=scenario,
            ticks_planned=ticks_planned,
            # Stage 2：population 顶层记录。**由 cfg 读出，不由 runner 隐式改**。
            population=int(cfg.population),
            # ★ Stage 4.0：语义是实验身份的一部分，**显式落盘**。
            observation_semantics=OBSERVATION_SEMANTICS_SYNCHRONOUS,
            execution_mode=execution_mode,
            resolved_config=_resolve_config(cfg),
            exist_ok=exist_ok,
        )
        session = cls(experiment_id=experiment_id,
                      root_dir=store.experiment_dir(experiment_id),
                      _store=store, _manifest=manifest,
                      _engine_cfg=_with_snapshot_every(engine_cfg, snapshot_every))
        session._start_world(cfg, attach_organism=attach_organism)
        return session

    @classmethod
    def resume(cls, store: ExperimentStore, experiment_id: str, *,
               cfg: "SoftEnvConfig",
               snapshot_path: str | Path | None = None,
               resume_organism: bool = True,
               engine_cfg: "EngineConfig | None" = None) -> "WorldSession":
        """从快照恢复世界，并用 `life_trace` 接回生物历史。

        `snapshot_path=None` → 用 `snapshot/` 下 tick 最大的那个。

        两条通道都走（见模块文档「双通道恢复」）：
        世界 ← 快照；生物 ← life_trace。
        """
        manifest = store.open(experiment_id)
        root = store.experiment_dir(experiment_id)

        snap = (Path(snapshot_path) if snapshot_path is not None
                else _latest_snapshot(root))
        if snap is None or not Path(snap).is_file():
            raise WorldSessionError(
                f"没有可用快照：{snap}。实验 {experiment_id} 的 snapshot/ 里没有 tick_*.pkl")
        snap = Path(snap)

        session = cls(experiment_id=experiment_id, root_dir=root,
                      _store=store, _manifest=manifest,
                      _engine_cfg=_with_snapshot_every(
                          engine_cfg, manifest.snapshot_every))
        session._restore_world(cfg, snap, resume_organism=resume_organism)
        return session

    def _spawn_engine(self) -> "SimulationEngine":
        from simulation.engine import EngineConfig, SimulationEngine

        base = self._engine_cfg
        if base is None:
            # 默认：**正式会话走 durable**（每条事件 flush+fsync）。
            # 这是 Stage 1 的持久性承诺 —— 进程被强杀，已提交事件不丢。
            engine_cfg = EngineConfig(out_dir=self.root_dir, durable=True)
        else:
            from dataclasses import replace
            engine_cfg = replace(base, out_dir=self.root_dir)
        self._engine = SimulationEngine(self.env, engine_cfg)
        return self._engine

    def _start_world(self, cfg: "SoftEnvConfig", *, attach_organism: bool) -> None:
        from soft_environment.environment import SoftEnvironment

        self._env = SoftEnvironment.start(cfg)
        engine = self._spawn_engine()

        if attach_organism and self._env.state.organisms:
            # 与 `_restore_world` 对称：新建时也挂生物。
            # 两条路径都不挂、或都挂，才可比 —— 一边挂一边不挂 = 静默分叉。
            # Stage 2：不传 organism_id → **挂世界里的全部生物**。
            engine.resume_all_organisms(self.root_dir / "life_trace.jsonl")
            self._assert_population_attached()
        self.status = SessionStatus.RUNNING

    def _restore_world(self, cfg: "SoftEnvConfig", snap: Path,
                       *, resume_organism: bool) -> None:
        from soft_environment.environment import SoftEnvironment

        self._env = SoftEnvironment.restore(snap.read_bytes(), cfg=cfg)
        engine = self._spawn_engine()

        if resume_organism and self._env.state.organisms:
            # 第二通道：history 不进快照，必须从 life_trace 重建。
            # 用同一个 engine 的目录（追加语义），不是新目录。
            # Stage 2：不传 organism_id → **挂世界里的全部生物**。
            trace = self.root_dir / "life_trace.jsonl"
            engine.resume_all_organisms(trace)
            self._assert_population_attached()
        self._resumed_from = snap
        self.status = SessionStatus.RUNNING

    def _assert_population_attached(self) -> None:
        """**population 挂载不变量**（Stage 2 建立，**Stage 3 收紧为相等**）：

        ```
        Stage 2：  alive organism IDs  ⊆  runtime IDs    （死个体可以留着 runtime）
        Stage 3：  alive organism IDs  ==  active runtime IDs
        ```

        ## 为什么 Stage 3 能收紧

        Stage 2 刻意**不预设**"已死个体的 runtime 保不保留"（那时 Lifecycle 还没定）。
        Stage 3 的 death ownership 已经裁定并落地（`SimulationEngine._prune_dead_runtimes`
        + `resume_all_organisms` 只挂活的），所以两边现在是**同一句话**：

        ```
        当前仍需执行的生命  ==  世界里的存活个体
        ```

        收紧的是**上界**，抓的是 Stage 2 抓不到的那类错：
        - **orphan runtime**：runtime 挂着，但世界里的那个个体已经死了
          → 引擎每 tick 白发一次驱动、`active_runtimes` 统计虚高；
        - **重复挂载**：同一个个体挂了两个 runtime（`attach_organism` 已拦，
          但"先摘除再重挂"这条路径要靠这条断言兜底）。

        ## 为什么是断言而不是只写测试

        这个不变量一旦破坏，症状是"有些生物整局不动"或"runtime 挂了但世界里没有它"，
        **两者都不会报错**，只会让实验结果静默失真。这里宁可当场炸。

        ⚠️ 只在**会话建立时**（create / resume）检查一次。
        运行中死亡是**正常**的 —— 那时 `alive` 与 `_organisms` 由
        `_prune_dead_runtimes()` 每 tick 尾部同步，不需要在这里重复断言。
        """
        world = self._env.state
        alive = {oid for oid, rec in world.organisms.items() if rec.alive}
        attached = {rt.organism_id for rt in self._engine.organisms}

        missing = alive - attached
        if missing:
            raise WorldSessionError(
                f"population 挂载不完整：世界里有存活个体 {sorted(missing)} "
                f"没有对应 runtime。这会让这些生物整局不动 —— "
                f"而实验结果只会显示'它们没做任何事'。")
        orphans = attached - alive
        if orphans:
            raise WorldSessionError(
                f"population 挂载多余：{sorted(orphans)} 的 runtime 还挂着，"
                f"但它们在 WorldState 里已经死亡。Stage 3 的 death ownership 是"
                f"'死者的档案留下、runtime 摘除'——留着它会让引擎每 tick 白发一次"
                f"驱动，并让 active_runtimes 统计虚高。")

    # ------------------------------------------------------------ 种群口径
    def population_counts(self) -> dict[str, int | str]:
        """Stage 3 的**四口径**（一次问全，避免调用方各挑各的）：

        ```
        total             世界登记过的全部个体（含已死）  ← 历史规模
        alive             `alive is True`
        dead              total - alive = 死亡档案（永久保留）
        active_runtimes   当前仍需执行的生命（引擎侧 runtime 关联）
        ```
        """
        c = self._env.state.population_counts()
        return {
            "total": c["total"],
            "alive": c["alive"],
            "dead": c["dead"],
            "active_runtimes": len(self._engine.organisms),
        }

    # ------------------------------------------------------------ 运行
    def run(self, ticks: int) -> int:
        """跑 ticks 步。返回跑完后的 tick。**不 close**，世界仍可继续。"""
        if self._engine is None:
            raise WorldSessionError("会话没有引擎")
        if self.status is not SessionStatus.RUNNING:
            raise WorldSessionError(f"会话状态 {self.status.value} 不能 run")
        if ticks < 0:
            raise ValueError(f"ticks 不能为负：{ticks}")
        for _ in range(ticks):
            self._engine.step()
            # Stage 3.5：繁殖产生的**新个体**必须同步挂上 runtime，
            # 否则下一 tick 它们不在引擎的驱动名单里（`_active_organism_ids`
            # 只遍历 `_organisms`）—— 世界会显示"活着但从不行动"，
            # 而 `_assert_population_attached()` 会在下次 create/resume 时炸。
            self._attach_new_births()
        return self.tick

    def _attach_new_births(self) -> list[str]:
        """把世界里**活着但没有 runtime** 的个体挂上（繁殖产出的孩子）。

        返回本次新挂的 organism_id 列表（稳定序）。

        ## 与 `resume_all_organisms()` 的分工

        - `resume_all_organisms()`（create/resume 时调一次）：从 `life_trace`
          **读回 history** 再挂 —— 那是"接续上一段"。
        - 本方法（每 tick 调）：新个体**没有任何历史**（刚出生），
          history 为空就是正确的，所以直接建 runtime，不走 trace 读取。

        两条路径都不给 child 灌 history —— 它的历史确实不存在。
        这不是"漏了恢复"，是"它还没有过去"。
        """
        if self._engine is None or self._env is None:
            return []
        if not self.attach_new_births:
            return []
        st = self._env.state
        attached = {rt.organism_id for rt in self._engine.organisms}
        fresh = [oid for oid, rec in st.organisms.items()
                 if rec.alive and oid not in attached]
        if not fresh:
            return []
        from bridge.loop import runtime_from_trace

        for oid in fresh:
            rt = runtime_from_trace(
                self._env, oid, (),
                policy=self.child_policy, max_history=8)
            self._engine.attach_organism(rt)
        return fresh

    def snapshot(self) -> Path:
        """显式落一个快照，返回路径。用于「跑完 → 停 → 下个进程恢复」。"""
        if self._engine is None or self._env is None:
            raise WorldSessionError("会话没有世界")
        self._engine._flush()          # 事件先落盘，再快照 —— 保证两者一致
        return self._engine.snapshots.save(self._env)

    def stop(self) -> None:
        """停止：**flush + 关文件**，但**不删目录**。

        这就是 Stage 1 与 `tempfile` 的根本区别：世界在磁盘上活下来。
        """
        if self._engine is not None:
            self._engine.close()
        self.status = SessionStatus.STOPPED

    def fingerprint(self) -> str:
        """世界指纹。**不含墙上时钟**，可跨进程比对。"""
        return self.env.fingerprint()

    def __enter__(self) -> "WorldSession":
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.status is SessionStatus.RUNNING:
            self.stop()


def _latest_snapshot(root: Path) -> Path | None:
    """`snapshot/` 下 tick 最大的那个。文件名是 `tick_%08d.pkl`，字典序即 tick 序。"""
    d = root / "snapshot"
    if not d.is_dir():
        return None
    items = sorted(d.glob("tick_*.pkl"))
    return items[-1] if items else None


def _resolve_config(cfg: "SoftEnvConfig") -> dict[str, Any]:
    """把生效的环境配置序列化成 `config/resolved.yaml` 的内容。

    ★ **取不到就抛，不返回 None。** 早先这里写的是
    `cfg.to_dict() if hasattr(cfg, "to_dict") else None` —— 而 `SoftEnvConfig`
    根本没有 `to_dict`，于是 `resolved.yaml` **从来没被写出来**，
    调用方还以为登记成功了。这正是契约 §14 要的那份「跑的时候配置长什么样」。
    """
    from dataclasses import asdict, is_dataclass

    if is_dataclass(cfg):
        return asdict(cfg)
    if callable(getattr(cfg, "to_dict", None)):
        return dict(cfg.to_dict())
    raise WorldSessionError(
        f"无法序列化环境配置 {type(cfg).__name__}：既不是 dataclass 也没有 to_dict()。"
        f"拒绝静默跳过 —— resolved.yaml 是实验身份的一部分。")


def _with_snapshot_every(engine_cfg: "EngineConfig | None",
                         snapshot_every: int) -> "EngineConfig":
    """把会话级的 `snapshot_every` 注入引擎配置。

    ★ 早先这里漏了：`create(snapshot_every=10)` 只写进 manifest，
    **引擎仍用默认 0 → 一个快照都不落**，而 manifest 上写着 10。
    配置写了但没生效 = 静默失败，必须在这里收紧。
    """
    from dataclasses import replace
    from simulation.engine import EngineConfig

    base = engine_cfg if engine_cfg is not None else EngineConfig(durable=True)
    return replace(base, snapshot_every=int(snapshot_every))


__all__ = [
    "SessionStatus",
    "WorldSession",
    "WorldSessionError",
]
