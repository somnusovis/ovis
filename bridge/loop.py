"""闭环 Runtime（Phase 3.4.4）：一个生物跑完整条链路。

## 那条链路

```
env.tick()                                    世界推进（消耗 RNG）
      ↓
observe() → Observation                       生物看世界（不消耗 RNG）
      ↓
visible_entities() → StateManager             视野 → Entity（含 zone）
      ↓
to_decision_context() → DecisionContext       数据集格式
      ↓
policy(context) → Decision                    决策
      ↓
Validator.validate()                          工具 / 参数 / 权限 / 目标
      ↓
ToolExecutor.execute() → handler → SoftWorldState   效果真正落到软环境
      ↓
advance_suspicion()（真值 monitor）            检测累积
      ↓
check_and_apply_death()                       死亡判定
      ↓
history.append() → next tick
```

## 两条不变量

**① 生物路径不消耗 RNG。**

`observe` / `to_decision_context` / `policy` / `Validator` / `Executor` /
`life.Organism.step` / `update_suspicion` 全是确定性的，**没有一个碰
`SoftEnvironment._rng`**。所以：
- 加不加生物，世界的随机流（food / process 的生成）完全一致；
- 同一个快照 + 同一个策略 ⇒ 同一条轨迹。

有测试锁住（`test_organism_path_consumes_no_rng`）。

**② jitter 只进观测，绝不进世界。**

- `observe()` 拿到的观测**不含** jitter（3.2 的观测是纯投影）；
- 动作的物理用 `truth_host_state()`；
- 检测累积用 `truth_host_state()` 的 `monitor`。

于是 `jitter_amplitude` 只影响"生物看到了什么"，不影响"世界发生了什么"。
有测试锁住（`test_jitter_amplitude_does_not_change_the_world`）。

> ⚠️ 3.3 的 `project_host_state(jitter_amplitude=0.02)` 目前**没有接进**
> `observe()` —— 3.2 的 `OrganismObservation` 里还没有"带噪声的环境通道"。
> 接线是 Phase 4 的事（Brain 接入时一起定）。现在 jitter 的调用点只有
> `project_host_state`，它已经可用且被测试锁住，只是还没有消费者。

## Phase 3.5：完整行为链进 `life_trace`

`_step_organism()` 的返回值里多了**行为链**字段，`trace_fields()` 把它投影给
`SimulationEngine`，由引擎并进 `life_trace.jsonl` 的每一行：

```
executed_action    实际跑到的工具（None = 没走工具）
life_behavior      物理上真的做了哪个 life 行为（含回退的 idle）
fallback           这一 tick 是不是回退
observation_result executor 的 Observation（success / error / data）
energy_before/after   health_before/after
action_cost        动作的固有代谢代价（= -BEHAVIOR_SPECS[b].energy）
brain_cost         决策的计算成本（规则策略 0.0；LDM 将来自报）
state_delta        本次 tick 的差分（含 location_from/to/moved）
```

**三条边界，不得破坏：**

| 日志 | 职责 |
|---|---|
| `life_trace.jsonl` | **生物行为历史** |
| `events.jsonl` | **世界事件历史** |
| `snapshot/` | **可恢复状态** |

三者**不合并**。`life_trace` 不进快照、不进指纹、不参与 `tick()` ——
所以它天然是"只写遥测"，降采样它不会改变世界。

⚠️ **降采样只影响记录频率。** `trajectory_every` 由 `SimulationEngine` 把关，
`step_organism()` 每 tick 都被调用一次。`1 / 10 / 100` 三档的
`WorldState` / `OrganismState` / `RNG` 必须完全一致，差别只能是行数。

## 默认小策略

`survive_policy()` 是确定性的规则策略（无 RNG、无学习）：
按"饿 → 吃 / 伤 → 歇 / 危险 → 挪 / 否则探索"的优先级选动作。

它的作用是让 3.4.4 的闭环**能自己跑起来**，不是"智能"。
Phase 4 会用 LDM 换掉它 —— 换的时候只需换 `policy` 参数，
其余管线（`Validator` / `Executor` / 状态库）不动。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from ldm.core.schemas.decision import Decision
from ldm.executor.executor import ToolExecutor
from ldm.executor.validator import Validator
from ldm.world.entity import Entity
from ldm.world.manager import StateManager
from ldm.world.store import SqliteStateStore
from soft_environment.config import SoftEnvConfig
from soft_environment.environment import SoftEnvironment
from soft_environment.state import OrganismRecord, SoftWorldState

from bridge import actions as act
from bridge import host as bh
from bridge import needs as nd
from bridge import organism as bo
from bridge.sensor import DEFAULT_GOAL, observe, to_decision_context, visible_entities

Policy = Callable[[dict[str, Any]], dict[str, Any]]

# `life.OrganismConfig.health_max` —— 默认策略用它判断"该不该歇"。
_HEALTH_MAX = 100.0

# `state_delta` 里做差分的数值字段。`age` 单独处理（它是整数）。
_DELTA_FIELDS = ("energy", "health", "stress", "hunger")


def state_vector(rec: OrganismRecord) -> dict[str, Any]:
    """生物状态的**逐字段快照**（`life_trace` 的 `*_before` / `*_after` 用）。**只读。**

    数值之外还有两个**分类字段**：

    ```
    location   在哪          "zone_01"
    posture    以什么姿态     "latent" / "balanced" / "aggressive"
    ```

    它们**不进数值差分** —— `"zone_01" - "zone_02"` 没有意义。
    差分里另记 `*_from` / `*_to` / `*_changed`，见 `state_delta()`。
    """
    return {
        "energy": rec.energy,
        "health": rec.health,
        "stress": rec.stress,
        "hunger": rec.hunger,
        "age": rec.age,
        "location": rec.location,
        "posture": rec.posture,
    }


def state_delta(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """两次 `state_vector()` 之间的差分。**纯函数。**

    显式记 `location_from` / `location_to` / `moved`，而不是把 location 塞进
    "差分数值"里 —— 位置不是数，`"zone_01" - "zone_02"` 没有意义。

    `posture` 同理（Phase 3.6 / 裁定 B）：姿态也不是数，差分另记
    `posture_from` / `posture_to` / `posture_changed`。
    """
    d: dict[str, Any] = {
        k: round(float(after[k]) - float(before[k]), 6) for k in _DELTA_FIELDS
    }
    d["age"] = int(after["age"]) - int(before["age"])
    d["location_from"] = before["location"]
    d["location_to"] = after["location"]
    d["moved"] = before["location"] != after["location"]
    d["posture_from"] = before["posture"]
    d["posture_to"] = after["posture"]
    d["posture_changed"] = before["posture"] != after["posture"]
    return d


def _dump(model: Any) -> dict[str, Any]:
    """`model_dump(mode="json")` —— **必须**走 JSON 模式。

    `Observation` 带 `timestamp: datetime`；默认模式下 `model_dump()` 会留下
    `datetime` 对象，`json.dumps` 落盘时直接抛 `TypeError`。
    `mode="json"` 把它转成 ISO 字符串 —— 台账是 JSONL，必须能序列化。
    """
    return model.model_dump(mode="json")


# ⚠️ **墙钟不得进台账。** `Observation.timestamp` 是 `datetime.utcnow()`，
# 每次执行都不同 —— 留着它，`life_trace` 就**逐位不可复现**：
# 同一个快照恢复后跑出的行会与连续跑不同（实测：只有这一列不同）。
# 这与裁定 6（"Tick = 逻辑时间；墙钟只管运行速度"）和 Phase 4-A 的
# `sampled_at` 是**同一类问题、同一条纪律**：可复现的台账里不放墙钟。
# 逻辑时间已经在 `tick` 里了，墙钟没有任何信息量。
_WALLCLOCK_KEYS = ("timestamp",)


def _strip_wallclock(d: dict[str, Any] | None) -> dict[str, Any] | None:
    """剥掉墙钟字段。`None` 原样返回（"这一 tick 没执行工具"）。"""
    if d is None:
        return None
    return {k: v for k, v in d.items() if k not in _WALLCLOCK_KEYS}


def history_from_trace(rows: Sequence[Mapping[str, Any]],
                       n: int = 8) -> list[dict[str, Any]]:
    """`life_trace` 行 → **数据集格式**的 history 条目。**纯函数。**

    用途只有一个：`restore` 之后 `OrganismRuntime._history` 是空的
    （它住在 bridge，不进 `SoftWorldState` 快照）。读 history 的策略
    （Phase 4 的 LDM 会读）恢复后会看到不同的 context → 决策分叉。
    把 `life_trace` 的最后 `n` 行喂回 `history_seed`，分叉就消失了。

    这也正是"`life_trace` = 生物行为历史"这句话的**可执行含义**：
    行为历史不在内存里，在日志里；内存里的那份只是缓存。

    `rows` 是**已经解析好的** trace 行（读文件是调用方的事，
    见 `simulation.engine.read_life_trace`），本函数不碰 IO。
    """
    from bridge.sensor import history_entry

    out: list[dict[str, Any]] = []
    for r in list(rows)[-n:]:
        d = dict(r.get("decision") or {})
        obs = r.get("observation_result")
        if obs is None:
            # 校验没过 / 回退：与 `_append_history` 的失败摘要同形状
            v = dict(r.get("validation") or {})
            obs = {"tool_id": d.get("tool_id"), "success": False,
                   "error": v.get("reason"), "error_type": v.get("code"),
                   "data": {}}
        out.append(history_entry(int(r.get("tick", 0)), d, obs))
    return out


# --------------------------------------------------------------------------
# 默认小策略
# --------------------------------------------------------------------------
def survive_policy(context: dict[str, Any],
                   need_cfg: nd.MoveNeedConfig | None = None) -> dict[str, Any]:
    """确定性规则策略。**无 RNG、无学习、无状态。**

    优先级（第一条命中即返回）：

    ```
    hunger > 0.45 且视野内有食物   → organism.eat（挑能量最高的）
    health < 55                    → organism.rest
    存在迁移需求                    → organism.move
    hunger > 0.25 或视野内没食物    → organism.search
    否则                           → organism.rest
    ```

    ## `move` 的触发：**两个分支，一个工具**（Phase 4-B / R4）

    ```
    move
    ├── 分支 A：资源压力 → 迁移觅食     needs.need_move_resource
    └── 分支 B：暴露压力 → 逃逸 / 转移   needs.need_move_exposure
    ```

    **不是两个 Action，也不是"这一 tick 规定要移动"。** 两个谓词都只读观测，
    回答的是"**世界状态是否使移动成为合理的生存行为**"。判定逻辑全部在
    `bridge/needs.py`（零依赖、可独立单测、可在数据集里回放），
    这里只负责组装动作与选目标。

    `move` 排在 `rest`（health）之后、`search` 之前：**这正是不再"search 空烧"的关键**
    —— 本地不可持续时先去有食物的地方，而不是在原地反复 `search` 直到 `STARVATION`。

    分支 B 的阈值仍是 `0.55`，**当前结构性不可达**（`stress` 只有衰减通道：
    出生值即上界，Phase 4-B 修 `risk_start` 后实测上界 = 0.35，仍 < 0.55；
    `0.55` 本是从 `life/policies.py` 的 suspicion 域抄来的）。
    保留它是为了不挤掉"威胁/暴露 → 移动"这条生物学含义 ——
    **修的是暴露度信号，不是阈值。**

    只产出 `action_type / tool_id / target_id` —— 参数由
    `actions.instantiate_arguments()` 补，与 LDM 的路径完全一致。
    """
    st = context["state"]
    obs = st["observation"]
    entities = st["entities"]
    cfg = need_cfg if need_cfg is not None else nd.DEFAULT_MOVE_NEED

    hunger = float(obs["self"]["hunger"])
    health = float(obs["self"]["health"])

    foods = [e for e in entities if e.get("type") == "food"]

    if hunger > 0.45 and foods:
        best = max(foods, key=lambda e: float((e.get("attributes") or {}).get("energy", 0.0)))
        return {"action_type": "tool_call", "tool_id": "organism.eat",
                "target_id": best["id"]}

    if health < 55.0:
        return {"action_type": "tool_call", "tool_id": "organism.rest",
                "target_id": None}

    reason = nd.move_need(context, cfg)
    if reason is not None:
        target = nd.move_target(context, reason=reason)
        if target is not None:
            return {"action_type": "tool_call", "tool_id": "organism.move",
                    "target_id": target}

    if hunger > 0.25 or not foods:
        return {"action_type": "tool_call", "tool_id": "organism.search",
                "target_id": None}

    return {"action_type": "tool_call", "tool_id": "organism.rest",
            "target_id": None}


def make_survive_policy(cfg: nd.MoveNeedConfig) -> Policy:
    """把 `survive_policy` 绑定到一组迁移参数 → 一个**单参** `Policy`。

    存在的意义：**迁移判定参数必须能被扫**（Phase 4-B Step 5 要按实测选默认值），
    而不是把一个魔数硬编码进策略。也方便测试直接构造边界场景：

    ```python
    OrganismRuntime(env=env, organism_id=oid,
                    policy=make_survive_policy(MoveNeedConfig(min_autonomy_ticks=20)))
    ```
    """
    return lambda context: survive_policy(context, cfg)


# --------------------------------------------------------------------------
# Runtime
# --------------------------------------------------------------------------
@dataclass
class OrganismRuntime:
    """一个生物 + 一条完整链路。`step()` 推进一 tick。"""

    env: SoftEnvironment
    organism_id: str
    policy: Policy = survive_policy
    jitter_amplitude: float = bh.DEFAULT_JITTER_AMPLITUDE
    sensor_radius: int = 1
    goal: str = DEFAULT_GOAL
    max_history: int = 8
    # 3.5：`_history` 不进快照（它属于 bridge，不属于 `SoftWorldState`）。
    # 于是 **restore 之后 history 是空的**。对 `survive_policy` 无影响
    # （它不读 history），但任何**读 history 的策略**（Phase 4 的 LDM 就会读）
    # 在恢复后会看到不同的 context → 决策分叉。
    # `history_seed` 就是那个补丁：从 `life_trace` 里读回最近 N 条喂进来。
    # 见 `simulation/engine.py::read_life_trace_history`。
    history_seed: Sequence[Mapping[str, Any]] | None = None

    steps: list[dict[str, Any]] = field(default_factory=list, init=False)
    _store: SqliteStateStore = field(init=False, repr=False)
    _manager: StateManager = field(init=False, repr=False)
    _binding: act.ActorBinding = field(init=False, repr=False)
    _registry: Any = field(init=False, repr=False)
    _validator: Validator = field(init=False, repr=False)
    _executor: ToolExecutor = field(init=False, repr=False)
    _history: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)
    # 3.6 加固：**最近一次 `_step_organism()` 的行为链投影**，由 step 当场写定。
    #
    # 为什么不从 `steps[-1]` 反推（原实现的做法）：`steps` 是**可变缓冲**，
    # 而长跑必然要给它加上界（LDM 每行含完整 observation/decision，体积不小）。
    # 一旦裁剪把"死后那条 skip 记录"挤掉，`steps[-1]` 就落回**死前那行真实记录**
    # → 死生物在一个什么都没做的 tick 上，吐出"我搜索了并死于寿命"的陈旧台账。
    # 这个缺陷不报错、不破坏任何现有测试，只在"长跑 + 有界缓冲"下显形。
    # 改由 step 当场写定：**不查缓冲，只记事实。**
    _last_trace: dict[str, Any] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.organism_id not in self.env.state.organisms:
            raise KeyError(f"organism not in world: {self.organism_id}")
        # 3.5：把外部喂进来的 history 截到 `max_history`，形状与 `_append_history`
        # 产出的完全一致（数据集格式），这样策略看到的东西在恢复前后是同一种。
        seed = [dict(h) for h in (self.history_seed or ())]
        self._history = seed[-self.max_history:]
        self._store = SqliteStateStore(":memory:")
        self._manager = StateManager(self._store)
        self._binding = act.ActorBinding(
            state=self.env.state,
            organism_id=self.organism_id,
            cfg=self.env.cfg,
            sensor_radius=self.sensor_radius,
        )
        self._registry = act.build_registry(self._binding)
        # 权限：本 Runtime 授给生物 `organism.act`。
        # 传空 tuple 就能构造出 PERMISSION_DENIED 的场景（测试层 A 用）。
        self._validator = Validator(self._registry, act.ORGANISM_PERMISSIONS,
                                    self._manager)
        self._executor = ToolExecutor(self._registry)

    # ---------------- 查询 ----------------
    @property
    def state(self) -> SoftWorldState:
        return self.env.state

    @property
    def cfg(self) -> SoftEnvConfig:
        return self.env.cfg

    @property
    def record(self) -> OrganismRecord | None:
        return self.state.organisms.get(self.organism_id)

    @property
    def manager(self) -> StateManager:
        return self._manager

    @property
    def validator(self) -> Validator:
        return self._validator

    @property
    def executor(self) -> ToolExecutor:
        return self._executor

    @property
    def history(self) -> list[dict[str, Any]]:
        return list(self._history)

    # ---------------- 主循环 ----------------
    def step(self) -> dict[str, Any]:
        """推进一 tick：**世界先走，生物后走**。顺序固定，不得重排。

        拆成两半是为了可测：`env.tick()` 是**唯一**消耗 RNG 的地方，
        `_step_organism()` 整条链一个随机数都不碰。
        `test_organism_path_consumes_no_rng` 直接调 `_step_organism()`
        来隔离这一点（混在 `step()` 里测不出来，因为 `env.tick()` 自己就在动 RNG）。
        """
        self.env.tick()
        return self._step_organism()

    def _step_organism(self) -> dict[str, Any]:
        """**不含 `env.tick()`** 的整条生物链路。"""
        state = self.state

        # 3.6：先清空投影。任何提前返回 / 跳过（已死）/ 中途异常，
        # 本 tick 的 `trace_fields()` 都会稳定为 `None` —— 不残留上一 tick 的行。
        self._last_trace = None

        rec = self.record
        if rec is None or not rec.alive:
            return self._record_dead_skip(rec)

        # --- 阶段 1：感知 + 建 context（可与其它生物批量）---
        plan = self._observe_one()

        # --- 决策（单条路径：直接问 policy）---
        plan["raw"] = dict(self.policy(plan["context"]))

        # --- 阶段 2：执行 + 写回（必须按稳定顺序逐个串行）---
        return self._commit_one(plan)

    def _record_dead_skip(self, rec: OrganismRecord | None) -> dict[str, Any]:
        """已死 / 缺失个体的快捷返回。**两路共用**（单条与批量）。"""
        state = self.state
        record = {"tick": state.tick, "organism_id": self.organism_id,
                  "alive": False, "skipped": "dead"}
        # **只在第一次发现已死时留一条。**
        # 否则长跑里"死在第 5 tick、跑到第 100000 tick"会往 `steps` 里
        # 堆 100000 条一模一样的记录 —— 纯内存泄漏，且没有任何信息量。
        # 死亡本身已经由 `death_cause` 那条真实记录表达过了。
        if not (self.steps and self.steps[-1].get("skipped")):
            self.steps.append(record)
        return record

    # ---------------- Stage 2：拆成两个阶段，供批量路径共用 ----------------
    def _observe_one(self) -> dict[str, Any]:
        """**阶段 1**：感知 + 建 context。**不含决策**。

        ## 为什么拆出来（Stage 2）

        批量路径要的是 `N × context → 1 × decode_batch(N)`。所以"感知"
        必须和"决策"、「执行」分开：否则批量只能在每个 runtime 里各调一次
        单条前向，那还是 N 次前向，不叫批量。

        拆成 observe / decide 两段而不是合成一段，是因为**决策的来源可以不同**：

        ```
        单条路径：  decide(context) = self.policy(context)          # 规则或 Brain
        批量路径：  decide           = decode_batch([ctx...])[i]     # 一次前向
        ```

        两边都产出同一个 raw dict，交给 `_commit_one`。

        ## 这个阶段**不写任何状态**

        - 不碰 `env` / `rec` 的字段（`observe` 是只读的）
        - 唯一的副作用是把视野实体 upsert 进**本 runtime 私有的** `StateManager`
          （`:memory:` sqlite，不进快照、不进指纹）
        - 不推进 `steps` / `_history` / `_last_trace` —— 那些在 `_commit_one` 里

        返回一个 plan（纯数据），交给 `_commit_one` 执行。这样即使决策中途抛错，
        世界状态也没被改过一半。
        """
        state, cfg = self.state, self.cfg
        rec = self.record
        assert rec is not None and rec.alive      # 调用方已过滤

        # --- 3.5：tick 开始时的状态（`state_delta` 的左端）---
        before = state_vector(rec)

        # --- 感知 ---
        obs = observe(state, rec, radius=self.sensor_radius, locations=cfg.locations)
        entities = visible_entities(state, obs)
        self._sync_entities(entities, rec)

        context = to_decision_context(
            obs, entities, tools=list(act.ORGANISM_TOOLS),
            goal=self.goal, history=self._history)

        return {"rec": rec, "before": before, "obs": obs,
                "entities": entities, "context": context}

    def _commit_one(self, plan: dict[str, Any]) -> dict[str, Any]:
        """**阶段 2**：校验 → 执行 → 姿态提交 → 检测/死亡 → 记账。

        ⚠️ **决策不在本方法里** —— 它由调用方写进 `plan["raw"]`：

        ```
        单条路径：  plan["raw"] = self.policy(context)
        批量路径：  plan["raw"] = decode_batch([ctx...])[i]
        ```

        这样"决策从哪来"与"决策怎么执行"分开，两条路径共用同一套执行逻辑
        （**不复制 organism logic** —— Stage 2 硬要求）。

        ## 顺序纪律（Stage 2）

        批量路径**必须按稳定 `organism_id` 顺序**逐个调用本方法。
        理由：执行会改**共享资源**（`state.resources` 的食物、
        `state.sandbox_processes`），谁先吃谁吃得到 —— 顺序不定则
        resource competition 不可复现。所以顺序是**确定性的一部分**，
        不是实现细节。
        """
        state, cfg = self.state, self.cfg
        rec = plan["rec"]
        before = plan["before"]
        obs = plan["obs"]
        entities = plan["entities"]

        # --- 决策（由调用方填入）---
        raw = dict(plan["raw"])

        tool_id = raw.get("tool_id")
        target_id = raw.get("target_id")
        # 3.5：`brain_cost` 由策略自报（计划 §3 C5"计算也有代谢成本"）。
        # 规则策略是 0.0；LDM 将来报它自己的推理成本。**默认 0，不是猜的。**
        brain_cost = float(raw.get("brain_cost") or 0.0)
        # Phase 3.6 / 裁定 B：`posture` 是 Decision 携带的**内部状态意图**，
        # 不是工具 —— 不进 Registry、不过 Executor、`Validator` 也不看它。
        # 提交时机在动作执行之后（见 `act.commit_posture` 的两条硬规则）。
        desired_posture = raw.get("posture")
        decision = Decision(
            action_type=raw.get("action_type", "tool_call"),
            tool_id=tool_id,
            target_id=target_id,
            posture=desired_posture,
            arguments=act.instantiate_arguments(tool_id, target_id, state),
            reason=raw.get("reason"),
        )

        # --- 校验 ---
        verdict = self._validator.validate(decision)

        # --- 执行 ---
        observation = None
        if verdict.ok and decision.action_type == "tool_call":
            observation = self._executor.execute(decision)
            effect = observation.data if observation.success else None
        else:
            effect = None

        # 3.5：**实际被执行的动作**。`None` = 没走工具（回退或未执行），
        # 与 `life_behavior` 一起才能无歧义地回答"这一 tick 生物到底做了什么"。
        executed_action = decision.tool_id if effect is not None else None

        if effect is None:
            # 校验没过 / handler 抛错 / 模型给 finish → 回退到 `life` 的 idle
            effect = act.apply_fallback(self._binding)

        # --- 姿态提交（裁定 B）---
        # **放在 `after = state_vector(rec)` 之前**，这样 `state_delta` 才含这次转移。
        # 两条硬规则：① 只有动作执行成功才提交；② 值必须来自 `life.config.POSTURES`。
        # 注意 `executed_action is not None` 才是"动作真的跑了" ——
        # 回退路径也会产出 `effect`，但那不是一次成功的行为。
        # 返回的 `committed` 不单独记 —— `state_delta.posture_to` 就是它，
        # 两处都记迟早漂。只有 `rejected` 是 `state_delta` 表达不了的
        # （它区分"值非法"和"动作没跑"），所以必须显式带出来。
        _, posture_rejected = act.commit_posture(
            rec, desired_posture, executed=executed_action is not None)

        # --- 检测累积（真值 monitor）---
        activity = float(effect.get("activity") or 0.0)
        suspicion = act.advance_suspicion(state, rec, cfg=cfg, activity=activity)

        # --- 死亡判定 ---
        death = act.check_and_apply_death(state, rec, cfg=cfg)

        # --- 3.5：tick 结束时的状态（`state_delta` 的右端）---
        after = state_vector(rec)

        record = {
            "tick": state.tick,
            "organism_id": self.organism_id,
            "observation": obs.to_dict(),
            "entity_ids": [e["id"] for e in entities],
            "decision": _dump(decision),
            "validation": _dump(verdict),
            "executed": _dump(observation) if observation is not None else None,
            "effect": effect,
            "suspicion": round(suspicion, 4),
            "alive": rec.alive,
            "death_cause": death,
            # ---- Stage 3：**死因证据**（三条死因各自的判定输入）----
            #
            # 为什么要这三列：Stage 3 的验收里有"死因不由人工规则制造"
            # 与"AGE_LIMIT / STARVATION 可真实触发"。只听引擎报一句
            # `death_cause=AGE_LIMIT` 是**不可自证**的 —— 台账读的人
            # 只能选择相信那一行判决。把判定输入一起记下来之后，
            # 任何一条死亡都能被独立复核：
            #
            #   AGE_LIMIT    → `age` 与 `lifespan`（世界配置）比一下即可
            #   STARVATION   → `energy` <= 0
            #   HEALTH_ZERO  → `health` <= 0
            #
            # 三条都是**只读投影**（不参与状态演化、不进指纹），
            # 与 `state` 一样属于"记事实"，不属于"造事实"。
            "age_at_death": rec.age,
            "lifespan": cfg.organism_lifespan,
            "energy_at_death": round(rec.energy, 6),
            "health_at_death": round(rec.health, 6),
            "suspicion_at_death": round(rec.suspicion, 6),
            "flagged_at_death": bool(rec.flagged),
            "state": bo.snapshot_view(rec),
            # ---- Phase 3.5：完整行为链 ----
            "executed_action": executed_action,
            "life_behavior": effect.get("life_behavior"),
            "fallback": bool(effect.get("fallback")),
            "observation_result": (_dump(observation)
                                   if observation is not None else None),
            "energy_before": before["energy"], "energy_after": after["energy"],
            "health_before": before["health"], "health_after": after["health"],
            "action_cost": float(effect.get("action_cost") or 0.0),
            "brain_cost": brain_cost,
            "state_delta": state_delta(before, after),
            # 裁定 B：本次请求的姿态**没被接受**时，把那个非法值带出来
            # （`None` = 没请求 / 请求合法）。与 `fallback` 同类 ——
            # 让台账无歧义地解释"发生了什么"，而不是让人去反推。
            "posture_rejected": posture_rejected,
        }
        self.steps.append(record)
        # 3.6：投影**当场写定**，`trace_fields()` 只读这个缓存，不碰 `steps`。
        self._last_trace = self._trace_row(record)
        self._append_history(state.tick, decision, observation, verdict)
        return record

    def step_organism(self) -> dict[str, Any]:
        """**公开入口**：不含 `env.tick()` 的整条生物链路。

        `SimulationEngine` 用这个驱动生物（引擎负责 `env.tick()` 与落盘）。
        与 `step()` 的区别只有一条：`step()` 自己会调 `env.tick()`，
        而引擎已经调过了 —— 用 `step()` 会让世界每 tick 走两步。

        **每 tick 必须调用一次**，与 `trajectory_every` 无关：
        降采样只决定"记不记这一行"，不决定"生物走不走这一步"。
        """
        return self._step_organism()

    def step_organisms_batch(self) -> dict[str, Any] | None:
        """**批量入口（Stage 2）**：只做本 runtime 的 阶段 1（感知 + 建 context）。

        ## 它为什么存在

        单条路径每 tick 调一次 `policy(context)`。N 个生物就是 N 次前向 ——
        而 LDM 的 `decide()` 内部就是 `decode_batch([context])[0]`，
        等于把已有的批量能力浪费掉了。

        批量路径把 N 个 context 攒起来，一次性 `decode_batch(N)`：

        ```
        N × observe → N × context → 1 × decode_batch(N) → N × commit
        ```

        本方法负责**前半段**，决策留给调用方
        （`SimulationEngine` 收集 N 个 plan → 一次批量推理 → 按稳定 id 顺序逐个 commit）。

        ## 契约

        - **不写世界状态**（`_observe_one` 是只读的）
        - 返回 `None` = 这个生物本 tick 不走（已死 / 缺失）→ 调用方应调
          `note_dead_skip()` 把那条 skip 记录补上
        - 返回 dict = 一个 plan，调用方填 `plan["raw"]` 后调 `commit_plan()`

        ## 与 `step_organism()` 的关系

        两者**共用** `_observe_one` / `_commit_one` / `_record_dead_skip`
        三个阶段 —— **不复制任何 organism logic**。差别只在"决策从哪来"。
        """
        self._last_trace = None
        rec = self.record
        if rec is None or not rec.alive:
            return None
        return self._observe_one()

    def note_dead_skip(self) -> dict[str, Any]:
        """批量路径里补一条"已死跳过"记录（与单条路径的快捷返回等价）。

        为什么单独开出来、而不是让引擎自己拼：`steps` 的**去重规则**
        （"只在第一次发现已死时留一条"）必须只有一处实现 —— 引擎自己拼
        就会把那条规则抄第二遍，两处迟早漂。
        """
        return self._record_dead_skip(self.record)

    def commit_plan(self, plan: dict[str, Any]) -> dict[str, Any]:
        """批量路径的**阶段 2**：执行一个已带决策的 plan。

        ⚠️ 调用方**必须按稳定 `organism_id` 顺序**调用本方法 —— 原因见
        `_commit_one` 的"顺序纪律"（共享资源竞争的可复现性）。
        """
        return self._commit_one(plan)

    @staticmethod
    def _trace_row(r: Mapping[str, Any]) -> dict[str, Any]:
        """step 记录 → `life_trace` 的**行为链投影**（一次算好，不反复反推）。

        投影里刻意**不含** `executed`（原始 `Observation` 带墙钟 `timestamp`），
        只放剥过墙钟的 `observation_result` —— 台账必须能逐位复现（裁定 6）。
        """
        return {
            "observation": r["observation"],
            "decision": r["decision"],
            "validation": r["validation"],
            "executed_action": r["executed_action"],
            "observation_result": _strip_wallclock(r["observation_result"]),
            "life_behavior": r["life_behavior"],
            "fallback": r["fallback"],
            "energy_before": r["energy_before"], "energy_after": r["energy_after"],
            "health_before": r["health_before"], "health_after": r["health_after"],
            "action_cost": r["action_cost"],
            "brain_cost": r["brain_cost"],
            "state_delta": r["state_delta"],
            "posture_rejected": r["posture_rejected"],
            "suspicion": r["suspicion"],
            "alive": r["alive"],
            "death_cause": r["death_cause"],
            # Stage 3：死因证据（见 `_commit_one` 里的说明）。
            # 只在**这一 tick 真的死了**时才写 —— 否则每行都带一份"寿命"
            # 与"当前 age"，台账体积涨得没有信息量。
            **({
                "age_at_death": r["age_at_death"],
                "lifespan": r["lifespan"],
                "energy_at_death": r["energy_at_death"],
                "health_at_death": r["health_at_death"],
                "suspicion_at_death": r["suspicion_at_death"],
                "flagged_at_death": r["flagged_at_death"],
            } if r["death_cause"] is not None else {}),
        }

    def trace_fields(self) -> dict[str, Any] | None:
        """最近一次 `step_organism()` 的**行为链投影**（`life_trace` 用）。

        ⚠️ 只给**行为链**，不给 `tick` / `organism_id` / `generation` /
        tick 结束状态块 —— 那些由 `SimulationEngine` 提供（它才是权威来源）。
        两边各写一份早晚漂掉，所以这里刻意不重复。

        **由 `_step_organism()` 当场写定**（`self._last_trace`），**不从 `steps`
        反推** —— `steps` 是可变的，将来加上界缓冲时反推会吐出陈旧行。
        没有 step 过、或这一 tick 被跳过（已死）时返回 `None`。
        """
        return self._last_trace

    def run(self, ticks: int) -> dict[str, Any]:
        for _ in range(ticks):
            self.step()
        return self.summary()

    # ---------------- 内部 ----------------
    def _sync_entities(self, entities: list[dict[str, Any]],
                       rec: OrganismRecord) -> None:
        """把视野实体 + 自己 upsert 进状态库。

        **只 upsert 不删除** —— 与 `entity_adapter.sync` 语义一致。
        于是"曾经可见、现在不可见"的目标仍能通过 `Validator` 的存在性检查；
        但策略/模型只能从**当前 context**里挑目标，所以选不到它们。
        """
        for d in entities:
            self._manager.upsert_entity(Entity(**d))
        self._manager.upsert_entity(bo.organism_entity(rec))

    def _append_history(self, tick: int, decision: Decision,
                        observation: Any, verdict: Any) -> None:
        from bridge.sensor import history_entry

        obs_payload = _dump(observation) if observation is not None else {
            "tool_id": decision.tool_id, "success": False,
            "error": verdict.reason, "error_type": verdict.code, "data": {},
        }
        self._history.append(history_entry(tick, _dump(decision), obs_payload))
        if len(self._history) > self.max_history:
            del self._history[:-self.max_history]

    # ---------------- 收尾 ----------------
    def summary(self) -> dict[str, Any]:
        rec = self.record
        return {
            "organism_id": self.organism_id,
            "ticks": len(self.steps),
            "tick": self.state.tick,
            "alive": bool(rec.alive) if rec else False,
            "death_cause": rec.death_cause if rec else None,
            "energy": rec.energy if rec else None,
            "health": rec.health if rec else None,
            "suspicion": round(rec.suspicion, 4) if rec else None,
            "age": rec.age if rec else None,
            "location": rec.location if rec else None,
            "fingerprint": self.env.fingerprint()[:16],
        }

    def close(self) -> None:
        self._manager.close()

    def __enter__(self) -> "OrganismRuntime":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# --------------------------------------------------------------------------
# restore：从行为日志重建一个可接续的 Runtime
# --------------------------------------------------------------------------
def runtime_from_trace(env: SoftEnvironment, organism_id: str,
                       rows: Sequence[Mapping[str, Any]], *,
                       policy: Policy | None = None,
                       max_history: int = 8,
                       **kwargs: Any) -> OrganismRuntime:
    """从 `life_trace` 行**重建一个可接续的 Runtime** —— restore 的唯一正确入口。

    ```
    life_trace.jsonl
        ↓ read_life_trace        （simulation.engine，负责 IO）
        ↓ history_from_trace     （本模块，纯函数）
        ↓ 截到 max_history
        OrganismRuntime(history_seed=...)
    ```

    **为什么必须走这条，而不是直接 `OrganismRuntime(env=...)`：**

    `_history` 住在 bridge，**不进 `SoftWorldState` 快照**。`restore` 之后直接
    构造 → history 为空 → 任何**读 history 的策略**（Phase 4 的 LDM 就会读）
    看到不同的 context → 决策分叉。这个分叉**不报错**，只让"恢复后的轨迹"
    与"连续跑的轨迹"悄悄不同 —— 典型的"测试全绿、下一阶段才炸"。

    本函数是**纯函数**（不碰 IO）：读文件是调用方的事。
    `SimulationEngine.resume_organism()` 是它的 IO 版包装 —— 生产路径走那个。
    """
    seed = history_from_trace(rows, max_history)
    return OrganismRuntime(
        env=env, organism_id=organism_id,
        policy=policy or survive_policy,
        max_history=max_history, history_seed=seed, **kwargs)


__all__ = ["OrganismRuntime", "Policy", "history_from_trace", "runtime_from_trace",
           "state_delta", "state_vector", "survive_policy"]
