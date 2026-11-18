"""Lifecycle coordinator（Stage 3）—— 死亡与繁殖的**唯一调度面**。

## 它解决的问题

Stage 3 之前，这个项目里"生命"只有**出生一次 + 也许死亡**，
而且"繁殖"这件事要么不存在（B 路：`bridge` + `SoftEnvironment` + Brain），
要么存在但没有 Brain（A 路：`life/` + `evolution.py`）。

Stage 3 要的是**统一 tick 链上的生命周期**：

```
出生 ──存活(每 tick 被驱动)──┬─→ 死亡（终态，永久档案）
                            └─→ 繁殖（资格 → 事件 → 新个体）
```

本模块只做**协调**，不自己做任何一件下面的事：

| 事 | 谁做 | 为什么不在这里 |
|---|---|---|
| 判死 | `bridge.actions.check_and_apply_death` | 需要 `life.Organism` 的判定动力学 |
| 摘除 runtime | `SimulationEngine._prune_dead_runtimes` | runtime 是引擎侧概念 |
| 建 `OrganismRecord` | `SoftEnvironment._create_organism` | 世界状态只能由世界写 |
| 建 runtime / 挂 Brain | `simulation` 侧的调用方 | Brain 不负责繁殖（架构铁律） |

## 架构铁律（用户 2026-09-24 定，不得违反）

```
SimulationEngine
        │
        ├── Population view        → WorldState.organisms（历史档案）+ _organisms（活跃 runtime）
        ├── Life runtime           → bridge.loop.OrganismRuntime
        └── Lifecycle coordinator  → 本模块
                ├── death                 （已由 life+bridge+engine 分工落地）
                └── reproduction event    （本模块：资格 + 事件边界）
```

- **不让 `Population` 负责 death** —— 死亡由 `life` 判定、`bridge` 翻译、engine 摘除。
- **不让 `Brain` 负责 reproduction** —— 大脑可以"想"繁殖（按了工具也没用，
  `reproduce → replicate` 未启用），但**繁殖的裁定权在世界侧**。
- **不让 `Environment` 直接创建"智能 child"** —— 世界只会建一个**纯数据**的
  `OrganismRecord`；runtime / policy / brain 一律由 `simulation` 侧决定。

## Stage 3.5 的边界（用户原话）

> 千万不要直接开始 mutation。Stage 3 可增加
> `reproduction eligibility / reproduction event / child creation`，
> 但 child 暂时可以 `generation = parent.generation`、
> `genome = inherited unchanged`、`mutation = OFF`。

所以本模块**没有**：`genome` / `mutation` / `fitness` / `selection`。
child 的 `generation` 与 parent **相同**（克隆语义），血缘靠 `parent_id` 记。
`Generation N → N+1` 是 **Stage 5** 的事。

## 为什么资格判定要是一个**独立可查询**的函数

验收 11：

> reproduction eligibility 可以独立计算

"能独立计算"的意思是：**不跑世界、不发事件、不改状态**，
只拿一个 `OrganismRecord` + 一个 tick 号，就能回答
"它现在符不符合繁殖条件，为什么不符合"。

这件事必须成立，否则：
- 调试时无法区分"没繁殖"是**资格不满足**还是**事件没发出去**；
- 实验设计无法先算"理论上应该有几个孩子"，只能事后看数字对不对 ——
  那就不是验证，是事后解释。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "Birth",
    "BirthPlan",
    "Eligibility",
    "LifecycleCoordinator",
    "ReproductionConfig",
]


# ==========================================================================
# 配置
# ==========================================================================
@dataclass(frozen=True)
class ReproductionConfig:
    """繁殖规则。**默认关闭**（`energy_threshold is None`）= 零影响。

    ⚠️ 默认关闭的理由与 `organism_lifespan` / `abundance_multiplier` 同口径：
    打开它会改变已跑通的实验轨迹，所以它必须是**显式的实验变量**，
    而不是"顺手打开的一个功能"。

    字段全部有明确语义，**没有静默退化**：

    | 字段 | 语义 | 关闭时的值 |
    |---|---|---|
    | `energy_threshold` | 能量达到这个值才具备资格 | `None` = 繁殖关闭 |
    | `min_age` | 最小繁殖年龄（tick） | `0` = 不限 |
    | `cooldown` | 两次繁殖之间的最短间隔（tick） | `0` = 不限 |
    | `max_population` | 世界容量上限（**活**个体数） | `None` = 不限 |
    | `energy_cost` | 产后母亲扣多少能量 | `0.0` = 不扣 |

    ## `cooldown` 为什么按**个体**记而不是全局

    全局冷却会让"谁先生"隐式决定"谁能生"，把个体差异抹平成顺序偏差。
    按个体记（`parent_id → last_birth_tick`）才是"这个生物自己需要恢复"。

    ⚠️ 它是**协调器状态**，不是世界状态 —— 见 `LifecycleCoordinator` 的
    `_last_birth` 及其持久化说明。
    """

    energy_threshold: float | None = None
    min_age: int = 0
    cooldown: int = 0
    max_population: int | None = None
    energy_cost: float = 0.0

    def __post_init__(self) -> None:
        """**响亮地拒绝**自相矛盾的配置（与 `SoftEnvConfig.__post_init__` 同纪律）。

        这些错误的失败方式都是静默的：`energy_threshold=-1` 会让所有个体
        （包括刚出生的）永远具备资格 → 指数爆炸，但**不会报错**；
        `energy_cost` 为负会让繁殖变成"回能量"的作弊。
        """
        if self.energy_threshold is not None and self.energy_threshold <= 0:
            raise ValueError(
                f"reproduction.energy_threshold 必须 > 0 或 None（关闭），"
                f"收到 {self.energy_threshold}。"
                f"设成 <=0 会让所有个体永远具备资格 —— 指数爆炸且不报错。")
        if self.min_age < 0:
            raise ValueError(f"reproduction.min_age 必须 >= 0，收到 {self.min_age}")
        if self.cooldown < 0:
            raise ValueError(f"reproduction.cooldown 必须 >= 0，收到 {self.cooldown}")
        if self.max_population is not None and self.max_population < 0:
            raise ValueError(
                f"reproduction.max_population 必须 >= 0 或 None，收到 {self.max_population}")
        if self.energy_cost < 0:
            raise ValueError(
                f"reproduction.energy_cost 必须 >= 0，收到 {self.energy_cost}。"
                f"负成本 = 繁殖回能量，是作弊不是规则。")

    @property
    def enabled(self) -> bool:
        """繁殖是否开启。**唯一判据是 `energy_threshold`。**"""
        return self.energy_threshold is not None


# ==========================================================================
# 资格（验收 11：独立可计算）
# ==========================================================================
@dataclass(frozen=True)
class Eligibility:
    """一次资格判定的**完整理由**，不只是 bool。

    `eligible=False` 时 `reason` 一定非空 —— 这是"没有静默失败"的直接落地：
    问"为什么没繁殖"永远有答案。

    ## 为什么字段是"逐条 pass/fail"而不是一个总分

    验收要求"可以**独立计算**"。逐条记录让这个计算可以被单测逐项断言，
    也让人能一眼看出"是能量不够还是冷却没到"。
    """

    eligible: bool
    reason: str
    # 逐条判据（`None` = 该条不适用 / 未开启）
    checks: dict[str, bool | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"eligible": self.eligible, "reason": self.reason,
                "checks": dict(self.checks)}


def evaluate_eligibility(
    rec: Any, *,
    cfg: ReproductionConfig,
    tick: int,
    last_birth_tick: int | None = None,
    alive_count: int | None = None,
) -> Eligibility:
    """**独立可计算**的繁殖资格判定。纯函数 —— 不改任何状态、不消耗 RNG。

    参数全是显式传入的，**不从环境里偷偷读**。这样才能在测试里
    构造任意边界（比如"世界只剩 1 个位子"）而不需要真的把世界跑到那个状态。

    ## 判据顺序（先"能不能生"，再"该不该生"）

    ```
    1. 繁殖是否开启        cfg.enabled
    2. 个体是否活着        rec.alive
    3. 能量是否达标        rec.energy >= cfg.energy_threshold
    4. 年龄是否达标        rec.age >= cfg.min_age
    5. 冷却是否走完        tick - last_birth_tick >= cfg.cooldown
    6. 世界容量             alive_count < cfg.max_population
    ```

    顺序固定，第一次 fail 就返回 —— 这样 `reason` 是**第一个**不满足的条件，
    而不是"随便挑一个"。

    ## 为什么"活着"要显式查

    死个体仍留在 `state.organisms` 里（Stage 3 的永久档案）。
    不查 `alive` 的话，一个刚死的高能量个体**下一 tick 就会繁殖** ——
    这是"死亡档案参与演化"，正是 Stage 3 要禁止的事。
    """
    checks: dict[str, bool | None] = {}

    if not cfg.enabled:
        checks["enabled"] = False
        return Eligibility(False, "繁殖未开启（energy_threshold is None）", checks)
    checks["enabled"] = True

    if not rec.alive:
        checks["alive"] = False
        return Eligibility(
            False,
            f"个体已死亡（death_cause={rec.death_cause}）—— 死者的档案不参与繁殖",
            checks)
    checks["alive"] = True

    threshold = cfg.energy_threshold
    assert threshold is not None  # cfg.enabled 已保证
    if rec.energy < threshold:
        checks["energy"] = False
        return Eligibility(
            False,
            f"能量不足：{rec.energy:.4f} < {threshold}（缺 {threshold - rec.energy:.4f}）",
            checks)
    checks["energy"] = True

    if rec.age < cfg.min_age:
        checks["age"] = False
        return Eligibility(
            False, f"年龄不足：{rec.age} < {cfg.min_age}", checks)
    checks["age"] = True

    if cfg.cooldown > 0 and last_birth_tick is not None:
        elapsed = tick - last_birth_tick
        if elapsed < cfg.cooldown:
            checks["cooldown"] = False
            return Eligibility(
                False,
                f"冷却未走完：距上次繁殖 {elapsed} tick < {cfg.cooldown}",
                checks)
    checks["cooldown"] = True

    if cfg.max_population is not None:
        if alive_count is not None and alive_count >= cfg.max_population:
            checks["capacity"] = False
            return Eligibility(
                False,
                f"世界容量已满：存活 {alive_count} >= 上限 {cfg.max_population}",
                checks)
    checks["capacity"] = True

    return Eligibility(True, "", checks)


# ==========================================================================
# 出生事件（验收 12–14 的承载面）
# ==========================================================================
@dataclass(frozen=True)
class Birth:
    """**一次繁殖事件**（不是"一次创建动作"）。

    ⚠️ 它是**计划**，不是**结果**：`child_id` 此时还**不存在**，
    因为 ID 只能由 `SoftWorldState.next_id()` 盖（确定性 ID 来自状态计数器）。
    协调器**提案**，engine 落账 —— 这保证"谁写世界"只有一个入口。

    ## 为什么 `parent_id` 必须在这里

    验收 14："parent history 不被 child 覆盖"。

    没有 `parent_id` 就无法验证这句话 —— 因为没有"child"这个概念，
    只有一个陌生的新 ID。血缘必须在**出生那一刻**记下，事后补是补不回来的
    （`life_trace` 里只有行为，没有"我是谁的孩子"）。
    """

    parent_id: str
    tick: int
    generation: int
    location: str
    energy: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_id": self.parent_id,
            "tick": self.tick,
            "generation": self.generation,
            "location": self.location,
            "energy": self.energy,
        }


@dataclass
class BirthPlan:
    """一 tick 的全部出生提案 + 被拒名单（**被拒也要有理由**）。"""

    births: list[Birth] = field(default_factory=list)
    blocked: list[tuple[str, str]] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.births)

    def to_dict(self) -> dict[str, Any]:
        return {
            "births": [b.to_dict() for b in self.births],
            "blocked": [{"organism_id": o, "reason": r} for o, r in self.blocked],
        }


# ==========================================================================
# 协调器
# ==========================================================================
class LifecycleCoordinator:
    """**死亡与繁殖的唯一调度面。** 一个世界一个协调器。

    ## 它持有什么状态

    ```
    _last_birth: dict[organism_id, tick]   每个个体上次繁殖的 tick
    ```

    ⚠️ **这是协调器状态，不是世界状态。**
    世界状态（`SoftWorldState`）里没有"上次繁殖的 tick"这个概念 ——
    它是**调度记忆**，与 `OrganismRecord.last_energy_delta` 那类
    "权威状态的投影"不同。

    ## 为什么不进快照

    权衡（Stage 3.5 裁定）：

    - **进快照**：需要 `OrganismRecord` 加字段 → 改世界状态契约 →
      影响 `to_dict()` / 快照指纹 / 所有既有基线。为一个**Stage 5 才用**的
      调度量付这个代价不划算。
    - **不进快照**：restore 后 `_last_birth` 为空 → `cooldown` 需要
      `last_birth_tick is not None` 才生效（见 `evaluate_eligibility`）→
      恢复后的第一个 tick，有冷却的个体可能**多生一次**。

    Stage 3.5 选**不进快照**，并把这件事写在这里、用测试钉住
    （`test_lifecycle.py::TestReproductionCooldown`）。
    **`cooldown=0`（默认）时两者完全等价** —— 所以这个权衡只在
    "显式开了冷却"的实验里才有观测后果。

    ## 为什么不是 `Population` 的一个方法

    架构铁律：**不让 `Population` 负责 death**。同理也不该由它负责繁殖 ——
    种群视图是**只读的**（"现在有几个活的"），而 lifecycle 是**写路径**
    （"谁该出生/谁已死"）。把写路径塞进只读视图，下一步就会有人
    在视图里改状态。
    """

    def __init__(self, cfg: ReproductionConfig | None = None) -> None:
        self.cfg = cfg or ReproductionConfig()
        self._last_birth: dict[str, int] = {}
        # 诊断：累计提案数 / 累计被拒数（**不跨 restore**，同 `detached_count` 口径）
        self._proposed_total = 0
        self._blocked_total = 0

    # ---------------- 只读 ----------------
    @property
    def enabled(self) -> bool:
        return self.cfg.enabled

    @property
    def proposed_total(self) -> int:
        return self._proposed_total

    @property
    def blocked_total(self) -> int:
        return self._blocked_total

    def last_birth_tick(self, organism_id: str) -> int | None:
        return self._last_birth.get(organism_id)

    # ---------------- 资格（验收 11）----------------
    def eligibility(self, rec: Any, *, tick: int,
                    alive_count: int | None = None) -> Eligibility:
        """**单个个体**的资格报告。委托纯函数 `evaluate_eligibility`。

        现成可查 —— 不需要跑世界、不需要发事件。
        """
        return evaluate_eligibility(
            rec, cfg=self.cfg, tick=tick,
            last_birth_tick=self._last_birth.get(rec.id),
            alive_count=alive_count)

    # ---------------- 提案 ----------------
    def plan_births(self, state: Any, *, tick: int) -> BirthPlan:
        """**只提案，不改世界。** 返回本 tick 该出生的 `BirthPlan`。

        ## 顺序

        固定为 `state.organisms` 的插入序（= organism_id 序），
        与 `_drive_organisms` 的执行顺序一致 —— 顺序是确定性的一部分。

        ## 同一个 parent 一 tick 只生一个

        即使能量远超阈值也只生一个。理由：一 tick 多胎会让
        "能量阈值"这个参数的实际含义随能量幅度的尺度漂移
        （阈值 80、能量 160 时该生 2 个还是 8 个？没有自然答案）。
        一 tick 一胎是**定义**，不是实现细节。

        ## 容量是**全局**的，不是"每个 parent 各自看"

        `alive_count + len(births)` 参与判定 —— 否则同一 tick 里
        10 个个体各自看到"还有 1 个位子"，就会一起生 10 个，把容量冲破。
        """
        plan = BirthPlan()
        if not self.cfg.enabled:
            return plan

        alive = state.alive_organisms()
        alive_count = len(alive)

        for oid, rec in state.organisms.items():
            if not rec.alive:
                # 死者的档案**不参与演化**（Stage 3 核心）。这里静默跳过是对的 ——
                # 它不是一个"被拒的繁殖申请"，而是"它不在申请者名单里"。
                continue
            eff = self.eligibility(
                rec, tick=tick,
                alive_count=alive_count + len(plan.births))
            if not eff.eligible:
                # 只有"开了繁殖但没满足条件"才算被拒（有诊断价值）。
                plan.blocked.append((oid, eff.reason))
                self._blocked_total += 1
                continue
            plan.births.append(Birth(
                parent_id=oid,
                tick=tick,
                generation=rec.generation,
                location=self._child_location(rec, state),
                energy=self._child_energy(rec),
            ))
            self._proposed_total += 1

        return plan

    def note_born(self, parent_id: str, tick: int) -> None:
        """**engine 落账之后**回调，登记冷却起点。

        ⚠️ 必须由**落账方**调，不能由 `plan_births` 自己记 ——
        否则"提案了但落账失败"会静默消耗一次冷却。
        """
        self._last_birth[parent_id] = tick

    # ---------------- 私有：child 的初始状态 ----------------
    def _child_energy(self, rec: Any) -> float:
        """child 的初始能量。

        Stage 3.5 的语义：**child 不是母亲能量的分片**（没有 `energy` 转移），
        而是拿一个**固定初值** —— 与 `_create_organism` 的 62.0 一致。

        理由：`energy_cost` 是母亲**单方面**的代价（繁殖要付出），
        不是"母子分账"。真正的能量传递（"孩子分走母亲一半"）
        属于 Stage 5 的遗传/资源分配议题 —— 现在做会引入
        "母亲能量和孩子能量必须守恒"这条谁都还没裁定的规则。
        """
        return 62.0

    def _child_location(self, rec: Any, state: Any) -> str:
        """child 出生位置 = **parent 当前所在分区**。

        刻意**不消耗 RNG**：`plan_births` 必须在 RNG 序列上是**零影响**的，
        否则"开不开繁殖"会改变世界的食物/进程随机流 ——
        那会让 Stage 1/2 的确定性锚点在打开繁殖时全部失效。

        扩散（"孩子随机落到邻区"）是 Stage 5 的议题。现在要的是
        "位置可解释、可复现"。
        """
        return rec.location
