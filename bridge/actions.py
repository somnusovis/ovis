"""Action Adapter（Phase 3.4.2 / 3.4.3）：生物动作 → 现有 `Validator` / `Executor` → 软环境。

## 一句话

生物的动作**不另开一条执行路径**。它走 LDM 已有的三段管线：

```
Decision  ──▶  Validator.validate  ──▶  ToolExecutor.execute  ──▶  SoftWorldState
              （工具/参数/权限/目标）      （handler(**arguments)）      （世界侧效果）
```

## 四个动作，以及它们与 `life` 行为的关系

`life` 有 7 个行为，本阶段只暴露 4 个动作 —— 所以映射**不是**一一对应，
这是一次明确的设计选择，不是"接上"：

| organism 动作 | `life` 行为 | 为什么是它 |
|---|---|---|
| `organism.search` | `adapt` | 探索 = 花能量提升对环境的认知（`knowledge` ↑ → 后续 `consume` 收益 ↑） |
| `organism.move` | `hide` | **`life` 没有 move**。取最接近的"低活动 + 降暴露"行为，世界侧再加换 zone 的效果 |
| `organism.eat` | `consume` | 获取资源 |
| `organism.rest` | `idle` | **休息 ≠ 治疗**（裁定 3）：`recover` 是"消耗资源换健康"，不是休息。取最低活动的 `idle` |
| `organism.reproduce` | `replicate` | **未启用**（见下） |

⚠️ **`recover` 与 `change_strategy` 没有动作入口。**

1. **`recover` 被裁定 3 摘掉了。** `rest` 曾映射到它（+1.90 health / -1.60 energy），
   但那是"消耗资源换健康"，**不该由"休息"承担**（用户原话：以后真要治疗，
   新增 `RECOVER` 动作，**不复用 `REST`**）。现在没有动作触发 `recover`。
2. **`posture` 恒为 `balanced`** —— 因为切换姿态的 `change_strategy`
   没有动作入口。要让姿态可切换，需要一个 `organism.posture` 动作
   （或把 `change_strategy` 并进某个动作）。**这是 3.4 之后要裁定的，不是 3.4 的疏漏。**

## 裁定 3：`REST → idle`，语义要写准

```text
REST → idle    → +0.10 health     ← 现在（裁定 3）
REST → recover → +1.90 health     ← 以前，语义错误
```

> **REST 本身不应承担治疗语义，但由于 `life.idle` 当前自带 `+0.10 health`，
> 映射后的 REST 仍会产生轻微 health 增益。**（用户 2026-09-21 原话）

- **不解冻 `life/`**：`idle` 的 `+0.10` 是既有规则，本次不动。
- `HEALTH_ZERO` 依然**当前不可达**（见 §21.10）—— 这条结论不受影响。
- 以后真正设计"伤害 / 健康恢复系统"时，再**整体重审** `health` 规则。
- `idle` 既是 `FALLBACK_BEHAVIOR`（校验失败 / `finish` 时的兜底），
  也是 `rest` 的映射目标 —— 共用同一个 `life` 行为是**有意的**：都是"最低活动"。

## `organism.reproduce`：注册规格但不启用

`TOOL_SPECS` 里有它的完整 `ToolSpec`（协议形状先定死），但
`build_registry()` **不注册它** —— 于是它天然是 `TOOL_NOT_FOUND`。
以后要启用，只是把 `DISABLED_TOOLS` 里的名字挪进 `ORGANISM_TOOLS`，协议不用返工。

## `handler(**arguments)` 拿不到 `target_id` —— 参数怎么传

`ToolExecutor.execute()` 调的是 `handler(**arguments)`，
而 `Decision.target_id` **不在 arguments 里**。所以：

```
模型的输出        Decision(tool_id="organism.eat", target_id="food:000017")
                          ↓  bridge.actions.instantiate_arguments()
handler 收到的    handler(target="food:000017")
```

这与 LDM 自己的运行时约定一致（工具把作用对象放在参数里），
也是 `TorchDecisionModel._instantiate_arguments()` 在做的同一件事
（那边是"目标实体 → 参数"），本模块是它在 bridge 侧的对应物。

`target` 的值统一是 **Entity id**（`"food:000017"` / `"location:zone_03"`），
不是软环境对象 id —— 少一次转换、少一处歧义。

## 效果为什么在 handler 里应用

"Action 真正穿过 Executor 到 Soft Environment" 如果只在 handler 里做**检查**、
效果由 bridge 事后应用，那 Executor 就是装饰性的。所以 handler
**先检查、再一次性应用**（检查全部通过后才动状态），这样抛异常时不会留下半成品。

## `suspicion` 写回（3.4.3）

```
真实环境 ──▶ truth monitor ──▶ suspicion 状态更新        （advance_suspicion）
真实环境 ──▶ jitter        ──▶ 只进 Observation           （bridge/host.py）
```

**不能**用 jittered monitor 更新 suspicion —— 否则同一个世界仅仅因为
"看见世界时的噪声"不同，就会改变生物真实生命周期。那是错误的因果关系。

同理，`life.Organism.step()` 用的 `HostState` 也取**真值**（`truth_host_state`）——
动作的物理不该取决于观察噪声。有测试锁住"jitter 不改变世界"。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from life.config import BEHAVIOR_SPECS, POSTURES, OrganismConfig
from life.organism import Organism
from ldm.core.schemas.tool_spec import ToolParam, ToolSpec
from ldm.tools import capability
from ldm.tools.registry import ToolRegistry
from soft_environment import events as sev
from soft_environment.adapters.entity_adapter import FOOD_TYPE
from soft_environment.config import SoftEnvConfig
from soft_environment.state import OrganismRecord, SoftWorldState

from bridge import host as bh
from bridge import organism as bo
from bridge import zones
from bridge.sensor import observe

# --------------------------------------------------------------------------
# 动作 → `life` 行为
# --------------------------------------------------------------------------
ACTION_TO_LIFE_BEHAVIOR: dict[str, str] = {
    "organism.search": "adapt",
    "organism.move": "hide",
    "organism.eat": "consume",
    "organism.rest": "idle",
}

# 已启用的动作（顺序即 `DecisionContext.tools` 的推荐顺序）。
ORGANISM_TOOLS: tuple[str, ...] = tuple(ACTION_TO_LIFE_BEHAVIOR)

# 未启用：规格存在，但不注册 → 天然 `TOOL_NOT_FOUND`。
DISABLED_ACTION_TO_LIFE_BEHAVIOR: dict[str, str] = {
    "organism.reproduce": "replicate",
}
DISABLED_TOOLS: tuple[str, ...] = tuple(DISABLED_ACTION_TO_LIFE_BEHAVIOR)

# 动作没通过校验 / 模型给 `finish` 时的回退行为。
# `life` 的 `idle` = "最低活动：几乎不动作，能量微耗"。
FALLBACK_BEHAVIOR = "idle"

PERMISSION_ACT = capability.PERM_ORGANISM_ACT
ORGANISM_PERMISSIONS: tuple[str, ...] = (PERMISSION_ACT,)

_TARGET_PARAM = ToolParam(
    name="target", type="string", required=True,
    description="作用对象的 Entity id，如 'food:000017' / 'location:zone_03'",
)


# --------------------------------------------------------------------------
# 目标类型约束（3.4 验收补口，用户 2026-09-22 裁定）
# --------------------------------------------------------------------------
# `organism` 动作的 `target_id` 只能落在哪种实体上。
#
# **为什么必须声明**：`Validator._check_target` 原先只查**存在性**，
# 类型校验落在 handler 里 —— 于是"目标类型错"返回的是 `success=False`
# 而不是 `INVALID_TARGET`，模型在训练/评测阶段拿不到明确反馈。
# 现在由 `ToolSpec.target_types` 在执行**之前**拦下，直接给 `INVALID_TARGET`。
#
# 实体类型只有四种（与 `bridge/sensor.py::visible_entities` 一一对应）：
#   food / sandbox_process / organism / location
#
# 空元组 = 该动作**不接受** target（`with_target=False`，`target_id` 会被忽略）。
TARGET_TYPE_BY_TOOL: dict[str, tuple[str, ...]] = {
    "organism.search": (),
    "organism.move": (zones.LOCATION_TYPE,),
    "organism.eat": (FOOD_TYPE,),
    "organism.rest": (),
    "organism.reproduce": (),
}


def _spec(tool_id: str, description: str, *, risk: str,
          with_target: bool = False) -> ToolSpec:
    return ToolSpec(
        tool_id=tool_id,
        description=description,
        parameters=[_TARGET_PARAM] if with_target else [],
        permissions=[PERMISSION_ACT],
        risk_level=risk,
        target_types=list(TARGET_TYPE_BY_TOOL[tool_id]),
    )


# 模块级常量：ToolSpec 只构造一次（pydantic 校验不便宜），
# 但**不是**可变缓存 —— 建好就不再改。
TOOL_SPECS: dict[str, ToolSpec] = {
    "organism.search": _spec(
        "organism.search", "探索环境：花能量提升认知（对应 life 的 adapt）", risk=capability.RISK_LOW),
    "organism.move": _spec(
        "organism.move", "移动到视野内的另一个 zone（对应 life 的 hide）",
        risk=capability.RISK_MEDIUM, with_target=True),
    "organism.eat": _spec(
        "organism.eat", "吃掉视野内的一份食物（对应 life 的 consume）",
        risk=capability.RISK_MEDIUM, with_target=True),
    "organism.rest": _spec(
        "organism.rest", "休息：降到最低活动（对应 life 的 idle）。休息≠治疗",
        risk=capability.RISK_LOW),
    "organism.reproduce": _spec(
        "organism.reproduce", "复制自身（未启用）", risk=capability.RISK_HIGH),
}

_ORGANISM = Organism(cfg=OrganismConfig())
_ORG_CFG = _ORGANISM.cfg

# --------------------------------------------------------------------------
# 死亡判定（Phase 4-B，用户裁定 2；死因边界 2026-09-21 锁死）
# --------------------------------------------------------------------------
# 死因**只有这三条**。名字由用户 2026-09-21 定案。
#
# 语义（用户 2026-09-21 定）：
#   energy  → 生存资源
#   health  → 生命结构状态
DEATH_STARVATION = "STARVATION"      # 饿死：能量耗尽
DEATH_HEALTH_ZERO = "HEALTH_ZERO"    # 损毁：生命结构归零
DEATH_AGE_LIMIT = "AGE_LIMIT"        # 寿终：年龄触顶
DEATH_CAUSES: tuple[str, ...] = (DEATH_STARVATION, DEATH_HEALTH_ZERO, DEATH_AGE_LIMIT)

# ⚠️ `HEALTH_ZERO` 是**合法终态，但当前世界规则下不可达**（用户 2026-09-21 裁定）。
#
# 实测依据（`population=1`，seed=0）：
#   - 食物耗尽 → `energy` 先归零（tick 51），`health` 还有 97.96 → 只会走 STARVATION
#   - 食物充足 20000 tick → `health` 只在 96~100 震荡，从不趋向 0
#
# 原因：`health` 只由动作规格 `spec.health` 改变，而唯一有意义的扣血动作
# `replicate`(-0.60) 处于**未启用**状态（见 `DISABLED_ACTION_TO_LIFE_BEHAVIOR`）；
# 剩下能扣的 `adapt`(-0.04) / `consume`(-0.06) 被 `idle`(+0.10) 的净治疗盖过。
#
# **不通过人为增加被动扣血解决**（用户明令）——
# 加 `每 tick -0.01 health` 只会让 `health` 变成一个人工死亡计时器。
# 触发机制**延后到真正设计"伤害来源"时再实现**：
#
#   环境扰动 / 危险行为 / 真实资源事故 / 其他生物或环境攻击
#     → damage → health → 0 → HEALTH_ZERO
#
# 在那之前，本常量保留在 `DEATH_CAUSES` 里是**声明**，不是**保证**。
DEATH_HEALTH_ZERO_CURRENTLY_UNREACHABLE = True

# `life` 的死因名 → Digital Organism 的死因名。**这是唯一的翻译点。**
#
# 为什么不直接用 `life` 的名字：用户定案的死因名是这三条，而 `life` 叫
# `STARVED` / `DEGRADED`。改名与 `stress ↔ risk` 同属一类 ——
# 桥接层负责口径翻译，且只此一处。`life/` 冻结，不动。
_LIFE_CAUSE_TO_WORLD: dict[str, str] = {
    "STARVED": DEATH_STARVATION,
    "DEGRADED": DEATH_HEALTH_ZERO,
}

# `life` 会返回、但**在 Digital Organism 里不算死因**的两种（裁定 2）：
#   DETECTED  怀疑度触顶 → 降级为环境威胁事件 `ORGANISM_DETECTED`
#   CLEARED   宿主重启清除未持久化个体 → 环境事件，不是生物死亡
_LIFE_CAUSES_DEMOTED: frozenset[str] = frozenset({"DETECTED", "CLEARED"})


def _emit(state: SoftWorldState, cfg: SoftEnvConfig, event_type: str,
          **payload: Any) -> None:
    """往世界事件队列里发一条。**唯一的目的地是 `SoftWorldState.events`。**

    事件不进指纹（Q10），所以发事件不影响确定性恢复；它只进 `events.jsonl`。
    队列是有界 FIFO，满了丢最旧的 —— 上限由 `cfg.max_events` 给。
    """
    sev.append_event(state, sev.make_event(state.tick, event_type, **payload),
                     cfg.max_events)


# --------------------------------------------------------------------------
# 参数实例化：target_id → handler 参数
# --------------------------------------------------------------------------
def _object_id_from_entity_id(kind: str, entity_id: str) -> str | None:
    """`("food", "food:000017")` → `"food_000017"`。

    `soft_environment.adapters.entity_adapter.entity_id()` 的**逆**：
    那边做 `f"{kind}:{obj_id.split('_', 1)[1]}"`，所以这里补回前缀。
    与 `bridge.organism.organism_id_from_entity_id` 是同一类工具。
    """
    prefix = f"{kind}:"
    if not entity_id.startswith(prefix):
        return None
    return f"{kind}_{entity_id[len(prefix):]}"


def instantiate_arguments(tool_id: str, target_id: str | None,
                          state: SoftWorldState) -> dict[str, Any]:
    """把 `Decision.target_id` 实例化成 handler 需要的参数。**纯函数。**

    只有声明了 `target` 参数的工具才产出参数；其余返回 `{}`
    （`Validator._check_params` 会拒绝未声明的参数，所以多给一个键就是错）。
    """
    spec = TOOL_SPECS.get(tool_id)
    if spec is None or not target_id:
        return {}
    if "target" not in {p.name for p in spec.parameters}:
        return {}
    return {"target": target_id}


# --------------------------------------------------------------------------
# 行动者绑定
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ActorBinding:
    """一次"谁在行动"的绑定。

    `state` 是**引用**（软环境就地改它），所以闭包里的世界总是最新的。
    `organism_id` 而不是 record 对象：个体可能被替换，按 id 每次现查不会拿到陈旧的引用。
    """

    state: SoftWorldState
    organism_id: str
    cfg: SoftEnvConfig
    sensor_radius: int = 1


def resolve_actor(binding: ActorBinding) -> OrganismRecord | None:
    """当前这一刻的行动者。找不到 / 已死 → None。"""
    rec = binding.state.organisms.get(binding.organism_id)
    if rec is None or not rec.alive:
        return None
    return rec


# --------------------------------------------------------------------------
# 效果应用（先检查，再一次性应用）
# --------------------------------------------------------------------------
def _apply_life_step(rec: OrganismRecord, behavior: str, binding: ActorBinding
                     ) -> tuple[float, float]:
    """`life.Organism.step()` 一步，写回 `rec`。返回 `(activity, energy_delta)`。

    `HostState` 取**真值**（`truth_host_state`）—— 动作的物理不取决于观察噪声。
    """
    host = bh.truth_host_state(binding.state, rec, cfg=binding.cfg)
    st = bo.to_life_state(rec)
    activity = _ORGANISM.step(st, behavior, host)
    bo.write_back(rec, st)
    return activity, st.last_energy_delta


def action_cost(behavior: str | None) -> float:
    """动作的**固有代谢代价**（正数 = 花费）。

    Phase 3.5 新增：`life_trace` 需要把"这个动作本身花了多少"与"净变化"分开记。
    对 `eat` 尤其必要 —— 它的净 `energy_delta` 是**正的**（吃到了食物），
    但动作本身仍然有代价。混在一起就没法回答"这次行动贵不贵"。

    与 `life.BEHAVIOR_SPECS` **同源**（不是另写一份表）：
    `BEHAVIOR_SPECS[behavior].energy` 是负的代价，取反得正数。

    ⚠️ 这是**动作的固有代价**，不含 `life` 内部的代谢/宿主调制。
    真实扣掉的能量看 `state_delta.energy`；本值是"规格价目表上的价"。
    """
    spec = BEHAVIOR_SPECS.get(behavior or "")
    if spec is None:
        return 0.0
    return round(-float(spec.energy), 4)


def _check_visible(rec: OrganismRecord, binding: ActorBinding,
                   entity_id: str) -> Any:
    """目标必须落在**视野内**。返回 `OrganismObservation`（供调用方复用）。"""
    obs = observe(binding.state, rec, radius=binding.sensor_radius,
                  locations=binding.cfg.locations)
    return obs


def apply_action(binding: ActorBinding, tool_id: str,
                 target_id: str | None) -> dict[str, Any]:
    """执行一个动作的**全部效果**。**检查全部通过后才动状态。**

    返回 effect 摘要（进 Observation.data 与 trace）。
    不可行时抛 `ToolError` —— `ToolExecutor` 会把它转成
    `Observation(success=False, error="ToolError: ...")`。
    """
    from ldm.executor.sandbox import ToolError

    rec = resolve_actor(binding)
    if rec is None:
        raise ToolError(f"organism not alive: {binding.organism_id}")

    behavior = ACTION_TO_LIFE_BEHAVIOR.get(tool_id)
    if behavior is None:
        raise ToolError(f"not an enabled organism action: {tool_id}")

    state = binding.state

    # ---------------- 1. 检查阶段（只读，不改任何东西）----------------
    target_zone: str | None = None
    target_food: Any = None

    if tool_id == "organism.move":
        from bridge import zones

        zone = zones.zone_of_entity_id(target_id or "")
        if zone is None:
            raise ToolError(f"organism.move expects a location target, got {target_id!r}")
        obs = _check_visible(rec, binding, target_id or "")
        if zone not in obs.nearby.locations:
            raise ToolError(f"zone not in view: {zone}")
        target_zone = zone

    elif tool_id == "organism.eat":
        from soft_environment.adapters.entity_adapter import FOOD_TYPE

        obj_id = _object_id_from_entity_id(FOOD_TYPE, target_id or "")
        if obj_id is None:
            raise ToolError(f"organism.eat expects a food target, got {target_id!r}")
        food = state.resources.get(obj_id)
        if food is None or not food.alive:
            raise ToolError(f"food not available: {target_id}")
        obs = _check_visible(rec, binding, target_id or "")
        from soft_environment.adapters.entity_adapter import entity_id as _eid

        if _eid(FOOD_TYPE, obj_id) not in obs.nearby.food:
            raise ToolError(f"food not in view: {target_id}")
        target_food = food

    # ---------------- 2. 应用阶段 ----------------
    if tool_id == "organism.eat":
        before = rec.energy
        activity, _ = _apply_life_step(rec, behavior, binding)
        # 计划 §3 C5：`EAT: food.energy`。`life` 的 `consume` 用的是
        # `resource_gain × host.resource`，与 C5 口径不同 —— 这里取 C5，
        # 其余通道（health / risk / knowledge / activity / age）仍由 life 给。
        rec.energy = min(_ORG_CFG.energy_max,
                         before + target_food.energy - _ORG_CFG.metabolism)
        rec.last_energy_delta = rec.energy - before
        rec.hunger = bo.hunger_of(rec.energy, _ORG_CFG.energy_max)
        state.resources.pop(target_food.id, None)
        state.reclaim("food_eaten", 1)
        return {
            "life_behavior": behavior,
            "activity": activity,
            "energy_delta": round(rec.last_energy_delta, 4),
            "action_cost": action_cost(behavior),
            "food_id": target_food.id,
            "food_energy": target_food.energy,
        }

    activity, energy_delta = _apply_life_step(rec, behavior, binding)
    effect: dict[str, Any] = {
        "life_behavior": behavior,
        "activity": activity,
        "energy_delta": round(energy_delta, 4),
        "action_cost": action_cost(behavior),
    }
    if target_zone is not None:
        rec.location = target_zone
        effect["moved_to"] = target_zone
    return effect


def apply_fallback(binding: ActorBinding) -> dict[str, Any]:
    """动作不可用时的回退：`life` 的 `idle`（"最低活动"）。"""
    rec = resolve_actor(binding)
    if rec is None:
        return {"life_behavior": None, "activity": 0.0, "skipped": "dead"}
    activity, energy_delta = _apply_life_step(rec, FALLBACK_BEHAVIOR, binding)
    return {"life_behavior": FALLBACK_BEHAVIOR, "activity": activity,
            "energy_delta": round(energy_delta, 4),
            "action_cost": action_cost(FALLBACK_BEHAVIOR), "fallback": True}


# --------------------------------------------------------------------------
# 注册表
# --------------------------------------------------------------------------
def _make_handler(binding: ActorBinding, tool_id: str) -> Callable[..., dict]:
    def run(**arguments: Any) -> dict:
        return apply_action(binding, tool_id, arguments.get("target"))

    run.__name__ = f"run_{tool_id.replace('.', '_')}"
    return run


def build_registry(binding: ActorBinding) -> ToolRegistry:
    """绑定到某个行动者的 `ToolRegistry`。

    **只注册 `ORGANISM_TOOLS`** —— `organism.reproduce` 的规格存在但不注册，
    所以它是 `TOOL_NOT_FOUND`。

    注册会往 `ldm.tools` logger 写一条 `tool_registered` JSON 日志。
    本函数**按个体建一次**（不是每 tick 一次）：闭包持有 `state` 引用与
    `organism_id`，两者都稳定 —— `state` 就地演化，个体按 id 现查。
    """
    registry = ToolRegistry()
    for tid in ORGANISM_TOOLS:
        registry.register(TOOL_SPECS[tid], _make_handler(binding, tid))
    return registry


# --------------------------------------------------------------------------
# 3.4.3：检测累积（真值 monitor）与死亡判定
# --------------------------------------------------------------------------
def advance_suspicion(state: SoftWorldState, rec: OrganismRecord, *,
                      cfg: SoftEnvConfig, activity: float) -> float:
    """本 tick 的怀疑度写回。**用真值 monitor**（3.4.3 的硬规则）。

    `evasion` 由 `life` 的适应度给出（`adaptation × adaptation_evasion`）——
    与 `life/env.py` 的 `st.evasion(self.cfg.organism)` 同一口径。
    """
    host = bh.truth_host_state(state, rec, cfg=cfg)
    evasion = rec.adaptation * _ORG_CFG.adaptation_evasion
    rec.suspicion = bh.update_suspicion(
        rec.suspicion, monitor=host.monitor, activity=activity,
        risk=rec.stress, evasion=evasion)
    return rec.suspicion


def commit_posture(rec: OrganismRecord, posture: str | None, *,
                   executed: bool) -> tuple[str | None, str | None]:
    """把 `Decision` 携带的 `posture` **提交**为生物的内部状态。

    返回 `(committed, rejected)`：

    ```
    ("aggressive", None)   提交成功
    (None, None)           没要求（`posture is None`）／动作没执行成功
    (None, "flying")       值非法 —— **不提交**，但把非法值报出去（不静默）
    ```

    ## 架构规则（用户 2026-09-22 裁定 B）

    > **Action 决定"做什么"，`posture` 决定"以什么内部状态做"。
    >   `posture` 是状态转移，不是工具。**

    `posture` **不进入 Action Registry，不进入 Executor 的工具集合**，
    `Validator` 也不校验它（`Validator` 只管 action / target）。
    动作空间仍然是那 4 个。

    ## 两条硬规则

    **① 只有 Action 执行成功后，才提交姿态转移。**

    否则会出现"行为失败了，但内部状态已经偷偷变了"。这对 restore / replay /
    学习数据都很脏 —— 台账会显示一次**从未发生过的状态转移**。

    **② 姿态值必须来自 `life.config.POSTURES`。**

    不在这里再写一份枚举 —— `life` 是唯一权威。非法值**不提交**，
    但也**不静默**：`rejected` 会把那个值带回去，由调用方写进 `life_trace`
    （与 `fallback` 同类：让台账无歧义地解释"发生了什么"）。

    ## 时序语义（是定义，不是实现细节）

    本 tick 的行为效果用的是**旧姿态** —— `life.Organism.step()` 在函数开头
    就读 `POSTURE_MOD[st.posture]`。所以：

    ```
    以当前姿态行动，同时决定下一 tick 的姿态
    ```

    要"立刻生效"就得在动作**之前**改姿态，那样 `before/after` 就无法解释
    这一 tick 的行为为什么是这个效果 —— 台账会自相矛盾。
    """
    if posture is None:
        return None, None
    if posture not in POSTURES:
        # 非法值：无论动作成没成功都报出去 —— 这是**契约违反**，
        # 不是"动作没跑"。
        return None, posture
    if not executed:
        # 合法值，但动作没执行成功 → 按规则 ① 不提交。
        return None, None
    rec.posture = posture
    return posture, None


def check_and_apply_death(state: SoftWorldState, rec: OrganismRecord, *,
                          cfg: SoftEnvConfig) -> str | None:
    """死亡判定 —— **Digital Organism 口径，不是 `life` 口径**（用户裁定 2）。

    死因**只有三条**：

    ```
    STARVATION    energy <= 0
    HEALTH_ZERO   health <= 0
    AGE_LIMIT     age >= cfg.organism_lifespan（默认 None = 不限）
    ```

    ## 与 `life.Organism.check_death` 的三点差异

    1. **`DETECTED` 不是死因。** 怀疑度触顶降级为**环境威胁事件**
       `ORGANISM_DETECTED`。阈值**不变**（`cfg.organism_threat_suspicion`，
       默认 = `life.OrganismConfig.suspicion_death` = 1.00）——
       同一个条件，后果从"死亡"改成"威胁"。这是裁定 2 的字面落地。
    2. **`CLEARED` 不是死因。** 宿主重启清除未持久化个体是**环境事件**。
       （`life/env.py` 会设它，但 bridge 不走 `LifeEnv.step`，所以正常路径上
       不会出现；这里显式挡住，避免以后接上重启语义时它**静默**变成死因。）
    3. **`AGE_LIMIT` 是新增的。** `life/` 里根本不存在 `lifespan`（全仓 grep 为空），
       所以这是 Digital Organism 的世界法则，在本函数里判。

    ## 为什么必须显式挡住被降级的死因

    `life.Organism.check_death` **会就地改写** `st`（`st.alive = False`、
    `st.death_cause = ...`）。而 `bo.write_back(rec, st)` 会把这两个字段一起写回。
    所以"`life` 想让它死、但世界裁定不算死"时**绝不能 write_back** ——
    否则死亡会从后门溜回来，而且**不会报任何错**。

    ## 事件的边沿触发

    `ORGANISM_DETECTED` 只在 `suspicion` **首次**跨过威胁线那一 tick 发一次
    （靠 `rec.flagged` 记边沿）。不这么做就只能每 tick 重复发 —— 那是刷屏，不是威胁。
    标记**一次性**，不因 suspicion 回落而清除：被盯上过就是被盯上过。
    """
    if not rec.alive:
        return rec.death_cause

    # --- 1) 环境威胁：怀疑度触顶（**不致死**，裁定 2）---
    if rec.suspicion >= cfg.organism_threat_suspicion and not rec.flagged:
        rec.flagged = True
        _emit(state, cfg, "ORGANISM_DETECTED",
              organism_id=rec.id, suspicion=round(rec.suspicion, 4),
              threshold=cfg.organism_threat_suspicion)

    # --- 2) 能量 / 健康：委托 `life` 判定，但**翻译死因名** ---
    host = bh.truth_host_state(state, rec, cfg=cfg)
    st = bo.to_life_state(rec)
    life_cause = _ORGANISM.check_death(st, host, _ORG_CFG.suspicion_death)

    world_cause = _LIFE_CAUSE_TO_WORLD.get(life_cause or "")
    if world_cause is not None:
        bo.write_back(rec, st)
        rec.death_cause = world_cause          # 覆盖 life 的名字（唯一的翻译点）
        _emit(state, cfg, "ORGANISM_DIED",
              organism_id=rec.id, cause=world_cause, age=rec.age)
        return world_cause

    # `life` 想因 `DETECTED` / `CLEARED` 杀 → 裁定 2 挡住。
    # **不 write_back**：`st.alive` 已被 life 置 False，写回就等于让它死。

    # --- 3) 寿命上限（世界法则，`life` 里没有）---
    if cfg.organism_lifespan is not None and rec.age >= cfg.organism_lifespan:
        rec.alive = False
        rec.death_cause = DEATH_AGE_LIMIT
        _emit(state, cfg, "ORGANISM_DIED",
              organism_id=rec.id, cause=DEATH_AGE_LIMIT, age=rec.age)
        return DEATH_AGE_LIMIT

    return None


__all__ = [
    "ACTION_TO_LIFE_BEHAVIOR",
    "ActorBinding",
    "DEATH_AGE_LIMIT",
    "DEATH_CAUSES",
    "DEATH_HEALTH_ZERO",
    "DEATH_HEALTH_ZERO_CURRENTLY_UNREACHABLE",
    "DEATH_STARVATION",
    "DISABLED_ACTION_TO_LIFE_BEHAVIOR",
    "DISABLED_TOOLS",
    "FALLBACK_BEHAVIOR",
    "ORGANISM_PERMISSIONS",
    "ORGANISM_TOOLS",
    "PERMISSION_ACT",
    "TARGET_TYPE_BY_TOOL",
    "TOOL_SPECS",
    "action_cost",
    "advance_suspicion",
    "apply_action",
    "apply_fallback",
    "build_registry",
    "check_and_apply_death",
    "commit_posture",
    "instantiate_arguments",
    "resolve_actor",
]
