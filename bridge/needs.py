"""迁移需求判定（Phase 4-B / R4）：**世界状态是否使"移动"成为合理的生存行为**。

## 裁定（用户 2026-09-22）

```
move
├── 分支 A：资源压力 → 迁移觅食
└── 分支 B：暴露压力 → 逃逸 / 转移
```

**两个原因，共享同一个 `organism.move`；不是两个 Action。**
`move` 的工具能力一字未改（仍是"迁移到视野内的另一个 zone"，
世界侧效果 `rec.location = target_zone`，见 `bridge/actions.py`）。
本模块只回答**"什么世界状态构成迁移的理由"**。

## 这不是"给 move 加两条随便触发的规则"

```
┌─ Resource Need ─┐
World ───────┤                 ├──→ MOVE
             └─ Exposure Need ─┘
```

生物不是因为"代码规定这一 tick 要移动"才移动，而是因为**世界状态使移动成为合理的生存行为**。
所以两个谓词都只读**观测**（生物真能看到的东西），
**不读 RNG、不读历史、不写任何状态** → 可独立单测、可在数据集里逐行回放。

## 三个量的角色（用户要求先理清）

| 量 | 在哪 | 真实语义 | 生物可见 |
|---|---|---|---|
| `observation.self.stress` | `bridge/sensor.py::SelfView` | 声明为 `life.OrganismState.risk`（**暴露度**）。出生值已修为生命域常量（`DEFAULT_ORGANISM_RISK_START`）；但**只有衰减通道、没有增长通道** → 仍是**单向衰减瞬态** | ✅ |
| `suspicion` | `OrganismRecord` / `life.HostState` | **宿主对个体的怀疑度**（`suspicion += monitor·(activity+risk)·detect_k`）。**不在观测里** | ❌ |
| `monitor` | `life.Regime` / `life/policies.py` | **宿主监测强度**（regime 级参数；`high_monitor = 0.55`）。**不在观测里** | ❌ |
| `observation.environment.level` | `EnvironmentView` | 世界压力档位 `NORMAL/WARNING/CRITICAL/EMERGENCY` | ✅ |
| `observation.environment.resource_pressure` | `EnvironmentView` | **全局稀缺度**（1 = 极度稀缺） | ✅ |

⚠️ `life/policies.py` 的 `hide_above_susp = 0.55` 是 **suspicion 域**的阈值，
而 `survive_policy` 把它抄成了 `stress > 0.55` —— 抄错了域。
**分支 B 的 0.55 保持原值不改。** 它当前**仍然不可达**：
出生值已从世界压力（≈0.146）修为生命域初值（0.35），上界因此抬到 **0.35**，
但 `0.35 < 0.55` —— 而**真正的堵点是暴露度信号没有增长通道**
（出生值即上界，之后被 `adapt/idle/hide` 的负风险单向衰减到 0）。
**不许为了让 `move` 出现而把它改成 0.10** —— 那是伪造覆盖，不是修覆盖。
可达性要靠后续阶段给暴露度接上**真实的增长通道**（真威胁 / 真检测），
而不是改这个数字。

## 与 `survive_policy` 的关系

`survive_policy` 只做一件事：

```python
reason = needs.move_need(context)
if reason is not None:
    return {"action_type": "tool_call", "tool_id": "organism.move",
            "target_id": needs.move_target(context, reason=reason)}
```

判定（本模块）与动作组装（`loop.py`）分开，是为了让判定能被**独立测试**，
也能在数据集里被当作特征回放。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# 与 `soft_environment.adapters.entity_adapter.FOOD_TYPE` /
# `bridge.zones.LOCATION_TYPE` 同值。**刻意写成字面量**，让本模块零 import、
# 可纯测；一致性由 `bridge/tests/test_needs.py` 的跨层测试锁住。
_FOOD_TYPE = "food"
_LOCATION_TYPE = "location"

# 迁移理由（`move_need` 的返回值）。
REASON_RESOURCE = "resource"
REASON_EXPOSURE = "exposure"


@dataclass(frozen=True)
class MoveNeedConfig:
    """迁移需求判定的参数。**全部可调；默认值由实测选定**（Phase 4-B Step 5）。"""

    # ---------------- 分支 A：资源压力 ----------------
    burn_per_tick: float = 0.48
    """本 tick 的基础能量需求。口径 = `life.OrganismConfig.metabolism (0.18)`
    + 最省行为 `idle (0.30)`。写成常量而非 import `life`，是为了保持零依赖；
    与 `life` 的口径一致性有测试锁（改了 `life` 会红）。"""

    min_autonomy_ticks: float = 20.0
    """"当前 zone 还能撑几个 tick"低于此值 → 判定为**不可持续**。

    用户 2026-09-22 明确："重点是**不可持续**，而不是简单写 `food == 0`"。
    本参数就是那个"不可持续"的旋钮，**单位是 tick 而不是食物个数** ——
    所以它会随 `life` 的代谢率与食物的能量区间自动收紧/放松。

    ## 默认值 20 是**实测 + 结构性**选的，不是拍的

    `20 × burn_per_tick (0.48) = 9.6` 能量，**严格低于**单个食物的最小能量
    （`SpawnConfig.food_energy_range[0] = 10.0`）。也就是说：

    > 本地只要还有**一个**可吃的食物，就不算"不可持续"。

    这不是保守，而是**被策略自身的优先级结构逼出来的** ——
    `survive_policy` 里 `eat` 优先于 `move`，本地有食物时生物会先吃。
    所以"资源型迁移"只在**本地确实无可吃食物**时才有意义。
    用能量/tick 表达而不是写 `food == 0`，是为了让它跟着物理参数走。

    ## 为什么不用更大的余量（实测反证）

    扫过 `0 / 10 / 20 / 40`（3 场景 × 8 seed × 900 tick）：

    | 余量 | required | baseline 迁移 | depleting 迁移（每 seed） |
    |---|---|---|---|
    | 0 / 10 / 20 | 0 / 4.8 / 9.6 | 2（全有用） | 3 |
    | 40 | 19.2 | 6 | **233**，每 seed `[84,3,4,5,0,35,75,27]` |

    `19.2` **跨在食物能量量子（10~30）上**，于是"迁不迁"取决于那个食物
    随机抽到多少能量 → 行为随 seed 剧烈漂移（0~84 次），脆弱且不可解释。
    `9.6` 落在量子**之下**，判定只依赖"本地有没有食物"这个离散事实。
    """

    local_energy_floor: float = 0.0
    """当前 zone 食物总能量的**绝对**下限。与 `min_autonomy_ticks × burn_per_tick`
    取**较大者**生效。"""

    other_energy_floor: float = 0.0
    """他处（视野内别的 zone）食物总能量必须**严格大于**此值 → 迁移确有收益。
    `0.0` = 不许迁到空 zone（否则"迁移觅食"变成"迁移挨饿"）。"""

    hunger_floor: float = 0.0
    """"确实需要能量"才迁。`0.0` = 只看空间状态；`>0` 可防止"吃饱了还乱走"。"""

    # ---------------- 分支 B：暴露压力 ----------------
    exposure_threshold: float = 0.55
    """**保持原值**（来源见模块 docstring）。当前不可达，**故意不改**。"""


DEFAULT_MOVE_NEED = MoveNeedConfig()


@dataclass(frozen=True)
class ZoneEnergy:
    """视野内食物能量的 zone 分布。**只读投影**，不修改 context。

    ⚠️ `other_zones` 与 `other_zones_with_food` **是两件事**，别混：

    - `other_zones`          = 视野内除当前 zone 外的**所有** zone（= 迁移的**可达**集合）
    - `other_zones_with_food` = 其中**真的有食物**的那些（= 迁移的**收益**集合）

    暴露分支只需要"有地方可去"（`other_zones`）；
    资源分支需要"去了有得吃"（`elsewhere_energy > 0`，等价于后者非空）。
    把两者合成一个字段，会让"视野内有别的 zone 但都没食物"时
    暴露分支**误判为无处可逃** —— 这是本类最初的真实 bug。
    """

    here_energy: float
    elsewhere_energy: float
    here_food: int
    elsewhere_food: int
    other_zones: tuple[str, ...]
    other_zones_with_food: tuple[str, ...]

    def autonomy_ticks(self, burn_per_tick: float = DEFAULT_MOVE_NEED.burn_per_tick) -> float:
        """当前 zone 的存粮还能撑几个 tick（`burn_per_tick` 口径）。"""
        if burn_per_tick <= 0:
            return 0.0
        return self.here_energy / burn_per_tick


def _state(context: Mapping[str, Any]) -> Mapping[str, Any]:
    return context.get("state") or {}


def _observation(context: Mapping[str, Any]) -> Mapping[str, Any]:
    return _state(context).get("observation") or {}


def _here(context: Mapping[str, Any]) -> str | None:
    here = (_observation(context).get("self") or {}).get("location")
    return str(here) if here is not None else None


def zone_energy(context: Mapping[str, Any]) -> ZoneEnergy:
    """按 zone 汇总**视野内**食物的能量。

    实体来源是 `state.entities`，而它由 `bridge.sensor.visible_entities()` 产出
    → **只含视野内**的食物（`visible_entities` 已按 `obs.nearby.food` 过滤）。

    仍会与"视野内的 zone 名"取交集兜底：万一将来有调用方塞进非视野实体，
    不会算出"看得见但去不了"的 zone。视野 zone 名**从 `location` 实体推**
    （不读 `nearby.locations` —— 观测里刻意没有它，见函数内注释）。
    """
    here = _here(context)
    entities = _state(context).get("entities") or ()

    # 没有 `observation.self.location` → **不知道"这里"是哪里** → 无法区分本地与他处。
    # 保守返回全零（宁可判"无需迁移"，不可凭空迁移）。
    # 旧数据集形状（`state` 只有 entities/relations）走这条。
    if here is None:
        return ZoneEnergy(0.0, 0.0, 0, 0, (), ())

    # 视野内的 zone 名：**从 `location` 实体推**，不读 `nearby.locations`。
    # `NearbyView.to_dict()` 刻意只给计数不给 id 列表（`sensor.py` docstring：
    # "id 属于 `state.entities`，在观测里重复一遍只会让两个来源漂移"）。
    # 这里遵循同一约定 —— 单一真相源仍然是 `state.entities`。
    visible_zones: list[str] = []
    for entity in entities:
        if not isinstance(entity, Mapping) or entity.get("type") != _LOCATION_TYPE:
            continue
        zone = (entity.get("attributes") or {}).get("zone")
        if zone is not None and str(zone) not in visible_zones:
            visible_zones.append(str(zone))

    # 「可达」= 视野内除当前 zone 外的**所有** zone —— 与"有没有食物"无关。
    other_zones = tuple(zone for zone in visible_zones if zone != here)
    reachable = set(other_zones)

    here_energy = 0.0
    elsewhere_energy = 0.0
    here_food = 0
    elsewhere_food = 0
    with_food: list[str] = []

    for entity in entities:
        if not isinstance(entity, Mapping) or entity.get("type") != _FOOD_TYPE:
            continue
        attributes = entity.get("attributes") or {}
        location = attributes.get("location")
        if location is None:
            continue
        location = str(location)
        energy = float(attributes.get("energy") or 0.0)
        if location == here:
            here_energy += energy
            here_food += 1
            continue
        # 只有**视野内**的别的 zone 才算"迁移可达"
        if location not in reachable:
            continue
        elsewhere_energy += energy
        elsewhere_food += 1
        if location not in with_food:
            with_food.append(location)

    return ZoneEnergy(
        here_energy=round(here_energy, 4),
        elsewhere_energy=round(elsewhere_energy, 4),
        here_food=here_food,
        elsewhere_food=elsewhere_food,
        other_zones=other_zones,
        other_zones_with_food=tuple(with_food),
    )


def need_move_resource(context: Mapping[str, Any],
                       cfg: MoveNeedConfig = DEFAULT_MOVE_NEED) -> bool:
    """**分支 A**：当前区域不可持续，且迁移确有收益，且生物确实需要能量。

    三个条件必须同时成立：

    ```
    ① 本地不可持续    here_energy <= max(local_energy_floor, burn × min_autonomy_ticks)
    ② 迁移有收益      elsewhere_energy >  other_energy_floor
    ③ 确实需要能量    hunger > hunger_floor
    ```

    ① 用 `<=` 而不是 `==`：当 `required == 0.0` 时它精确退化为
    "本地能量为 0"（能量非负），所以 `min_autonomy_ticks = 0` 与
    `min_autonomy_ticks > 0` 是同一条式子的两种刻度，不是两套逻辑。

    ② 是**防抖**的关键：不允许迁到空 zone。没有它，生物会在
    "本地空了 → 迁走 → 那边也空 → 再迁"之间空转。
    """
    observation = _observation(context)
    self_view = observation.get("self") or {}
    hunger = float(self_view.get("hunger") or 0.0)
    if hunger <= cfg.hunger_floor:
        return False

    energy = zone_energy(context)
    required = max(cfg.local_energy_floor, cfg.burn_per_tick * cfg.min_autonomy_ticks)
    if not energy.here_energy <= required:
        return False
    if not energy.elsewhere_energy > cfg.other_energy_floor:
        return False
    return True


def need_move_exposure(context: Mapping[str, Any],
                       cfg: MoveNeedConfig = DEFAULT_MOVE_NEED) -> bool:
    """**分支 B**：暴露度达到阈值，且视野内有别的 zone 可去。

    阈值 `0.55` **保持原值**。当前该分支结构性不可达
    （`stress` 是**只有衰减通道**的瞬态：Phase 4-B 把出生值从世界压力 ≈0.146
    修为生命域初值 0.35 后，实测上界 = **0.35**，仍 `< 0.55`；
    唯一正贡献是 `consume +0.012/tick`）。
    **本函数故意不做任何"让它可达"的妥协** —— 修的是信号，不是阈值。

    保留它，是为了不让"威胁/暴露 → 移动"这条生物学含义被 R4 挤掉。
    """
    observation = _observation(context)
    stress = float((observation.get("self") or {}).get("stress") or 0.0)
    if stress <= cfg.exposure_threshold:
        return False
    return bool(zone_energy(context).other_zones)


def move_need(context: Mapping[str, Any],
              cfg: MoveNeedConfig = DEFAULT_MOVE_NEED) -> str | None:
    """返回迁移理由：`"resource"` / `"exposure"` / `None`。

    两个谓词**独立判定**；这里的先后顺序只决定**返回哪个理由**
    （资源优先），不决定"要不要迁"。要判断"该不该迁"用 `should_move`。
    """
    if need_move_resource(context, cfg):
        return REASON_RESOURCE
    if need_move_exposure(context, cfg):
        return REASON_EXPOSURE
    return None


def should_move(context: Mapping[str, Any],
                cfg: MoveNeedConfig = DEFAULT_MOVE_NEED) -> bool:
    """`need_move_resource(...) or need_move_exposure(...)`。

    与 `move_need(...) is not None` **恒等**（有测试锁）。
    """
    return move_need(context, cfg) is not None


def move_target(context: Mapping[str, Any], *,
                reason: str | None = None) -> str | None:
    """选一个别的 zone 的 entity id。**确定性**：按 `state.entities` 原序。

    - `reason == "resource"`（迁移**觅食**）：优先选**视野内食物能量最高**的别的 zone
      —— 否则"觅食"会迁到一个同样空的 zone，等于白走。平手时按 entities 原序。
    - 其余情况（`"exposure"` / `None`）：退化为**第一个**别的 zone（原规则）。
    - 没有任何别的 zone 可去 → `None`（调用方必须处理，不能盲发 `move`）。
    """
    state = _state(context)
    here = _here(context)
    others: list[Mapping[str, Any]] = []
    for entity in state.get("entities") or ():
        if not isinstance(entity, Mapping) or entity.get("type") != _LOCATION_TYPE:
            continue
        if (entity.get("attributes") or {}).get("zone") == here:
            continue
        others.append(entity)
    if not others:
        return None
    if reason != REASON_RESOURCE:
        return str(others[0].get("id"))

    # 每个 zone 的可见食物能量
    energy_by_zone: dict[str, float] = {}
    for entity in state.get("entities") or ():
        if not isinstance(entity, Mapping) or entity.get("type") != _FOOD_TYPE:
            continue
        attributes = entity.get("attributes") or {}
        location = attributes.get("location")
        if location is None:
            continue
        energy_by_zone[str(location)] = (
            energy_by_zone.get(str(location), 0.0) + float(attributes.get("energy") or 0.0))

    best = max(others, key=lambda e: energy_by_zone.get(
        str((e.get("attributes") or {}).get("zone")), 0.0))
    return str(best.get("id"))


__all__ = [
    "DEFAULT_MOVE_NEED",
    "MoveNeedConfig",
    "REASON_EXPOSURE",
    "REASON_RESOURCE",
    "ZoneEnergy",
    "move_need",
    "move_target",
    "need_move_exposure",
    "need_move_resource",
    "should_move",
    "zone_energy",
]
