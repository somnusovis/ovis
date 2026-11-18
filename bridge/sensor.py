"""软环境 → 生物可观测信号（Phase 3.2 Organism Sensor）。

## 一句话

```
SoftWorldState + OrganismRecord  ──纯读──▶  OrganismObservation  ──▶  DecisionContext
      （整个世界）                              （只看得见一小块）        （Brain 的输入）
```

## 为什么需要这一层

Brain 不该知道"世界"是什么。它只该知道**一个生物能感知到什么**。

```
❌  decision_context = {"state": 整个 SoftWorldState}
✅  decision_context = {"state": {"entities": 视野内实体, "observation": 6+6+4 个标量}}
```

理由有三条，都不是洁癖：

1. **可迁移**：换掉软环境（或换掉 Brain）时，观测契约是唯一需要重新对齐的东西。
   如果直接把 `SoftWorldState` 塞进去，软环境的每个内部字段都成了隐式协议。
2. **可学习**：观测维度固定 → 特征形状固定。把整张地图喂进去，输入维度会随
   食物/进程数量变化，模型没法训。
3. **可进化**：计划 §9.5 要求 `sensor_radius` 将来成为**可遗传参数**
   —— 只有"视野"是一个显式量，它才能被基因组调制。

## 方向纪律

**本模块全部是只读纯函数。**

| 禁止 | 原因 |
|---|---|
| 修改 `SoftWorldState` / `OrganismRecord` | 改输入 = 改世界状态，`restore` 确定性立刻失效 |
| 消耗 RNG | 观测不该改变随机流；消耗 RNG 会让"多看一眼"改变未来 |
| 持有模块级可变状态 / 缓存 | 同一输入在不同时刻会给出不同输出 |

`observe()` 虽然接收 `SoftWorldState`，但它**只读**该对象，不写任何字段。

## 与 `life.OrganismState.vector()` 的关系（**不要混淆**）

| | `life.OrganismState.vector()` | 本模块 `OrganismObservation` |
|---|---|---|
| 维度 | 固定 19 维 `np.ndarray` | 3 个命名块 / 16 个命名标量 |
| 输入 | `HostState`（`life` 自己的宿主模拟器） | `SoftWorldState`（软环境） |
| 给谁 | `life/controller.py` 的控制网络 | **协议层**：`DecisionContext` → LDM |
| 阶段 | Phase 13 既有，冻结 | Phase 3.2 新增 |

两者**不互相替代**：`life` 的控制器可以继续吃它的 19 维向量；
LDM 吃的是本模块产出的具名观测。**本模块不 import `life/controller.py`。**

## `nearby` 的拓扑缺口（必须知道）

计划 §9.5 设想的是**二维空间**里的 `sensor_radius = 5`。
但软环境的 `location` 是**纯标签，没有距离概念** —— 见
`soft_environment/config.py` 的 `DEFAULT_LOCATIONS` 注释
（"第一版是纯标签，没有空间距离概念"）。

所以本模块给两条路，**默认走第一条**：

```
radius <= 0（默认）   nearby = 同 zone。不引入任何新世界规则。
radius >  0            nearby = 把 cfg.locations 当**环**，取环距离 <= radius 的 zone。
                       ⚠️ 这是 Phase 3 的替身，不是真拓扑；一旦软环境有了空间距离，
                       本函数必须改成按真实距离筛选（届时 ring 实现直接删掉）。
```

`radius > 0` 时**必须**显式传 `locations`，否则报 `ValueError` ——
刻意不做"静默退回同 zone"，那会让"视野受限"变成一个看不见的空操作。

## 视野 → 实体列表

`DecisionContext.state.entities` **只能由视野产出**（`visible_entities()`）。
实体表示**直接复用** `entity_adapter` 的 `Entity`（`model_dump()`），
不另写一份 —— 这样 Brain 看到的目标 id 与 `Validator` 解析的 id 必然一致。

⚠️ `visible_entities()` **不含个体自己**：自身状态已经在 `observation["self"]` 里了，
再放一个 `organism:` 实体只是噪声（而且会让 target 头多一个永远不该选的目标）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from soft_environment.adapters.entity_adapter import (
    FOOD_TYPE,
    PROCESS_TYPE,
    entity_id,
    food_entity,
    process_entity,
)
from soft_environment.state import OrganismRecord, SoftWorldState

from bridge.zones import LOCATION_TYPE, zone_entity, zone_entity_id

DEFAULT_GOAL = "SURVIVE"


# --------------------------------------------------------------------------
# 三个观测块
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SelfView:
    """个体自己。**只有 6 个字段**（计划 §9.5 / Phase 3.2 规格）。

    `energy` / `health` 用**原始量**（与 `OrganismRecord` 同口径），
    `hunger` 本身已是归一化派生量（`1 - energy/energy_max`，由 `bridge.organism` 维护）。

    刻意**不暴露** `posture` / `knowledge` / `adaptation` / `copies`：
    规格明确"第一版只提供"这 6 个。要加是 Phase 4 的事，加之前先想清楚
    "生物真的能感知到自己的 posture 吗"。

    ⚠️ 字段名用 `self_view` 而不是 `self`：`dataclasses` 在字段名为 `self` 时
    会把 `__init__` 的首参改名成 `__dataclass_self__`（CPython 实现细节，
    不是文档化行为）。不依赖它。**JSON 形状仍然是 `"self"`**，见 `to_dict()`。
    """

    energy: float
    health: float
    hunger: float
    stress: float
    age: int
    location: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "energy": round(self.energy, 4),
            "health": round(self.health, 4),
            "hunger": round(self.hunger, 4),
            "stress": round(self.stress, 4),
            "age": self.age,
            "location": self.location,
        }


@dataclass(frozen=True)
class EnvironmentView:
    """环境。三个压力分量 + 两个全局规模 + tick。

    `food_count` / `process_count` 是**全局**存活数（不限于视野）——
    与 `NearbyView` 的可见数是一对：生物知道"世界上有多少"，
    但只知道"身边有几个"。这个不对称是刻意的。
    """

    cpu_pressure: float
    memory_pressure: float
    resource_pressure: float        # 语义是**稀缺度**：1 = 极度稀缺
    level: str                      # NORMAL / WARNING / CRITICAL / EMERGENCY
    food_count: int
    process_count: int
    tick: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu_pressure": round(self.cpu_pressure, 4),
            "memory_pressure": round(self.memory_pressure, 4),
            "resource_pressure": round(self.resource_pressure, 4),
            "level": self.level,
            "food_count": self.food_count,
            "process_count": self.process_count,
            "tick": self.tick,
        }


@dataclass(frozen=True)
class NearbyView:
    """视野内可交互的对象。

    `food` / `sandbox_process` 存的是 **Entity id**（`"food:000017"` /
    `"sandbox_process:000003"`），不是软环境对象 id —— 因为 `Decision.target_id`
    用的就是 Entity id，保持一致可以少一次转换。

    `locations` 是视野内的 zone 名。**这一条是 Phase 3.2 相对计划 §9.5 的补充**：
    `organism.move`（3.3）需要一个 target，而 target 只能是 zone ——
    所以视野必须包含候选 zone，否则动作空间里会有一个永远选不出合法目标的动作。
    """

    food: tuple[str, ...]
    sandbox_process: tuple[str, ...]
    locations: tuple[str, ...]
    food_energy: float              # 视野内食物总能量（`consume` 收益的直觉来源）

    @property
    def food_count(self) -> int:
        return len(self.food)

    @property
    def process_count(self) -> int:
        return len(self.sandbox_process)

    @property
    def location_count(self) -> int:
        return len(self.locations)

    def to_dict(self) -> dict[str, Any]:
        """**Brain 看到的形状**（计划 §9.5 的 `nearby`）。

        刻意**只给计数**，不给 id 列表：id 属于 `state.entities`，
        在观测里重复一遍只会让"观测"和"实体列表"两个来源漂移。
        """
        return {
            "food_count": self.food_count,
            "process_count": self.process_count,
            "location_count": self.location_count,
            "food_energy": round(self.food_energy, 4),
        }


@dataclass(frozen=True)
class OrganismObservation:
    """一个生物的完整观测。**这就是 Brain 能看到的一切。**

    `to_dict()` 的形状对齐计划 §9.5：

    ```json
    {
      "self":        {"energy": 32, "health": 0.86, "hunger": 0.68, "stress": 0.21,
                      "age": 7, "location": "zone_03"},
      "environment": {"cpu_pressure": 0.74, "memory_pressure": 0.31,
                      "resource_pressure": 0.53, "level": "WARNING",
                      "food_count": 21, "process_count": 9, "tick": 128},
      "nearby":      {"food_count": 3, "process_count": 7,
                      "location_count": 1, "food_energy": 61.2}
    }
    ```
    """

    self_view: SelfView
    environment: EnvironmentView
    nearby: NearbyView

    def to_dict(self) -> dict[str, Any]:
        return {
            "self": self.self_view.to_dict(),
            "environment": self.environment.to_dict(),
            "nearby": self.nearby.to_dict(),
        }


# --------------------------------------------------------------------------
# 视野
# --------------------------------------------------------------------------
def visible_locations(here: str, locations: Sequence[str] | None,
                      radius: int) -> tuple[str, ...]:
    """从 `here` 出发，按 `radius` 给出可见 zone（**确定性顺序**）。

    ```
    radius <= 0             → (here,)          不引入任何新世界规则（默认）
    radius >  0, 无 locations → ValueError
    radius >  0, 有 locations → 环距离 <= radius 的 zone，按 locations 原序
    ```

    环实现（`radius > 0`）是 **Phase 3 的替身**，不是真拓扑 —— 见模块 docstring。
    顺序按 `locations` 的下标升序（不是"从 here 开始"），
    这样同一视野在不同个体看来是同一个元组，便于比较与缓存。
    """
    if radius <= 0:
        return (here,)

    if locations is None:
        raise ValueError(
            "radius > 0 需要显式给出 locations（软环境没有空间距离，"
            "环邻域只是一个替身，必须由调用方声明用哪些 zone）"
        )
    zones = tuple(locations)
    n = len(zones)
    if n == 0:
        return (here,)
    if here not in zones:
        # 位置不在 zone 表里（不该发生）：退回只看自己，不猜邻居
        return (here,)

    span = min(int(radius), n // 2)
    if span * 2 + 1 >= n:
        return zones                       # 半径覆盖全表：给全表（避免取模重复）
    i = zones.index(here)
    idx = sorted({(i + d) % n for d in range(-span, span + 1)})
    return tuple(zones[j] for j in idx)


# --------------------------------------------------------------------------
# 观测
# --------------------------------------------------------------------------
def observe(state: SoftWorldState, rec: OrganismRecord, *,
            radius: int = 0,
            locations: Sequence[str] | None = None) -> OrganismObservation:
    """`SoftWorldState` + `OrganismRecord` → `OrganismObservation`。**只读。**

    视野内的食物 / 进程按 `state` 里的 dict 插入序输出 —— 确定性的
    （Phase 2a 的纪律：遍历用 dict 不用 set）。

    `rec.hunger` 是**读**出来的，不在本函数重算：派生量的唯一计算点是
    `bridge.organism.write_back()`。两处各算一份早晚漂掉。
    """
    visible = visible_locations(rec.location, locations, radius)

    food_ids: list[str] = []
    food_energy = 0.0
    for fid, food in state.resources.items():
        if food.alive and food.location in visible:
            food_ids.append(entity_id(FOOD_TYPE, fid))
            food_energy += food.energy

    proc_ids: list[str] = []
    for pid, proc in state.sandbox_processes.items():
        if proc.alive and proc.location in visible:
            proc_ids.append(entity_id(PROCESS_TYPE, pid))

    p = state.pressure
    return OrganismObservation(
        self_view=SelfView(
            energy=rec.energy,
            health=rec.health,
            hunger=rec.hunger,
            stress=rec.stress,
            age=rec.age,
            location=rec.location,
        ),
        environment=EnvironmentView(
            cpu_pressure=p.cpu,
            memory_pressure=p.memory,
            resource_pressure=p.resource,
            level=p.level,
            food_count=len(state.alive_food()),
            process_count=len(state.alive_processes()),
            tick=state.tick,
        ),
        nearby=NearbyView(
            food=tuple(food_ids),
            sandbox_process=tuple(proc_ids),
            locations=visible,
            food_energy=food_energy,
        ),
    )


# --------------------------------------------------------------------------
# 视野 → 实体列表（DecisionContext.state.entities）
# --------------------------------------------------------------------------
def visible_entities(state: SoftWorldState,
                     obs: OrganismObservation) -> list[dict[str, Any]]:
    """观测视野 → **数据集格式**的实体列表。**只读。**

    输出顺序固定：`food` → `sandbox_process` → `location`。

    表示直接复用 `entity_adapter.food_entity` / `process_entity`，
    于是"Brain 看到的目标"与"`Validator` 能解析的目标"必然一致。
    `location` 是软环境里唯一没有对应 Entity 的类型，由 `bridge/zones.py` 合成
    （**那里是 `location:` ID 的唯一真相源**，本函数不再自己拼字符串）。
    zone 实体**不带** `current` 之类的观察者相对字段 —— 理由见 `bridge/zones.py`。

    ⚠️ **不含个体自己**（理由见模块 docstring）。
    """
    want_food = set(obs.nearby.food)
    want_proc = set(obs.nearby.sandbox_process)

    out: list[dict[str, Any]] = []
    for fid, food in state.resources.items():
        if food.alive and entity_id(FOOD_TYPE, fid) in want_food:
            out.append(food_entity(food).model_dump())
    for pid, proc in state.sandbox_processes.items():
        if proc.alive and entity_id(PROCESS_TYPE, pid) in want_proc:
            out.append(process_entity(proc).model_dump())

    for zone in obs.nearby.locations:
        out.append(zone_entity(zone).model_dump())
    return out


# --------------------------------------------------------------------------
# 观测 → DecisionContext
# --------------------------------------------------------------------------
def history_entry(step: int,
                  decision: Mapping[str, Any] | None,
                  observation: Mapping[str, Any] | None) -> dict[str, Any]:
    """构造一条 `history` 记录（数据集格式：`{step, action, observation}`）。

    形状由 `ldm/model/encoding.py::_hist_positions` 读取的键决定：
    `action.action_type` / `action.tool_id` / `action.target_id`、
    `observation.tool_id` / `success` / `error` / `error_type`。
    """
    d = dict(decision or {})
    o = dict(observation or {})
    return {
        "step": step,
        "action": {
            "action_type": d.get("action_type", "tool_call"),
            "tool_id": d.get("tool_id"),
            "target_id": d.get("target_id"),
            "arguments": d.get("arguments") or {},
        },
        "observation": {
            "tool_id": o.get("tool_id"),
            "success": o.get("success"),
            "error": o.get("error"),
            "error_type": o.get("error_type"),
            "data": o.get("data") or {},
        },
    }


def to_decision_context(obs: OrganismObservation,
                        entities: Sequence[Mapping[str, Any]], *,
                        tools: Sequence[str],
                        goal: str = DEFAULT_GOAL,
                        parameters: Mapping[str, Any] | None = None,
                        history: Sequence[Mapping[str, Any]] | None = None
                        ) -> dict[str, Any]:
    """观测 + 视野实体 → LDM 的 `DecisionContext` dict。**纯函数。**

    刻意产出**数据集格式**（`state.entities` 是 list）——
    `ldm/model/encoding.py::entities_from_state` 优先读它，
    而 `TorchDecisionModel._is_dataset_context` 也用它区分格式；
    训练数据就是长这个样子的（见 `data_v2/train.jsonl`）。

    观测放在 `state.observation`：模型编码器目前**不读**它
    （它只读 task / history / entities），但运行时策略（3.3/3.4 的小策略、
    以及将来的 Brain）需要它，而且进 context 才能进 trace。
    """
    return {
        "task": {"goal": goal, "parameters": dict(parameters or {})},
        "state": {
            "entities": [dict(e) for e in entities],
            "relations": [],
            "observation": obs.to_dict(),
        },
        "tools": list(tools),
        "history": [dict(h) for h in (history or [])],
    }


__all__ = [
    "DEFAULT_GOAL",
    "EnvironmentView",
    "LOCATION_TYPE",
    "NearbyView",
    "OrganismObservation",
    "SelfView",
    "history_entry",
    "observe",
    "to_decision_context",
    "visible_entities",
    "visible_locations",
]
