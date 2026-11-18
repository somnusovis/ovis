"""Population 的**薄只读视图**（Stage 2）。

## 这个模块是什么，不是什么

```
SoftWorldState.organisms     ← 世界状态权威（soft_environment 侧）
SimulationEngine._organisms  ← runtime 权威（simulation 侧）
本模块                        ← 两者之上的**只读投影**，零状态
```

它是**视图**，不是**管理器**。三处都是权威的一部分，本模块不引入第四处。

### 允许做

- `living_view(state)` —— 有序的存活个体列表
- `get(state, organism_id)` —— 按 id 取一条
- 稳定迭代（`dict` 插入序，不用 `set`）
- alive 过滤

### 禁止做（**有测试锁着**）

- ❌ 持有状态（本模块没有模块级可变变量，没有类实例）
- ❌ 缓存状态（每次调用重新投影，不 memoize）
- ❌ 创建 runtime（那是 `bridge/loop.py` 的事）
- ❌ add / remove organism（世界容器归 `SoftEnvironment`）
- ❌ 修改 `WorldState`（所有函数都是只读；返回的是**投影**或**原对象引用**，不复制状态）

## identity

**`organism_id` 是唯一 identity key。** 没有别的名字空间、没有别名、没有数字索引。
`dict` 的插入序就是稳定顺序 —— `SoftWorldState.organisms` 用 `dict` 不用 `set`，
正是为了这个（见 `soft_environment/state.py` 模块 docstring）。

## 为什么不返回副本

返回 `OrganismRecord` 的**原对象引用**（不是 `copy`）是刻意的：

`bridge` 的动作链要**就地推进**这个 record（`bridge.actions` 直接改 `rec.energy` 等）。
如果这里返回副本，调用方改了副本、世界状态没变 —— 那是最坏的一类静默失败
（"跑完了但生物状态没动"）。所以本模块明确返回**世界状态里的那个对象**，
并把这个事实写进类型注解与 docstring。

需要快照式只读视图的调用方，请用 `bridge.organism.snapshot_view(rec)`。
"""

from __future__ import annotations

from soft_environment.state import OrganismRecord, SoftWorldState

__all__ = [
    "get",
    "ids",
    "living_ids",
    "living_view",
    "view",
]


# --------------------------------------------------------------------------
# 取
# --------------------------------------------------------------------------
def get(state: SoftWorldState, organism_id: str) -> OrganismRecord | None:
    """按 id 取个体。不存在返回 `None`。

    **返回的是世界状态里的原对象**（不是副本）—— 见模块 docstring。
    调用方若要推进它，改的就是权威状态；这是刻意的。
    """
    return state.organisms.get(organism_id)


def view(state: SoftWorldState) -> dict[str, OrganismRecord]:
    """`{organism_id: record}` —— **全部**个体（含已死），插入序即稳定序。

    ⚠️ 返回**新 dict**（浅拷贝容器），但 value 是原对象。
    这样调用方 `pop` / 遍历不会改到世界容器本身，而 record 仍是权威对象。
    """
    return dict(state.organisms)


def living_view(state: SoftWorldState) -> dict[str, OrganismRecord]:
    """`{organism_id: record}` —— 仅**存活**个体，插入序即稳定序。

    这是 population driving 的输入集合。与
    `SoftWorldState.alive_organisms()` 的差别只有一处：那边返回新 dict，
    这边语义上强调"给驱动器用"。**不做额外过滤、不做排序、不缓存。**
    """
    return {oid: rec for oid, rec in state.organisms.items() if rec.alive}


# --------------------------------------------------------------------------
# 列
# --------------------------------------------------------------------------
def ids(state: SoftWorldState) -> list[str]:
    """**全部** organism_id，稳定顺序（插入序）。"""
    return list(state.organisms.keys())


def living_ids(state: SoftWorldState) -> list[str]:
    """**存活** organism_id，稳定顺序（插入序）。

    这是 Stage 2 core invariant 的一侧：

    ```
    每个 tick boundary：
        alive organism IDs in WorldState
        ==
        runtime IDs available for population driving
    ```
    """
    return [oid for oid, rec in state.organisms.items() if rec.alive]
