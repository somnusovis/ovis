"""`bridge/` —— `life/`（生命）与 `ldm/`（脑）之间**唯一**的适配层。

## 为什么存在

计划 §5.2 的架构裁决：**`life/` 冻结复用，不新建第二套 `organism/` + `evolution/`。**

```
life/   管「生命」 → organism / env / host / evolution / fitness / controller
ldm/    管「脑」   → model / context / executor / core
bridge/ 管「接」   → 本目录，唯一的适配层
```

## 方向纪律（Phase 2a/2b 硬约束）

```
soft_environment  ◀──单向──  bridge  ──单向──▶  life / ldm
```

- `bridge` **可以**依赖 `soft_environment`、`life`、`ldm`；
- `soft_environment` **不得**依赖 `bridge`（也不得依赖 `life`）—— 有子进程测试锁着；
- `bridge` 的投影函数**不得修改**任何输入对象，**不得**持有全局可变状态。

理由：Phase 2a 已经实测证明 `snapshot → restore → 逐位一致`。
一旦 bridge 持有可变状态或反写输入，这条不变量立刻失效，
后面 Phase 3/4 的学习 / hard example / 行为回放全部没有可信基线。

## 当前内容

| 模块 | 职责 | 阶段 |
|---|---|---|
| `metabolism` | 进程资源 → 宿主资源投影（纯函数） | 2b-A ✅ |
| `organism` | `life.OrganismState` ↔ `OrganismRecord` ↔ `Entity` | Phase 3.1 ✅ |
| `sensor` | 软环境 → 生物可观测信号 → `DecisionContext` | Phase 3.2 ✅ |
| `host` | 软环境 → `life.HostState`（含确定性派生 jitter） | Phase 3.3 ✅ |
| `zones` | zone → `Entity`（`location:<zone>` ID 的唯一真相源） | Phase 3.4.1 ✅ |
| `actions` | 生物动作 → 现有 `Validator` / `Executor` → 软环境 | Phase 3.4.2 ✅ |
| `loop` | 闭环 Runtime（`OrganismRuntime` / `survive_policy`） | Phase 3.4.4 ✅ |
| `brain_adapter` | 观测 → `ldm` `decode_batch` | Phase 4 |
| `genome` / `lifecycle` / `reproduction` / `memory` | 生命机制桥接 | Phase 3+ |

本模块用 PEP 562 惰性导出：**导入 `bridge` 不应拉起 `soft_environment` / `life` / `torch`。**
"""

from __future__ import annotations

from typing import Any

# 名字 → 所在子模块。惰性：只有真的取属性时才 import。
_EXPORTS: dict[str, str] = {
    "HostResourceProjection": "metabolism",
    "ProcessLoadProjection": "metabolism",
    "available_budget": "metabolism",
    "default_budgets": "metabolism",
    "project_from_state": "metabolism",
    "project_process_load": "metabolism",
    "resolve_budgets": "metabolism",
    "to_environment_pressure": "metabolism",
    # ---- Phase 3.1：生物实体适配 ----
    "ORGANISM_TYPE": "organism",
    "organism_entity": "organism",
    "organism_entity_id": "organism",
    "to_life_state": "organism",
    "write_back": "organism",
    # ---- Phase 3.2：生物传感器 ----
    "OrganismObservation": "sensor",
    "observe": "sensor",
    "to_decision_context": "sensor",
    "visible_entities": "sensor",
    "visible_locations": "sensor",
    # ---- Phase 3.3：HostState 桥 ----
    "DEFAULT_JITTER_AMPLITUDE": "host",
    "JITTER_CHANNELS": "host",
    "SUSPICION_START": "host",
    "derive_jitter": "host",
    "project_host_state": "host",
    "truth_host_state": "host",
    "update_suspicion": "host",
    # ---- Phase 3.4.1：Zone 实体 ----
    "LOCATION_TYPE": "zones",
    "sync_zones": "zones",
    "zone_entity": "zones",
    "zone_entity_id": "zones",
    "zone_of_entity_id": "zones",
    # ---- Phase 3.4.2：动作适配 ----
    "ACTION_TO_LIFE_BEHAVIOR": "actions",
    "ActorBinding": "actions",
    "ORGANISM_TOOLS": "actions",
    "TARGET_TYPE_BY_TOOL": "actions",
    "TOOL_SPECS": "actions",
    "advance_suspicion": "actions",
    "apply_action": "actions",
    "build_registry": "actions",
    "instantiate_arguments": "actions",
    # ---- Phase 4-B：死亡判定（裁定 2）----
    "DEATH_AGE_LIMIT": "actions",
    "DEATH_CAUSES": "actions",
    "DEATH_HEALTH_ZERO": "actions",
    "DEATH_HEALTH_ZERO_CURRENTLY_UNREACHABLE": "actions",
    "DEATH_STARVATION": "actions",
    "check_and_apply_death": "actions",
    # ---- Phase 3.6 / 裁定 B：posture 是状态转移，不是工具 ----
    "commit_posture": "actions",
    # ---- Phase 3.4.4：闭环 Runtime ----
    "OrganismRuntime": "loop",
    "survive_policy": "loop",
    "make_survive_policy": "loop",
    # ---- Phase 4-B / R4：迁移需求判定（move 的两个分支）----
    "DEFAULT_MOVE_NEED": "needs",
    "MoveNeedConfig": "needs",
    "REASON_EXPOSURE": "needs",
    "REASON_RESOURCE": "needs",
    "ZoneEnergy": "needs",
    "move_need": "needs",
    "move_target": "needs",
    "need_move_exposure": "needs",
    "need_move_resource": "needs",
    "should_move": "needs",
    "zone_energy": "needs",
    # ---- Phase 3.6：restore 时从行为日志重建 Runtime ----
    "history_from_trace": "loop",
    "runtime_from_trace": "loop",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:  # PEP 562
    module_name = _EXPORTS.get(name)
    if module_name is not None:
        import importlib

        module = importlib.import_module(f"bridge.{module_name}")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
