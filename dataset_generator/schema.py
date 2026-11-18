"""dataset_generator 的基础 Schema 层(依赖方向最底层,见设计约束 25 节)。

复用原则:
- Task / Decision / ToolSpec / ToolParam 直接复用 ldm.core.schemas(协议层不重复定义);
- Entity 复用 ldm.world.entity.Entity(格式 {"id","type","attributes"} 与规范一致)。

训练数据专用(与运行时协议格式不同,因此在本包内定义,不改动 ldm 协议):
- Relation            {"source","relation","target"}(ldm.world.relation.Relation 字段名为 name)
- SimObservation      error 为结构化 dict {"type","target_id"}(ldm Observation.error 为 str)
- TrajectoryRecord    规范 10 节格式:episode_id/step/task/state/context/
                      available_tools/decision/observation/next_state/done
- HardNegativeRecord  规范 20 节:hard_negative.jsonl 的记录格式
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

from ldm.core.schemas.decision import Decision
from ldm.core.schemas.task import Task
from ldm.core.schemas.tool_spec import ToolParam, ToolSpec
from ldm.world.entity import Entity

# ---------------------------------------------------------------------------
# 实体类型(规范 4 节)与 ID 前缀
# ---------------------------------------------------------------------------

ENTITY_TYPES = (
    "machine",
    "user",
    "group",
    "directory",
    "file",
    "process",
    "socket",
    "port",
    "network_interface",
    "ip_address",
    "runtime",
    "service",
    "package",
)

# type -> ID 前缀(如 file:102 / dir:10 / proc:100 / port:8080)
ID_PREFIX = {
    "machine": "machine",
    "user": "user",
    "group": "group",
    "directory": "dir",
    "file": "file",
    "process": "proc",
    "socket": "sock",
    "port": "port",
    "network_interface": "netif",
    "ip_address": "ip",
    "runtime": "rt",
    "service": "svc",
    "package": "pkg",
}

# 各工具允许的 target 实体类型(None 表示无 target,全局工具)
TOOL_TARGET_TYPES: dict[str, Optional[tuple[str, ...]]] = {
    "filesystem.list": ("directory",),
    "filesystem.stat": ("file", "directory"),
    "filesystem.read": ("file",),
    "process.list": None,
    "process.inspect": ("process",),
    "network.sockets": None,
    "network.interfaces": None,
    "runtime.list": None,
    "service.list": None,
    "finish": None,
}


# ---------------------------------------------------------------------------
# 关系(规范 5 节)
# ---------------------------------------------------------------------------

LOCATED_IN = "located_in"
CONTAINS = "contains"
OWNED_BY = "owned_by"
CHILD_OF = "child_of"
PARENT_OF = "parent_of"
RUNS = "runs"
OPENS = "opens"
LISTENS_ON = "listens_on"
CONNECTED_TO = "connected_to"
USES_RUNTIME = "uses_runtime"
INSTALLED_AT = "installed_at"
BELONGS_TO = "belongs_to"
# 规范 5 节为"至少支持",以下为保持世界自洽所需补充的关系
HAS_INTERFACE = "has_interface"
HAS_IP = "has_ip"

RELATIONS = (
    LOCATED_IN,
    CONTAINS,
    OWNED_BY,
    CHILD_OF,
    PARENT_OF,
    RUNS,
    OPENS,
    LISTENS_ON,
    CONNECTED_TO,
    USES_RUNTIME,
    INSTALLED_AT,
    BELONGS_TO,
    HAS_INTERFACE,
    HAS_IP,
)

# 互逆关系对(校验器检查双向一致)
INVERSE_RELATIONS = {
    LOCATED_IN: CONTAINS,
    CONTAINS: LOCATED_IN,
    CHILD_OF: PARENT_OF,
    PARENT_OF: CHILD_OF,
}


class Relation(BaseModel):
    """source --relation--> target 的有向边(规范 5 节格式)。"""

    source: str
    relation: str
    target: str


# ---------------------------------------------------------------------------
# Observation(规范 9 节:结构化 error)
# ---------------------------------------------------------------------------


class SimObservation(BaseModel):
    """模拟工具执行结果。失败时 error = {"type", "target_id", "detail"?}。"""

    tool_id: str
    success: bool
    data: Optional[dict[str, Any]] = None
    error: Optional[dict[str, Any]] = None

    @staticmethod
    def ok(tool_id: str, data: dict[str, Any]) -> "SimObservation":
        return SimObservation(tool_id=tool_id, success=True, data=data, error=None)

    @staticmethod
    def fail(tool_id: str, error_type: str, target_id: Optional[str] = None, detail: str = "") -> "SimObservation":
        err: dict[str, Any] = {"type": error_type, "target_id": target_id}
        if detail:
            err["detail"] = detail
        return SimObservation(tool_id=tool_id, success=False, data=None, error=err)


# ---------------------------------------------------------------------------
# Trajectory(规范 10 节)
# ---------------------------------------------------------------------------


class TrajectoryRecord(BaseModel):
    """JSONL 一行 = 一个决策步骤。"""

    episode_id: str
    step: int
    task: dict[str, Any]
    state: dict[str, Any]
    context: dict[str, Any]
    available_tools: list[dict[str, Any]]
    decision: dict[str, Any]
    observation: dict[str, Any]
    next_state: dict[str, Any]
    done: bool


# ---------------------------------------------------------------------------
# Hard Negative(规范 20 节)
# ---------------------------------------------------------------------------


class NegativeCandidate(BaseModel):
    """一个"看起来合理但错误"的候选 Decision。"""

    decision: dict[str, Any]
    kind: str  # same_name_other_entity / similar_name / wrong_tool / finish_early / repeat_last / hint_target


class HardNegativeRecord(BaseModel):
    """hard_negative.jsonl 一行:一个决策点上的正确答案 + 干扰候选。"""

    episode_id: str
    step: int
    task: dict[str, Any]
    goal: str
    state: dict[str, Any]
    correct_decision: dict[str, Any]
    negatives: list[NegativeCandidate]
