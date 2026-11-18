"""统一数据协议(方案第 2 节):WorldState / ToolSpec / Decision / Observation / Trajectory。

所有模块之间仅传递这些 Pydantic 模型(可序列化为 JSON),
保证模块低耦合、可替换,并通过 Pydantic 自动校验字段与类型。
"""

from ldm.core.schemas.context import DecisionContext
from ldm.core.schemas.decision import Decision, ValidationResult
from ldm.core.schemas.observation import Observation
from ldm.core.schemas.task import Task
from ldm.core.schemas.tool_spec import ToolParam, ToolSpec
from ldm.core.schemas.trajectory import TrajectoryStep
from ldm.core.schemas.world_state import (
    EnvironmentEvent,
    HardwareState,
    NetworkState,
    RuntimeState,
    SystemState,
    WorldState,
)

__all__ = [
    "EnvironmentEvent",
    "WorldState",
    "SystemState",
    "HardwareState",
    "NetworkState",
    "RuntimeState",
    "ToolParam",
    "ToolSpec",
    "Decision",
    "ValidationResult",
    "Observation",
    "Task",
    "DecisionContext",
    "TrajectoryStep",
]
