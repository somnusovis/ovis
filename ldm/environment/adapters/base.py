"""EnvironmentAdapter 协议(Phase 10 §二):真实环境 ↔ 统一 WorldState。

适配器是唯一允许接触真实 OS 层(psutil / os / socket)的边界;
模型与 Agent Loop 只能看到 WorldState / Decision / Observation 协议。
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class EnvironmentAdapter(Protocol):
    """统一环境适配器接口。"""

    def collect(self) -> Any:
        """采集环境,返回实体-关系图世界(含 bootstrap 可见状态)。"""
        ...

    def refresh(self, events: Any = None) -> Any:
        """增量/全量刷新环境状态。"""
        ...
