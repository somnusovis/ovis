"""工具执行桥接模块(保持方案第 12 节目录结构)。

实际执行逻辑在 ldm.executor.executor.ToolExecutor,
此处提供便捷转发,避免两处实现漂移。
"""

from __future__ import annotations

from ldm.core.schemas.decision import Decision
from ldm.core.schemas.observation import Observation
from ldm.executor.executor import ToolExecutor


def execute_decision(registry, decision: Decision, **kwargs) -> Observation:
    """便捷入口:直接用注册表执行一个(已通过验证的)决策。"""
    return ToolExecutor(registry, **kwargs).execute(decision)


__all__ = ["execute_decision", "ToolExecutor"]
