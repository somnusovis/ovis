"""DecisionContext 协议(方案 3.4 / 4 节):Context Builder 输出、模型输入。"""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field

from ldm.core.schemas.task import Task


class DecisionContext(BaseModel):
    """结构化决策上下文,作为决策模型的唯一输入。"""

    task: Task
    state: dict = Field(default_factory=dict)
    tools: List[str] = Field(default_factory=list)
    history: List[dict] = Field(default_factory=list)
