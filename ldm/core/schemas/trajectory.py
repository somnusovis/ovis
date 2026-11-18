"""Trajectory 记录协议(方案 2.5 节、第 9 节)。

每一步完整轨迹,JSONL 每行一个对象,用于离线训练和评估。
敏感信息在导出时脱敏(见 data/exporter.py)。
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class TrajectoryStep(BaseModel):
    """单个决策步骤的完整记录。"""

    step: int
    state: dict = Field(default_factory=dict)  # WorldState 序列化
    context: dict = Field(default_factory=dict)  # 输入给模型的上下文
    decision: dict = Field(default_factory=dict)  # 模型输出的 Decision
    observation: dict = Field(default_factory=dict)  # Observation 结果
    next_state: dict = Field(default_factory=dict)  # 更新后的 WorldState
    episode_id: Optional[str] = None

    def to_json(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
