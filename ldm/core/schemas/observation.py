"""Observation 协议(方案 2.4 节):工具执行结果或环境观察结果。"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field

from ldm import PROTOCOL_VERSION
from ldm.core.schemas.world_state import utc_now


class Observation(BaseModel):
    """工具执行结果,用于更新状态或反馈给模型。"""

    tool_id: str
    success: bool
    data: Optional[dict] = None
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=utc_now)
    version: str = PROTOCOL_VERSION
