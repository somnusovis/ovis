"""任务描述(方案 3.4 节上下文构建的输入之一)。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Task(BaseModel):
    """结构化任务:目标 + 参数,不含自然语言。

    goal 使用预定义枚举值,如 READ_CONFIG / FIND_FILE /
    IDENTIFY_PORT_OWNER / INSPECT_PROCESS / LIST_DIRECTORY。
    """

    goal: str
    parameters: dict = Field(default_factory=dict)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()
