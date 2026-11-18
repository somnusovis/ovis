"""ToolSpec 协议(方案 2.2 节):描述可用工具及其能力。"""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field

from ldm import PROTOCOL_VERSION


class ToolParam(BaseModel):
    """工具参数定义。"""

    name: str
    type: str  # "string", "int", "float", "bool", "list"
    description: str = ""
    required: bool = True


class ToolSpec(BaseModel):
    """工具规格,注册到统一 ToolCatalog。"""

    tool_id: str  # 唯一标识,如 "filesystem.read"
    description: str
    parameters: List[ToolParam] = Field(default_factory=list)
    permissions: List[str] = Field(default_factory=list)  # 权限标签,如 ["read"]
    risk_level: str = "low"  # "low" | "medium" | "high"

    # 该工具的 `Decision.target_id` **允许落在哪些实体类型上**。
    #
    # 空列表 = **不约束**（默认，向后兼容）—— 已有工具一个字节的行为都不变。
    #
    # 为什么需要它：`Validator._check_target` 原先只在**存在性**上把关，
    # 类型校验散落在各 handler 里，于是"目标类型错"返回的是
    # `success=False` 而不是 `INVALID_TARGET` —— 模型拿不到明确反馈。
    #
    # 用法：
    #   ToolSpec(tool_id="organism.move", ..., target_types=["location"])
    #   → target 是 food 时,`Validator` 在执行前直接返回 INVALID_TARGET
    #
    # 与 `_FS_TOOL_IDS` 的关系：那里是**历史遗留的硬编码**（filesystem.read/list
    # 只认 file/directory），保留不动；新工具一律走本字段。
    target_types: List[str] = Field(default_factory=list)

    version: str = PROTOCOL_VERSION
