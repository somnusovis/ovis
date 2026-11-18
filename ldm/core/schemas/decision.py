"""Decision 协议(方案 2.3 节)与验证结果(3.6 节)。"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from ldm import PROTOCOL_VERSION


class Decision(BaseModel):
    """模型输出的决策结果(严格结构化,避免自由文本)。"""

    action_type: Literal["tool_call", "finish", "invalid"]
    tool_id: Optional[str] = None
    target_id: Optional[str] = None
    # ---- Phase 3.6 / 裁定 B（用户 2026-09-22 定案）----
    #
    # **内部状态意图，不是第五个 Action。**
    #
    #     Action   决定"做什么"        → 进 Action Registry / Executor
    #     posture  决定"以什么状态做"  → **不进** Registry / Executor，只是一次状态转移
    #
    # 所以动作空间仍然只有 4 个：
    #
    #     organism.search / organism.move / organism.eat / organism.rest
    #
    # 合法值 = `life.config.POSTURES`（`latent` / `balanced` / `aggressive`）。
    # 刻意**不在这里再写一份枚举** —— `life` 是唯一权威，两处写迟早漂掉。
    #
    # `None` = 本 tick 不改变姿态。
    #
    # ⚠️ 提交时机由 `bridge.actions.commit_posture` 管：**只有动作执行成功才提交**。
    posture: Optional[str] = None
    arguments: dict = Field(default_factory=dict)
    reason: Optional[str] = None  # finish/invalid 时的原因说明
    version: str = PROTOCOL_VERSION


class ValidationResult(BaseModel):
    """Validator 校验结果(方案 3.6 节失败策略)。

    code 取值:TOOL_NOT_FOUND / INVALID_PARAMS / PERMISSION_DENIED /
    INVALID_TARGET / PATH_FORBIDDEN / INVALID_ACTION。
    """

    ok: bool
    code: Optional[str] = None
    reason: Optional[str] = None
