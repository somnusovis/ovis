"""终止策略(方案 3.8 节第 5 步):finish / 轮次上限 / 连续非法动作上限。"""

from __future__ import annotations

from dataclasses import dataclass

from ldm.core.schemas.decision import Decision


@dataclass
class TerminationPolicy:
    max_steps: int = 20
    invalid_action_limit: int = 3  # 连续非法动作达到上限即终止,防止死循环

    def check(self, step: int, decision: Decision, invalid_streak: int) -> tuple[bool, str]:
        """返回 (是否终止, 原因)。step 为即将开始的步号(从 1 起)。"""
        if decision.action_type == "finish":
            return True, "finished"
        if step > self.max_steps:
            return True, "max_steps_reached"
        if invalid_streak >= self.invalid_action_limit:
            return True, "invalid_action_loop"
        return False, ""
