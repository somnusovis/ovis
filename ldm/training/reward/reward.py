"""奖励设计(用户方案中的 reward 表):

    正确工具 +1 / 正确目标 +1 / 正确参数 +1(与教师示范按步对齐时)
    发现任务目标(关键观察) +5
    完成任务        +10
    无意义重复调用   -1
    非法动作(Validator 拒绝) -5
    工具失败         -2
    超过步数未完成    -5

Reward 只依赖轨迹 + 场景标准答案,不依赖任何具体模型/Agent——
RL 阶段可把它接到 reset()/step() 训练环境里复用。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from ldm.training.generator.runner import check_expected


@dataclass
class RewardConfig:
    correct_tool: float = 1.0
    correct_target: float = 1.0
    correct_args: float = 1.0
    goal_progress: float = 5.0
    task_complete: float = 10.0
    redundant_call: float = -1.0
    invalid_action: float = -5.0
    tool_failure: float = -2.0
    step_limit: float = -5.0


@dataclass
class EpisodeScore:
    total: float
    breakdown: dict[str, float] = field(default_factory=dict)
    flags: dict[str, bool] = field(default_factory=dict)


_BLOCKING_CODES = ("PERMISSION_DENIED", "INVALID_", "TOOL_NOT_FOUND", "PATH_FORBIDDEN")


class RuleRewardFunction:
    """按规则表给一条 episode 轨迹打分。

    teacher_records 可选:提供时按步号对齐,计算工具/目标/参数对齐奖励。
    """

    def __init__(self, config: RewardConfig | None = None):
        self.cfg = config or RewardConfig()

    def score_episode(
        self,
        records: list[dict[str, Any]],
        spec_dict: dict[str, Any],
        teacher_records: list[dict[str, Any]] | None = None,
    ) -> EpisodeScore:
        cfg = self.cfg
        breakdown: dict[str, float] = {}
        seen_calls: set[tuple] = set()
        tool_ok = target_ok = args_ok = steps_aligned = 0

        for record in records:
            decision = record.get("decision") or {}
            observation = record.get("observation") or {}
            if decision.get("action_type") == "finish":
                continue

            error = str(observation.get("error") or "")
            if any(error.startswith(code) for code in _BLOCKING_CODES):
                breakdown["invalid_action"] = breakdown.get("invalid_action", 0.0) + cfg.invalid_action
                continue
            if observation.get("success") is False:
                breakdown["tool_failure"] = breakdown.get("tool_failure", 0.0) + cfg.tool_failure

            call_key = (decision.get("tool_id"), _json_key(decision.get("arguments") or {}))
            if call_key in seen_calls:
                breakdown["redundant_call"] = breakdown.get("redundant_call", 0.0) + cfg.redundant_call
            seen_calls.add(call_key)

            if teacher_records is not None:
                align = _alignment_bonus(record, teacher_records)
                if align is not None:
                    tool_ok += align[0]
                    target_ok += align[1]
                    args_ok += align[2]
                    steps_aligned += 1

        if steps_aligned:
            breakdown["align_tool"] = cfg.correct_tool * tool_ok
            breakdown["align_target"] = cfg.correct_target * target_ok
            breakdown["align_args"] = cfg.correct_args * args_ok

        task_done, _reason = check_expected(
            spec_dict.get("expected") or {},
            "finished" if records and (records[-1].get("decision") or {}).get("action_type") == "finish" else "unterminated",
            (records[-1].get("decision") or {}).get("reason") if records else None,
            records,
        )
        if task_done:
            breakdown["task_complete"] = cfg.task_complete
            if spec_dict.get("expected"):
                breakdown["goal_progress"] = cfg.goal_progress
        else:
            breakdown["step_limit"] = cfg.step_limit

        return EpisodeScore(
            total=round(sum(breakdown.values()), 2),
            breakdown={k: round(v, 2) for k, v in breakdown.items()},
            flags={"task_done": task_done},
        )


def _alignment_bonus(student_record: dict[str, Any], teacher_records: list[dict[str, Any]]) -> tuple[int, int, int] | None:
    """按步号对齐教师决策,返回 (tool, target, args) 三个 0/1;任一方是 finish 则不计。"""
    step = student_record.get("step")
    teacher_step = next((r for r in teacher_records if r.get("step") == step), None)
    if teacher_step is None:
        return None
    s_dec = student_record.get("decision") or {}
    t_dec = teacher_step.get("decision") or {}
    if s_dec.get("action_type") == "finish" or t_dec.get("action_type") == "finish":
        return None
    return (
        1 if s_dec.get("tool_id") == t_dec.get("tool_id") else 0,
        1 if s_dec.get("target_id") == t_dec.get("target_id") else 0,
        1 if _json_key(s_dec.get("arguments") or {}) == _json_key(t_dec.get("arguments") or {}) else 0,
    )


def _json_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, default=str)
