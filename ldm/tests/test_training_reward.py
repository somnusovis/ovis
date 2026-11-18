"""奖励函数测试(按用户方案 reward 表)。"""

from ldm.training.reward.reward import RewardConfig, RuleRewardFunction

SCENARIO = {"scenario_id": "S1", "level": 2, "expected": {"file": "config.yaml"}}


def make_record(step, tool_id=None, args=None, success=True, error=None, action_type="tool_call", reason=None):
    decision = {"action_type": action_type, "tool_id": tool_id, "arguments": args or {}}
    if reason:
        decision["reason"] = reason
    return {
        "step": step,
        "decision": decision,
        "observation": {"success": success, "error": error},
    }


def test_clean_successful_episode_scores_positive():
    records = [
        make_record(1, "filesystem.read", {"path": "config.yaml"}),
        make_record(2, action_type="finish", reason="read_completed"),
    ]
    score = RuleRewardFunction().score_episode(records, SCENARIO)
    assert score.flags["task_done"] is True
    assert score.total >= RewardConfig().task_complete  # 至少拿到完成奖励


def test_invalid_action_penalized():
    records = [
        make_record(1, "system.command", success=False, error="PERMISSION_DENIED: missing ['execute']"),
        make_record(2, "filesystem.read", {"path": "config.yaml"}),
        make_record(3, action_type="finish", reason="read_completed"),
    ]
    score = RuleRewardFunction().score_episode(records, SCENARIO)
    assert score.breakdown["invalid_action"] == RewardConfig().invalid_action


def test_tool_failure_and_redundant_call_penalized():
    records = [
        make_record(1, "filesystem.read", {"path": "ghost.txt"}, success=False, error="ToolError: not found"),
        make_record(2, "filesystem.read", {"path": "config.yaml"}),
        make_record(3, "filesystem.read", {"path": "config.yaml"}),  # 重复调用
        make_record(4, action_type="finish", reason="read_completed"),
    ]
    score = RuleRewardFunction().score_episode(records, SCENARIO)
    assert score.breakdown["tool_failure"] == RewardConfig().tool_failure
    assert score.breakdown["redundant_call"] == RewardConfig().redundant_call


def test_unfinished_episode_penalized():
    records = [make_record(1, "filesystem.list", {})]
    score = RuleRewardFunction().score_episode(records, SCENARIO)
    assert score.flags["task_done"] is False
    assert score.breakdown["step_limit"] == RewardConfig().step_limit
    assert score.total < 0


def test_alignment_bonus_against_teacher():
    student = [
        make_record(1, "filesystem.read", {"path": "config.yaml"}),
        make_record(2, action_type="finish", reason="read_completed"),
    ]
    teacher = [
        make_record(1, "filesystem.read", {"path": "config.yaml"}),
        make_record(2, action_type="finish", reason="read_completed"),
    ]
    score = RuleRewardFunction().score_episode(student, SCENARIO, teacher_records=teacher)
    assert score.breakdown["align_tool"] == RewardConfig().correct_tool
    assert score.breakdown["align_args"] == RewardConfig().correct_args
