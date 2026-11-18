"""评估指标(方案 10 节关键指标 + 错误分类)。"""

from __future__ import annotations

from typing import Any

# 错误分类(诊断后进入错题集 error_type)
ERROR_WRONG_TOOL = "wrong_tool"
ERROR_WRONG_TARGET = "wrong_target"
ERROR_WRONG_ARGS = "wrong_args"
ERROR_INVALID_ACTION = "invalid_action"
ERROR_TOOL_FAILURE = "tool_failure"
ERROR_NOT_FINISHED = "not_finished"
ERROR_TASK_FAILED = "task_failed"  # 提前 finish 但未达成标准答案,且无可对齐步骤


def aggregate_metrics(scenario_evals: list[dict[str, Any]]) -> dict[str, Any]:
    """方案 10 节指标:
    - 任务完成率:在规定步数内按标准答案完成任务的比例
    - 工具选择准确率 / 目标准确率 / 参数准确率:与教师示范逐步对齐的比例
    - 有效行动率:通过 Validator 的决策比例
    - 恢复率:出现工具失败后仍完成任务的场景比例
    """
    n = len(scenario_evals)
    if n == 0:
        return {"episodes": 0}
    completed = sum(1 for e in scenario_evals if e["task_success"])
    tool_correct = sum(e["steps_tool_correct"] for e in scenario_evals)
    target_correct = sum(e["steps_target_correct"] for e in scenario_evals)
    args_correct = sum(e["steps_args_correct"] for e in scenario_evals)
    steps_total = sum(e["steps_compared"] for e in scenario_evals)
    valid_actions = sum(e["valid_decisions"] for e in scenario_evals)
    decisions_total = sum(e["total_decisions"] for e in scenario_evals)
    with_failure = [e for e in scenario_evals if e["had_tool_failure"]]
    recovered = sum(1 for e in with_failure if e["task_success"])

    def ratio(num: int, den: int) -> float:
        return round(num / den, 4) if den else 0.0

    return {
        "episodes": n,
        "task_completion_rate": ratio(completed, n),
        "tool_selection_accuracy": ratio(tool_correct, steps_total),
        "target_accuracy": ratio(target_correct, steps_total),
        "argument_accuracy": ratio(args_correct, steps_total),
        "valid_action_rate": ratio(valid_actions, decisions_total),
        "recovery_rate": ratio(recovered, len(with_failure)),
        "hard_example_count": sum(e["hard_examples"] for e in scenario_evals),
    }
