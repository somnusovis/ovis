"""Evaluation Agent 测试:双通道评分 + 错题回灌。"""

import pytest

from ldm.core.schemas.decision import Decision
from ldm.evaluation.evaluator import EvaluationAgent
from ldm.model.decision_model import RuleBasedModel
from ldm.training.generator.generator import ScenarioGenerator
from ldm.training.generator.runner import ScenarioRunner
from ldm.training.hard_examples.store import HardExampleStore
from ldm.training.teacher.teacher import RuleTeacher

RUNNER = ScenarioRunner(max_steps=10)


class WrongToolModel:
    """总是选错工具的学生(应被评估器抓出并产出错题)。"""

    def decide(self, context):
        return Decision(action_type="tool_call", tool_id="process.inspect", arguments={})


def test_rule_teacher_self_evaluation_is_perfect():
    """教师与标准答案同源,自评估应满分(评估器健全性检查)。"""
    scenarios = ScenarioGenerator(seed=3).generate(4, levels=[1, 2, 3, 4])
    teacher_runs = {s.scenario_id: RUNNER.run(RuleTeacher(), s) for s in scenarios}
    store = HardExampleStore()
    evaluator = EvaluationAgent(runner=RUNNER, hard_example_store=store)
    report = evaluator.evaluate(RuleBasedModel(), scenarios, teacher_runs=teacher_runs)
    metrics = report.metrics()
    assert metrics["task_completion_rate"] == 1.0
    assert metrics["hard_example_count"] == 0


def test_wrong_tool_student_produces_hard_examples():
    scenarios = ScenarioGenerator(seed=5).generate(2, levels=[2])
    teacher_runs = {s.scenario_id: RUNNER.run(RuleTeacher(), s) for s in scenarios}
    store = HardExampleStore()
    evaluator = EvaluationAgent(runner=RUNNER, hard_example_store=store)
    report = evaluator.evaluate(WrongToolModel(), scenarios, teacher_runs=teacher_runs)
    metrics = report.metrics()
    assert metrics["task_completion_rate"] == 0.0
    assert metrics["hard_example_count"] > 0
    assert store, "错题集应非空"
    example = store.all()[0]
    assert example.source == "hard_example"
    assert example.label["tool_id"] == "filesystem.read"  # 错题带教师正确动作
    assert example.context["_diagnostics"]["error_type"] == "wrong_tool"
    assert example.context["_diagnostics"]["student_decision"]["tool_id"] == "process.inspect"


def test_metrics_recover_rate():
    from ldm.evaluation.metrics import aggregate_metrics

    rows = [
        {"task_success": True, "steps_tool_correct": 2, "steps_target_correct": 2,
         "steps_args_correct": 2, "steps_compared": 2, "valid_decisions": 3,
         "total_decisions": 3, "had_tool_failure": True, "hard_examples": 0},
        {"task_success": False, "steps_tool_correct": 0, "steps_target_correct": 0,
         "steps_args_correct": 0, "steps_compared": 2, "valid_decisions": 2,
         "total_decisions": 4, "had_tool_failure": True, "hard_examples": 2},
    ]
    metrics = aggregate_metrics(rows)
    assert metrics["task_completion_rate"] == 0.5
    assert metrics["tool_selection_accuracy"] == 0.5
    assert metrics["valid_action_rate"] == 0.7143  # 5/7,指标按方案保留 4 位
    assert metrics["recovery_rate"] == 0.5  # 两次有故障,一次恢复
