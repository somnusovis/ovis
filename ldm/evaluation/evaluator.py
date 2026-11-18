"""Evaluation Agent:让学生模型在合成场景上"考试"。

评分依据(双通道):
1. 标准答案:场景 expected 是否达成(任务完成);
2. 教师示范:同一场景下逐步对比学生的工具/目标/参数选择(过程正确性)。

失败场景自动产出错题(学生当时的 context + 教师的正确动作)
写入 HardExampleStore,回灌下一轮训练。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ldm.core.protocols.model_interface import DecisionModel
from ldm.evaluation.metrics import (
    ERROR_INVALID_ACTION,
    ERROR_NOT_FINISHED,
    ERROR_TASK_FAILED,
    ERROR_TOOL_FAILURE,
    ERROR_WRONG_ARGS,
    ERROR_WRONG_TARGET,
    ERROR_WRONG_TOOL,
)
from ldm.training.generator.runner import ScenarioRunResult, ScenarioRunner, check_expected
from ldm.training.hard_examples.store import HardExampleStore
from ldm.training.teacher.teacher import Teacher


@dataclass
class ScenarioEvaluation:
    scenario_id: str
    level: int
    task_success: bool
    stop_reason: str
    final_reason: str | None
    steps_tool_correct: int = 0
    steps_target_correct: int = 0
    steps_args_correct: int = 0
    steps_compared: int = 0
    valid_decisions: int = 0
    total_decisions: int = 0
    had_tool_failure: bool = False
    hard_examples: int = 0
    error_types: list[str] = field(default_factory=list)


@dataclass
class EvaluationReport:
    scenarios: list[ScenarioEvaluation] = field(default_factory=list)

    def metrics(self) -> dict[str, Any]:
        from ldm.evaluation.metrics import aggregate_metrics

        return aggregate_metrics([e.__dict__ for e in self.scenarios])


class EvaluationAgent:
    """评估器:跑考试 → 判分 → 诊断错误 → 提取错题。"""

    def __init__(
        self,
        runner: ScenarioRunner | None = None,
        hard_example_store: HardExampleStore | None = None,
    ):
        self.runner = runner or ScenarioRunner()
        # 注意不能用 `or`:空错题集 __len__==0 会被误判为缺省
        self.hard_examples = hard_example_store if hard_example_store is not None else HardExampleStore()

    def evaluate(
        self,
        model: DecisionModel,
        scenarios: list[Any],  # list[ScenarioSpec]
        teacher_runs: dict[str, ScenarioRunResult] | None = None,
    ) -> EvaluationReport:
        """teacher_runs:scenario_id → 教师在同一场景的运行结果(过程对齐评分用)。"""
        report = EvaluationReport()
        teacher_runs = teacher_runs or {}
        for spec in scenarios:
            student_run = self.runner.run(model, spec)
            teacher_run = teacher_runs.get(spec.scenario_id)
            report.scenarios.append(self._score(spec, student_run, teacher_run))
        return report

    # -- 单场景评分 ---------------------------------------------------------------

    def _score(self, spec, student_run: ScenarioRunResult, teacher_run: ScenarioRunResult | None) -> ScenarioEvaluation:
        records = student_run.records
        evaluation = ScenarioEvaluation(
            scenario_id=spec.scenario_id,
            level=spec.level,
            task_success=False,
            stop_reason=student_run.episode.stop_reason,
            final_reason=student_run.episode.final_reason,
        )

        task_success, _reason = check_expected(
            spec.expected,
            student_run.episode.stop_reason,
            student_run.episode.final_reason,
            records,
        )
        evaluation.task_success = task_success

        teacher_by_step = {}
        if teacher_run is not None:
            teacher_by_step = {r.step: r for r in teacher_run.records}

        for record in records:
            decision = record.decision
            observation = record.observation
            evaluation.total_decisions += 1
            error = str(observation.get("error") or "")
            if error and any(
                error.startswith(code) for code in ("PERMISSION_DENIED", "INVALID_", "TOOL_NOT_FOUND", "PATH_FORBIDDEN")
            ):
                evaluation.error_types.append(ERROR_INVALID_ACTION)
                self._maybe_add_hard_example(spec, record, teacher_by_step.get(record.step), ERROR_INVALID_ACTION, evaluation)
                continue
            evaluation.valid_decisions += 1
            if observation.get("success") is False:
                evaluation.had_tool_failure = True
                evaluation.error_types.append(ERROR_TOOL_FAILURE)

            teacher_record = teacher_by_step.get(record.step)
            if teacher_record is None:
                continue
            t_dec = teacher_record.decision
            if decision.get("action_type") == "finish" or t_dec.get("action_type") == "finish":
                continue
            evaluation.steps_compared += 1
            tool_ok = decision.get("tool_id") == t_dec.get("tool_id")
            target_ok = decision.get("target_id") == t_dec.get("target_id")
            args_ok = (decision.get("arguments") or {}) == (t_dec.get("arguments") or {})
            evaluation.steps_tool_correct += int(tool_ok)
            evaluation.steps_target_correct += int(target_ok)
            evaluation.steps_args_correct += int(args_ok)
            if not task_success:
                if not tool_ok:
                    self._maybe_add_hard_example(spec, record, teacher_record, ERROR_WRONG_TOOL, evaluation)
                elif not target_ok:
                    self._maybe_add_hard_example(spec, record, teacher_record, ERROR_WRONG_TARGET, evaluation)
                elif not args_ok:
                    self._maybe_add_hard_example(spec, record, teacher_record, ERROR_WRONG_ARGS, evaluation)

        if not task_success and evaluation.steps_compared == 0 and not evaluation.hard_examples:
            # 无可对齐步骤(学生提前 finish 或全程无效):把教师示范的
            # 工具调用步整体作为错题,保证失败场景一定产生回灌信号
            error_type = ERROR_NOT_FINISHED if evaluation.stop_reason != "finished" else ERROR_TASK_FAILED
            evaluation.error_types.append(error_type)
            if teacher_run is not None:
                for t_record in teacher_run.records:
                    if t_record.decision.get("action_type") == "tool_call":
                        self.hard_examples.add(
                            context=t_record.context,
                            teacher_decision=t_record.decision,
                            student_decision=None,
                            error_type=error_type,
                            scenario_id=spec.scenario_id,
                            level=spec.level,
                        )
                        evaluation.hard_examples += 1
        return evaluation

    def _maybe_add_hard_example(self, spec, student_record, teacher_record, error_type: str, evaluation: ScenarioEvaluation) -> None:
        """错题回灌:学生在该步的 context + 教师同步的正确动作。"""
        if teacher_record is None:
            return
        self.hard_examples.add(
            context=student_record.context,
            teacher_decision=teacher_record.decision,
            student_decision=student_record.decision,
            error_type=error_type,
            scenario_id=spec.scenario_id,
            level=spec.level,
        )
        evaluation.hard_examples += 1
