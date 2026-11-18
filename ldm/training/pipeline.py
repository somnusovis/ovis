"""Self-Improvement Pipeline:生成→教学→BC训练→考试→错题回灌 的自改进闭环。

依赖方向(设计约束):Pipeline 只依赖
    Teacher 协议 / Trajectory 协议 / DatasetExample / TorchDecisionModel,
不依赖任何具体 Agent 实现。换教师(LLM/集成)、换训练算法(BC→RL)、
换模型结构,都不需要改动 Agent 主架构。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ldm.core.logging_utils import get_json_logger, log_json
from ldm.evaluation.evaluator import EvaluationAgent, EvaluationReport
from ldm.model.decision_model import ModelConfig, TorchDecisionModel
from ldm.training.dataset.dataset import DatasetBuilder, DatasetExample
from ldm.training.generator.generator import ScenarioGenerator
from ldm.training.generator.runner import ScenarioRunner, ScenarioRunResult
from ldm.training.hard_examples.store import HardExampleStore
from ldm.training.reward.reward import RuleRewardFunction
from ldm.training.teacher.teacher import Teacher
from ldm.training.trainer.bc import BCTrainer, TrainReport

logger = get_json_logger("ldm.training")


@dataclass
class RoundReport:
    """一轮自改进的完整报告。"""

    round_index: int
    train_scenarios: int = 0
    teacher_task_completion: float = 0.0
    dataset_size: int = 0
    hard_examples_before: int = 0
    train: TrainReport | None = None
    evaluation: EvaluationReport | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "round": self.round_index,
            "train_scenarios": self.train_scenarios,
            "teacher_task_completion": self.teacher_task_completion,
            "dataset_size": self.dataset_size,
            "hard_examples_before": self.hard_examples_before,
            "train": self.train.summary() if self.train else None,
            "student_metrics": self.evaluation.metrics() if self.evaluation else None,
        }
        payload.update(self.extra)
        return payload


class SelfImprovementPipeline:
    def __init__(
        self,
        teacher: Teacher,
        model: TorchDecisionModel | None = None,
        model_config: ModelConfig | None = None,
        generator: ScenarioGenerator | None = None,
        runner: ScenarioRunner | None = None,
        hard_examples: HardExampleStore | None = None,
        reward: RuleRewardFunction | None = None,
        out_dir: str | Path | None = None,
        batch_size: int = 16,
        epochs: int = 3,
        hard_ratio: float = 0.3,
        seed: int = 0,
    ):
        self.teacher = teacher
        self.generator = generator or ScenarioGenerator(seed=seed)
        self.runner = runner or ScenarioRunner()
        self.model = model or TorchDecisionModel(model_config)
        # 注意不能用 `or`:空错题集 __len__==0 会被误判为缺省
        self.hard_examples = hard_examples if hard_examples is not None else HardExampleStore()
        self.reward = reward or RuleRewardFunction()
        self.dataset_builder = DatasetBuilder()
        self.trainer = BCTrainer(
            self.model,
            batch_size=batch_size,
            epochs=epochs,
            hard_ratio=hard_ratio,
            seed=seed,
        )
        self.evaluator = EvaluationAgent(runner=self.runner, hard_example_store=self.hard_examples)
        self.out_dir = Path(out_dir) if out_dir else None
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)

    # -- 单轮 ------------------------------------------------------------------
    def run_round(
        self,
        round_index: int = 1,
        n_train_scenarios: int = 20,
        n_eval_scenarios: int = 10,
        levels: list[int] | tuple[int, ...] | None = None,
    ) -> RoundReport:
        report = RoundReport(round_index=round_index, hard_examples_before=len(self.hard_examples))
        levels = list(levels) if levels else None

        # 第一/二阶段:合成环境 + 教师生成示范轨迹(并按奖励过滤失败轨迹)
        scenarios = self.generator.generate(n_train_scenarios, levels=levels)
        teacher_runs: dict[str, ScenarioRunResult] = {}
        kept: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
        for spec in scenarios:
            run = self.runner.run(self.teacher, spec)
            records = [r.to_json() for r in run.records]
            score = self.reward.score_episode(records, spec.model_dump(mode="json"))
            log_json(
                logger,
                {
                    "event": "teacher_episode",
                    "scenario_id": spec.scenario_id,
                    "level": spec.level,
                    "reward": score.total,
                    "task_done": score.flags.get("task_done"),
                },
            )
            if not score.flags.get("task_done"):
                continue  # 过滤失败示范,防止 BC 学到坏行为
            teacher_runs[spec.scenario_id] = run
            kept.append((spec.model_dump(mode="json"), records))

        report.train_scenarios = len(kept)
        if scenarios:
            done = len(kept)
            report.teacher_task_completion = round(done / len(scenarios), 4)

        # 轨迹 → 数据集(按场景元数据带 level)
        dataset = self.dataset_builder.from_trajectories(kept)
        report.dataset_size = len(dataset)

        # 行为克隆(混入历史错题)
        train_report = self.trainer.train(dataset, hard_examples=self.hard_examples.all())
        report.train = train_report
        if self.out_dir:
            DatasetBuilder.save_jsonl(dataset, self.out_dir / f"dataset_round{round_index}.jsonl")
            self.trainer.save(self.out_dir / f"ckpt_round{round_index}.pt")

        # 第三阶段:考试(新鲜场景,避免用训练场景自欺)+ 错题提取
        eval_scenarios = self.generator.generate(n_eval_scenarios, levels=levels)
        eval_teacher_runs: dict[str, ScenarioRunResult] = {}
        for spec in eval_scenarios:
            eval_teacher_runs[spec.scenario_id] = self.runner.run(self.teacher, spec)
        evaluation = self.evaluator.evaluate(self.model, eval_scenarios, teacher_runs=eval_teacher_runs)
        report.evaluation = evaluation
        log_json(logger, {"event": "round_done", "round": round_index, **evaluation.metrics()})
        return report

    # -- 多轮自改进 --------------------------------------------------------------
    def run(
        self,
        rounds: int = 2,
        n_train_scenarios: int = 20,
        n_eval_scenarios: int = 10,
        levels: list[int] | tuple[int, ...] | None = None,
    ) -> list[RoundReport]:
        reports = []
        for round_index in range(1, rounds + 1):
            reports.append(
                self.run_round(round_index, n_train_scenarios, n_eval_scenarios, levels=levels)
            )
        return reports
