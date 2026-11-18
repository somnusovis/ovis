"""Self-Improvement Pipeline 端到端测试(需要 torch):一轮闭环跑通。"""

import pytest

torch = pytest.importorskip("torch")

from ldm.model.decision_model import ModelConfig  # noqa: E402
from ldm.training.hard_examples.store import HardExampleStore  # noqa: E402
from ldm.training.pipeline import SelfImprovementPipeline  # noqa: E402
from ldm.training.teacher.teacher import RuleTeacher  # noqa: E402

TINY = ModelConfig(
    layers=1, hidden_size=32, num_heads=2, hash_buckets=512,
    max_entities=16, dropout=0.0, learning_rate=5e-3,
)


def test_one_round_end_to_end(tmp_path):
    pipeline = SelfImprovementPipeline(
        teacher=RuleTeacher(),
        model_config=TINY,
        hard_examples=HardExampleStore(tmp_path / "hard.jsonl"),
        out_dir=tmp_path,
        batch_size=8,
        epochs=2,
        seed=13,
    )
    report = pipeline.run_round(1, n_train_scenarios=6, n_eval_scenarios=4, levels=[1, 2, 3])
    summary = report.summary()

    # 第二阶段:教师完成全部示范并被采纳
    assert summary["train_scenarios"] == 6
    assert summary["teacher_task_completion"] == 1.0
    assert summary["dataset_size"] > 0
    # BC 训练实际发生
    assert report.train and report.train.steps > 0
    assert report.train.loss_curve
    # 第三阶段:学生在新鲜场景上考试,产出五项指标
    metrics = summary["student_metrics"]
    assert metrics["episodes"] == 4
    assert "task_completion_rate" in metrics and "tool_selection_accuracy" in metrics
    assert "valid_action_rate" in metrics and "recovery_rate" in metrics
    # 产物落盘
    assert (tmp_path / "dataset_round1.jsonl").exists()
    assert (tmp_path / "ckpt_round1.pt").exists()


def test_second_round_reuses_hard_examples(tmp_path):
    """错题回灌:第二轮训练能读到第一轮的错题集。"""
    pipeline = SelfImprovementPipeline(
        teacher=RuleTeacher(),
        model_config=TINY,
        hard_examples=HardExampleStore(tmp_path / "hard.jsonl"),
        out_dir=tmp_path,
        batch_size=8,
        epochs=1,
        seed=21,
    )
    pipeline.run_round(1, n_train_scenarios=4, n_eval_scenarios=3, levels=[1, 2])
    # 注入一条错题,模拟评估发现的失败样本
    pipeline.hard_examples.add(
        context={"task": {"goal": "READ_CONFIG", "parameters": {}, "description": ""},
                 "state": {"cwd": "/w", "files": ["a.yaml"]}, "tools": ["filesystem.read"], "history": []},
        teacher_decision={"action_type": "tool_call", "tool_id": "filesystem.read",
                          "target_id": None, "arguments": {"path": "a.yaml"}},
        error_type="wrong_tool",
        scenario_id="H1",
        level=1,
    )
    report2 = pipeline.run_round(2, n_train_scenarios=4, n_eval_scenarios=3, levels=[1, 2])
    assert report2.hard_examples_before >= 1
    assert report2.train.hard_examples_used >= 1  # 错题混入了训练
