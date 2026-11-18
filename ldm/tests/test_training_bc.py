"""BC 训练器测试(需要 torch)。"""

import pytest

torch = pytest.importorskip("torch")

from ldm.model.decision_model import ModelConfig, TorchDecisionModel  # noqa: E402
from ldm.training.dataset.dataset import DatasetBuilder  # noqa: E402
from ldm.training.generator.generator import ScenarioGenerator  # noqa: E402
from ldm.training.generator.runner import ScenarioRunner  # noqa: E402
from ldm.training.hard_examples.store import HardExampleStore  # noqa: E402
from ldm.training.teacher.teacher import RuleTeacher  # noqa: E402
from ldm.training.trainer.bc import BCTrainer, build_model  # noqa: E402

TINY = ModelConfig(
    layers=1, hidden_size=32, num_heads=2, hash_buckets=512,
    max_entities=16, dropout=0.0, learning_rate=5e-3,
)


def collect_dataset(n_scenarios: int = 8, levels=(1, 2, 3, 4)):
    generator = ScenarioGenerator(seed=11)
    specs = generator.generate(n_scenarios, levels=list(levels))
    runner = ScenarioRunner(max_steps=10)
    teacher = RuleTeacher()
    kept = []
    for spec in specs:
        run = runner.run(teacher, spec)
        kept.append((spec.model_dump(mode="json"), [r.to_json() for r in run.records]))
    return DatasetBuilder().from_trajectories(kept)


def test_bc_training_produces_report_and_learns():
    examples = collect_dataset()
    assert examples, "教师轨迹应能产生训练样本"
    trainer = BCTrainer(build_model(TINY), batch_size=8, epochs=2, val_ratio=0.25, seed=0)
    report = trainer.train(examples)
    assert report.steps > 0
    assert report.loss_curve
    assert 0.0 <= (report.val_action_accuracy[-1] or 0.0) <= 1.0
    # 损失应下降(规则数据高度一致,tiny 模型也能拟合)
    first, last = report.loss_curve[0], report.loss_curve[-1]
    assert last < first, f"BC 损失应下降: {first} -> {last}"


def test_checkpoint_roundtrip(tmp_path):
    examples = collect_dataset(n_scenarios=4)
    trainer = BCTrainer(build_model(TINY), batch_size=8, epochs=1, val_ratio=0.0)
    trainer.train(examples)
    ckpt = tmp_path / "model.pt"
    trainer.save(ckpt)

    other = BCTrainer(build_model(TINY))
    other.load(ckpt)
    context = {
        "task": {"goal": "READ_CONFIG", "parameters": {}, "description": ""},
        "state": {"cwd": "/w", "files": ["app.yaml"]},
        "tools": list(TINY.tool_ids),
        "history": [],
    }
    decision = other.model.decide(context)
    assert decision.action_type in ("tool_call", "finish")
    if decision.action_type == "tool_call":
        assert decision.tool_id in TINY.tool_ids


def test_hard_examples_can_be_mixed_into_training():
    examples = collect_dataset(n_scenarios=4)
    store = HardExampleStore()
    store.add(
        context=examples[0].context,
        teacher_decision=examples[0].label,
        error_type="wrong_tool",
        scenario_id="H1",
        level=1,
    )
    trainer = BCTrainer(build_model(TINY), batch_size=4, epochs=1, hard_ratio=0.5, val_ratio=0.0)
    report = trainer.train(examples, hard_examples=store.all())
    assert report.hard_examples_used == 1
    assert report.steps > 0


def test_build_model_requires_torch():
    assert isinstance(build_model(TINY), TorchDecisionModel)
