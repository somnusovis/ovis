"""Dataset Builder / Sampler 测试。"""

from ldm.training.dataset.dataset import DatasetBuilder, DatasetExample
from ldm.training.sampler.sampler import CurriculumSampler


def make_record(step, tool_id, args=None, success=True, error=None, action_type="tool_call", episode="S1"):
    return {
        "step": step,
        "episode_id": episode,
        "context": {"task": {"goal": "READ_CONFIG", "parameters": {}}, "state": {"files": ["config.yaml"]}, "tools": ["filesystem.read"], "history": []},
        "decision": {"action_type": action_type, "tool_id": tool_id, "arguments": args or {}},
        "observation": {"success": success, "error": error},
    }


def test_builder_extracts_labels():
    records = [
        make_record(1, "filesystem.read", {"path": "config.yaml"}),
        make_record(2, None, action_type="finish"),
    ]
    examples = DatasetBuilder().build(records, scenario_index={"S1": {"level": 3, "scenario_id": "S1"}})
    assert len(examples) == 2
    assert examples[0].label["tool_id"] == "filesystem.read"
    assert examples[0].label["arguments"] == {"path": "config.yaml"}
    assert examples[0].level == 3
    assert examples[1].label["action_type"] == "finish"


def test_builder_filters_validator_rejections():
    """Validator 拒绝的动作(权限/参数)不是示范,不入集。"""
    records = [
        make_record(1, "system.command", success=False, error="PERMISSION_DENIED: missing ['execute']"),
        make_record(2, "filesystem.read", {"path": "config.yaml"}),
    ]
    examples = DatasetBuilder().build(records)
    assert len(examples) == 1
    assert examples[0].label["tool_id"] == "filesystem.read"


def test_builder_keeps_tool_failures_by_default():
    """工具执行失败保留(错误恢复要学),可选关闭。"""
    records = [make_record(1, "filesystem.read", success=False, error="ToolError: file not found")]
    builder = DatasetBuilder()
    assert len(builder.build(records)) == 1
    assert len(builder.build(records, drop_failed_steps=True)) == 0


def test_sampler_curriculum_orders_by_level():
    examples = [
        DatasetExample(context={}, label={}, level=lv, scenario_id=f"S{lv}", source="teacher")
        for lv in (3, 1, 2, 1, 2, 3)
    ]
    sampler = CurriculumSampler(batch_size=2, hard_ratio=0.0, seed=0)
    batches = list(sampler.curriculum_batches(examples, epochs=1))
    levels = [b[0].level for b in batches]
    assert levels == sorted(levels)  # 1 → 2 → 3


def test_sampler_mixes_hard_examples():
    normal = [DatasetExample(context={}, label={}, level=1, scenario_id=f"S{i}", source="teacher") for i in range(10)]
    hard = [DatasetExample(context={}, label={}, level=1, scenario_id=f"H{i}", source="hard_example") for i in range(5)]
    sampler = CurriculumSampler(batch_size=4, hard_ratio=0.5, seed=0)
    batch = next(sampler.curriculum_batches(normal, hard_examples=hard, epochs=1))
    hard_in_batch = sum(1 for e in batch if e.source == "hard_example")
    assert hard_in_batch >= 1  # 错题被混入训练


def test_sampler_split_no_scenario_leakage():
    examples = [
        DatasetExample(context={}, label={}, level=1, scenario_id=sid, source="teacher")
        for sid in ("A", "A", "B", "B", "C", "C", "D", "D")
    ]
    train, val = CurriculumSampler(seed=0).split(examples, val_ratio=0.5)
    train_ids = {e.scenario_id for e in train}
    val_ids = {e.scenario_id for e in val}
    assert train_ids and val_ids and not (train_ids & val_ids)  # 同场景不跨集
