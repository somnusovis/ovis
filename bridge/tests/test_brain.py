"""`bridge/brain.py` 测试：`DecisionModel` → `Policy` 的薄适配。

这一层是 Phase 4 的**接入面**，而它的失败模式全是**静默的**：

- 模型输出非 organism 工具 → `ToolError` → 回退 `idle` → 饿死；
- 模型输出 `finish` → 回退 `idle` → 饿死（旧 ckpt 实测 59/60 输出 finish）；
- ckpt 的 `config` 与构造时的 `ModelConfig()` 不一致 → 形状不匹配
  （要么抛错，要么更糟：静默用错的动作表）。

所以这里逐个把"响亮失败"钉住，并锁住 `load_brain_policy` 的加载顺序与构造口径。
"""

from __future__ import annotations

import pytest

from bridge import actions as act
from bridge.brain import BrainPolicy, decision_model_policy, load_brain_policy

ORGANISM_TOOLS = tuple(act.ORGANISM_TOOLS)


# --------------------------------------------------------------------------
# 桩：不依赖 pydantic 的 `Decision`，只复现适配器真正读的属性
# --------------------------------------------------------------------------
class _StubDecision:
    def __init__(self, **kwargs):
        self.action_type = kwargs.get("action_type", "tool_call")
        self.tool_id = kwargs.get("tool_id")
        self.target_id = kwargs.get("target_id")
        self.posture = kwargs.get("posture")
        self.reason = kwargs.get("reason")


class _StubModel:
    def __init__(self, decision):
        self.decision = decision
        self.seen: list[dict] = []

    def decide(self, context):
        self.seen.append(context)
        return self.decision


def _policy(**decision_kwargs):
    model = _StubModel(_StubDecision(**decision_kwargs))
    return BrainPolicy(model=model), model


# --------------------------------------------------------------------------
# 1. 返回值契约
# --------------------------------------------------------------------------
def test_returns_exactly_the_keys_the_loop_reads():
    policy, _ = _policy(tool_id="organism.search")
    raw = policy({"state": {}})
    assert set(raw) == {"action_type", "tool_id", "target_id",
                        "posture", "brain_cost", "reason"}


def test_never_produces_arguments():
    """`_step_organism` 会丢弃 policy 的 `arguments` 并用 `instantiate_arguments` 重建。

    产出它只会制造第二个真相源 —— 两条独立实现迟早漂。
    """
    policy, _ = _policy(tool_id="organism.eat", target_id="food:000001")
    assert "arguments" not in policy({"state": {}})


def test_context_is_passed_through_untouched():
    policy, model = _policy(tool_id="organism.rest")
    context = {"state": {"entities": []}, "history": []}
    policy(context)
    assert model.seen == [context]


def test_brain_cost_defaults_to_zero():
    """规则策略也报 0.0；项目里没有 LDM 推理成本的实测标定 → 不编数字。"""
    policy, _ = _policy(tool_id="organism.search")
    assert policy({"state": {}})["brain_cost"] == 0.0
    pinned, _ = _policy(tool_id="organism.search")
    pinned.brain_cost = 0.25
    assert pinned({"state": {}})["brain_cost"] == 0.25


# --------------------------------------------------------------------------
# 2. posture（裁定 1：不训练，但仍允许 Decision 携带）
# --------------------------------------------------------------------------
def test_posture_from_the_decision_passes_through():
    policy, _ = _policy(tool_id="organism.rest", posture="balanced")
    assert policy({"state": {}})["posture"] == "balanced"


def test_pinned_posture_overrides_the_decision():
    policy, _ = _policy(tool_id="organism.rest", posture="hidden")
    policy.posture = "balanced"
    assert policy({"state": {}})["posture"] == "balanced"


# --------------------------------------------------------------------------
# 3. 响亮失败：三条静默饿死路径
# --------------------------------------------------------------------------
def test_non_organism_tool_fails_loudly():
    policy, _ = _policy(tool_id="filesystem.list")
    with pytest.raises(ValueError, match="非 organism 工具"):
        policy({"state": {}})
    assert policy.invalid_outputs == 1


def test_non_strict_counts_instead_of_raising():
    policy, _ = _policy(tool_id="filesystem.list")
    policy.strict = False
    assert policy({"state": {}})["tool_id"] == "filesystem.list"
    assert policy.invalid_outputs == 1


def test_finish_fails_loudly_by_default():
    """★ 旧 ckpt 在 organism context 上实测 59/60 输出 finish —— 这正是要拦的路径。"""
    policy, _ = _policy(action_type="finish", tool_id=None)
    with pytest.raises(ValueError, match="finish"):
        policy({"state": {}})
    assert policy.invalid_outputs == 1


def test_finish_can_be_allowed_explicitly():
    policy, _ = _policy(action_type="finish", tool_id=None)
    policy.allow_finish = True
    raw = policy({"state": {}})
    assert raw["action_type"] == "finish"
    assert policy.invalid_outputs == 0


def test_invalid_action_type_always_raises_even_when_not_strict():
    """`action_type="invalid"` 是模型的硬失败，不是可以放过的退化。"""
    policy, _ = _policy(action_type="invalid", tool_id=None, reason="unknown_goal")
    policy.strict = False
    with pytest.raises(ValueError, match="invalid"):
        policy({"state": {}})
    assert policy.invalid_outputs == 1


def test_every_organism_tool_is_accepted():
    for tool_id in ORGANISM_TOOLS:
        policy, _ = _policy(tool_id=tool_id)
        assert policy({"state": {}})["tool_id"] == tool_id
        assert policy.invalid_outputs == 0


# --------------------------------------------------------------------------
# 4. 统计
# --------------------------------------------------------------------------
def test_calls_and_histogram_are_counted():
    policy, _ = _policy(tool_id="organism.search")
    for _ in range(3):
        policy({"state": {}})
    assert policy.calls == 3
    assert policy.action_histogram == {"organism.search": 3}
    assert policy.last_decision["tool_id"] == "organism.search"


def test_decision_model_policy_factory_matches_the_dataclass_defaults():
    policy = decision_model_policy(_StubModel(_StubDecision(tool_id="organism.rest")))
    assert policy.posture is None
    assert policy.brain_cost == 0.0
    assert policy.strict is True
    assert policy.allow_finish is False


# --------------------------------------------------------------------------
# 5. load_brain_policy：构造口径 + 加载顺序（两个实测踩过的坑）
# --------------------------------------------------------------------------
def _write_ckpt(path, cfg):
    from ldm.model.decision_model import TorchDecisionModel
    from ldm.training.trainer.bc import BCTrainer

    model = TorchDecisionModel(cfg)
    BCTrainer(model).save(path)
    return model


def _small_cfg(tool_ids):
    from ldm.model.decision_model import ModelConfig

    return ModelConfig(tool_ids=tool_ids, layers=1, hidden_size=32, num_heads=2,
                       hash_buckets=64, max_entities=8)


def test_load_brain_policy_builds_the_model_from_the_ckpt_config(tmp_path):
    """★ 回归锁：必须用 ckpt 自带的 config 构造。

    实测踩过：用 `ModelConfig()` 默认值（hidden 256 / buckets 4096）去装
    小模型 ckpt（32 / 64）→ `RuntimeError: size mismatch for emb_type.weight`。
    """
    ckpt = tmp_path / "best.pt"
    _write_ckpt(ckpt, _small_cfg(ORGANISM_TOOLS))

    policy = load_brain_policy(str(ckpt))
    assert policy.model.cfg.hidden_size == 32, "用了默认 256 → 会形状不匹配"
    assert policy.model.cfg.hash_buckets == 64, "用了默认 4096 → 会形状不匹配"
    assert policy.model.cfg.layers == 1


def test_load_brain_policy_restores_the_organism_action_table(tmp_path):
    """ckpt 若带的是数据集动作表，加载后必须被校正成 organism 动作表。

    不校正的症状不是报错，而是"生物静默饿死"。
    """
    from ldm.model.decision_model import DATASET_TOOL_IDS

    ckpt = tmp_path / "dataset.pt"
    _write_ckpt(ckpt, _small_cfg(DATASET_TOOL_IDS))

    policy = load_brain_policy(str(ckpt))
    assert tuple(policy.model.cfg.tool_ids) == ORGANISM_TOOLS
    assert policy.model._context_tools({"state": {}}) == list(ORGANISM_TOOLS)


def test_loaded_policy_only_ever_emits_organism_tools(tmp_path):
    """端到端：随机初始化的 Brain 也只能在 organism 动作表里选。"""
    ckpt = tmp_path / "best.pt"
    _write_ckpt(ckpt, _small_cfg(ORGANISM_TOOLS))
    policy = load_brain_policy(str(ckpt), strict=False)

    context = {
        "task": {"goal": "SURVIVE", "parameters": {}},
        "state": {
            "entities": [{"id": "food:000001", "type": "food", "attributes": {"energy": 8.0}}],
            "relations": [],
            "observation": {"self": {"energy": 60.0, "health": 90.0, "hunger": 0.3,
                                     "stress": 0.1, "age": 10, "location": "zone_01"}},
        },
        "tools": list(ORGANISM_TOOLS),
        "history": [],
    }
    raw = policy(context)
    assert raw["tool_id"] is None or raw["tool_id"] in ORGANISM_TOOLS
    # An untrained action-type head may emit finish. The adapter deliberately
    # counts this as invalid for an organism even in non-strict diagnostic mode.
    # Tool vocabulary correctness does not imply a trained action-type head.
    assert policy.invalid_outputs == int(raw["action_type"] == "finish")


def test_loaded_model_survives_a_second_load_with_the_same_file(tmp_path):
    """加载不能有副作用 —— 同一个 ckpt 连装两次必须等价。"""
    ckpt = tmp_path / "best.pt"
    _write_ckpt(ckpt, _small_cfg(ORGANISM_TOOLS))

    first = load_brain_policy(str(ckpt))
    second = load_brain_policy(str(ckpt))
    assert first.model.cfg == second.model.cfg
