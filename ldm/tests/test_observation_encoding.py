"""观测编码回归测试：`state.observation.self` 必须进入模型输入。

背景（实测，不是推断）：
规则教师 `bridge/loop.py::survive_policy` 的决策树**只依赖自身状态**
（`hunger` / `health` / `stress` / `location` + 视野实体）。而
`build_sample_features` 原先只编码 `task` / `history` / `state.entities`，
`state.observation` 整个被丢弃 —— 于是教师的行为在模型输入里**不可见**，
BC 在数学上不可能学会它：动作准确率全程钉在多数类基线 0.622，
`organism.eat` 召回 0.000。

本文件锁两件事：
1. 自身状态**必须**改变 token 序列（防回归：这是那个缺陷的直接绊线）；
2. `self` 位置是**上下文位置**，永远不能被 TargetHead 当作目标
   （否则 `organism.eat` 可能去"吃自己"）。
3. 旧数据集（`state` 无 `observation`）**布局**不变（`[task] + [entity...]`，不插 `self`）；
4. **Phase 4-④ 编码锚点**：实体数值通道真的被填、实体属性走离散化 ——
   这是模型**内部表示**的升级，**不是**世界规则的改变（见 §6 锚点纪律）。
"""

from __future__ import annotations

import copy
import hashlib
import json

import pytest

from ldm.model.embeddings import (
    DEFAULT_MAX_NUMERIC,
    EntityEncoder,
    attribute_tokens,
    discretize_value,
    numeric_features,
)
from ldm.model.encoding import build_sample_features

ORGANISM_TOOLS = ("organism.search", "organism.move", "organism.eat", "organism.rest")

SELF_FIELDS = ("hunger", "health", "energy", "stress", "age", "location")


# --------------------------------------------------------------------------
# 构造器
# --------------------------------------------------------------------------
def _observation(**self_overrides):
    self_view = {"energy": 61.5, "health": 88.0, "hunger": 0.68,
                 "stress": 0.12, "age": 137, "location": "zone_01"}
    self_view.update(self_overrides)
    return {
        "self": self_view,
        "environment": {"cpu_pressure": 0.2, "memory_pressure": 0.3,
                        "resource_pressure": 0.25, "level": "OK",
                        "food_count": 16, "process_count": 8, "tick": 137},
        "nearby": {"food_count": 3, "process_count": 2, "location_count": 3,
                   "food_energy": 24.0},
    }


def _organism_context(*, observation=_observation(), history=None):
    """与 `bridge/sensor.py::to_decision_context` 同形的运行时 context。"""
    state = {
        "entities": [
            {"id": "food:0001", "type": "food", "attributes": {"energy": 8.0}},
            {"id": "food:0002", "type": "food", "attributes": {"energy": 12.0}},
            {"id": "location:zone_02", "type": "location", "attributes": {"zone": "zone_02"}},
        ],
        "relations": [],
    }
    if observation is not None:
        state["observation"] = observation
    return {
        "task": {"goal": "SURVIVE", "parameters": {}},
        "state": state,
        "tools": list(ORGANISM_TOOLS),
        "history": list(history or []),
    }


def _legacy_context():
    """旧数据集形状：`state` 只有 `{entities, relations}`（实测 `data_v2` 就是这样）。"""
    return _organism_context(observation=None)


def _tokens(context) -> list[tuple[str, tuple[str, ...]]]:
    feats = build_sample_features(context)
    return [(p["kind"], tuple(p["type"] + p["id"] + p["attr"])) for p in feats["positions"]]


def _self_position(context):
    for position in build_sample_features(context)["positions"]:
        if position["kind"] == "self":
            return position
    return None


# --------------------------------------------------------------------------
# 1. 绊线：自身状态必须可见
# --------------------------------------------------------------------------
@pytest.mark.parametrize("field,new_value", [
    ("hunger", 0.95),
    ("health", 40.0),
    ("energy", 5.0),
    ("stress", 0.90),
    ("age", 999),
    ("location", "zone_03"),
])
def test_each_self_field_changes_the_token_sequence(field, new_value):
    """★ 核心绊线：改任一自身状态字段，模型输入必须随之变化。

    这就是缺陷的判据 —— 修复前六个字段全部"序列不变"。
    """
    base = _tokens(_organism_context())
    mutated = _tokens(_organism_context(observation=_observation(**{field: new_value})))
    assert base != mutated, f"自身状态 {field} 没有进入模型输入"


def test_self_position_exists_and_carries_the_teacher_relevant_fields():
    """教师读 hunger / health / stress / location，它们必须都在 self 位置上。"""
    position = _self_position(_organism_context())
    assert position is not None
    blob = " ".join(position["id"] + position["attr"])
    for field in ("hunger", "health", "stress"):
        assert f"{field}=" in blob, f"self 位置缺少教师依赖的字段 {field}"
    assert "zone_01" in blob


def test_history_cannot_substitute_for_self_state():
    """有 history 也不能替代自身状态（history 只记动作与成败，不记自身量）。"""
    history = [{"step": 0, "action": {"action_type": "tool_call",
                                     "tool_id": "organism.search", "target_id": None},
                "observation": {"tool_id": "organism.search", "success": True,
                                "error": None, "error_type": None}}]
    base = _tokens(_organism_context(history=history))
    mutated = _tokens(_organism_context(observation=_observation(hunger=0.99), history=history))
    assert base != mutated


# --------------------------------------------------------------------------
# 2. self 位置是上下文位置，不能成为目标
# --------------------------------------------------------------------------
def test_the_self_position_is_not_a_target_candidate():
    feats = build_sample_features(_organism_context())
    self_index = [i for i, p in enumerate(feats["positions"]) if p["kind"] == "self"]
    assert len(self_index) == 1
    assert self_index[0] == 1, "self 位置应紧跟 task 位置"
    assert self_index[0] not in feats["entity_positions"], \
        "self 位置进了 entity_positions → TargetHead 会把它当目标"


def test_entity_positions_stay_aligned_after_inserting_self():
    feats = build_sample_features(_organism_context())
    assert feats["entity_positions"] == [2, 3, 4]
    for position_index, entity_id in zip(feats["entity_positions"], feats["entity_ids"]):
        blob = " ".join(feats["positions"][position_index]["id"])
        assert entity_id in blob


def test_the_self_position_is_scored_as_a_context_position_by_the_model():
    """`_forward_features` 用 `n_th = len(positions) - len(entity_positions)` 划上下文段；
    self 位置必须落在上下文段里，不能落进 entity_mask。"""
    pytest.importorskip("torch")
    from ldm.model.decision_model import ModelConfig, TorchDecisionModel

    model = TorchDecisionModel(ModelConfig(
        layers=1, hidden_size=32, num_heads=2, hash_buckets=64, max_entities=8,
        tool_ids=ORGANISM_TOOLS))
    context = _organism_context()
    feats = model._features(context)
    n_th = len(feats["positions"]) - len(feats["entity_positions"])
    assert n_th == 2, "task + self 都该算上下文位置"
    (_pooled, _action, _target, _key, _pad, entity_mask) = model._forward_features([feats])
    assert not bool(entity_mask[0, 1]), "self 位置被 TargetHead 打分了"
    assert bool(entity_mask[0, n_th]), "entity 段没被标记"


def test_decoded_target_is_never_the_self_position():
    """端到端：解码出的 target 只能是真实实体 id 或 None。"""
    pytest.importorskip("torch")
    from ldm.model.decision_model import ModelConfig, TorchDecisionModel

    model = TorchDecisionModel(ModelConfig(
        layers=1, hidden_size=32, num_heads=2, hash_buckets=64, max_entities=8,
        tool_ids=ORGANISM_TOOLS))
    context = _organism_context()
    entity_ids = {e["id"] for e in context["state"]["entities"]}
    decision = model.decide(context)
    assert decision.target_id is None or decision.target_id in entity_ids


# --------------------------------------------------------------------------
# 3. 旧数据集零影响
# --------------------------------------------------------------------------
def test_legacy_context_gains_no_self_position():
    feats = build_sample_features(_legacy_context())
    assert all(p["kind"] != "self" for p in feats["positions"])
    assert feats["entity_positions"] == [1, 2, 3], "旧布局 [task] + [entity...] 必须原样保留"


def test_legacy_context_keeps_the_pre_self_fix_layout():
    """★ 旧名字里的 "byte identical" 已删除 —— 它是**假承诺**。

    Phase 4-④ 有意升级了**实体编码**（数值通道 + 离散化），所以"逐字节不变"
    不再成立，也**不该**成立（见 §6 锚点纪律）。这里锁的是**布局**：
    旧数据集 = [task] + [hist × k] + [entity × n]，**不插 `self`**。
    """
    feats = build_sample_features(_legacy_context())
    kinds = [p["kind"] for p in feats["positions"]]
    assert kinds == ["task", "entity", "entity", "entity"]


def test_empty_or_malformed_observation_does_not_add_a_position():
    for observation in ({}, {"self": {}}, {"self": None}, {"environment": {}}, None):
        context = _organism_context(observation=observation)
        feats = build_sample_features(context)
        assert all(p["kind"] != "self" for p in feats["positions"]), observation
        assert feats["entity_positions"] == [1, 2, 3], observation


# --------------------------------------------------------------------------
# 4. 粗网格量化（float → 可泛化的 token）
# --------------------------------------------------------------------------
def test_discretize_shares_buckets_for_nearby_values():
    """相近取值必须共享 token —— 否则每个取值一个桶，桶嵌入学不到东西。"""
    assert discretize_value(0.68) == discretize_value(0.72)
    assert discretize_value(86.62) == discretize_value(84.1)
    assert discretize_value(0.12) == discretize_value(0.14)


def test_discretize_still_separates_distant_values():
    assert discretize_value(0.10) != discretize_value(0.90)
    assert discretize_value(40.0) != discretize_value(90.0)


def test_discretize_never_emits_float_repr_noise():
    """`round(6.8) * 0.1` 会得到 0.7000000000000001 —— 不能变成第二个 token。"""
    for value in (0.7, 0.68, 0.72, 86.62, 100.0, 281.0, 1234.5):
        token = discretize_value(value)
        assert "00000" not in token, token
        assert len(token) <= 6, token


def test_discretize_is_deterministic():
    values = [0.0, 0.05, 0.45, 1.0, 9.99, 10.0, 55.0, 99.9, 100.0, 1000.0, 5000.0]
    assert [discretize_value(v) for v in values] == [discretize_value(v) for v in values]


def test_discretize_flag_is_opt_in_and_default_is_unchanged():
    """★ 默认路径必须逐字节不变 —— 否则会静默改写旧数据集的编码。"""
    plain = attribute_tokens({"hunger": 0.68, "pid": 1234})
    assert "hunger=0.68" in plain
    assert "1234" in plain

    coarse = attribute_tokens({"hunger": 0.68, "pid": 1234}, discretize=True)
    assert "hunger=0.7" in coarse
    assert "hunger=0.68" not in coarse


def test_discretize_does_not_touch_strings_or_bools():
    tokens = attribute_tokens({"zone": "zone_01", "alive": True}, discretize=True)
    assert "zone=zone_01" in tokens
    assert "alive=true" in tokens


# --------------------------------------------------------------------------
# 5. 与真实 bridge context 形状对齐
# --------------------------------------------------------------------------
def test_real_bridge_context_shape_is_supported():
    """`to_decision_context` 的真实形状：state.observation = {self, environment, nearby}。"""
    pytest.importorskip("torch")
    context = _organism_context()
    assert set(context["state"]["observation"]) == {"self", "environment", "nearby"}
    # 只编码 self：environment / nearby 的 token 不该出现（教师不读它们）
    blob = " ".join(_self_position(context)["attr"])
    assert "cpu_pressure" not in blob
    assert "food_count" not in blob


def test_mutating_the_observation_does_not_mutate_the_input_context():
    """编码器必须只读 —— 它会被同一个 context 反复调用。"""
    context = _organism_context()
    snapshot = copy.deepcopy(context)
    build_sample_features(context)
    assert context == snapshot


# --------------------------------------------------------------------------
# 6. Phase 4-④：实体数值通道 + 离散化（编码新锚点）
# --------------------------------------------------------------------------
# ★ 锚点纪律（用户 2026-09-22 裁定）—— 两件事必须**分开**：
#
#   `WorldState` 逐字节不变  → 原锚点**继续锁死**（`population=0` 指纹
#                              `1e235c28a81a9bcc132a7780a44f6429`，在 simulation 侧）。
#   `Entity encoder` 表示     → 模型**内部表示**，允许在 Phase 4 明确升级 →
#                              本文件建立**新 canonical 锚点**，旧值仅留档。
#
# **不加兼容开关**：`old encoding + new encoding` 会产生两套 canonical
# representation，比"打破一次旧锁"坏得多。
#
# 沿革（Phase 4-④ 之前 → 之后，细节见 MEMORY-APPENDIX.md）：
#   organism 形 context: 517601f0a925af33… → 26566e4ee1a92731…
#   legacy   形 context: 30aa02f8b6e36e9c… → 6959beeb2f0bd298…
PHASE4D_ORGANISM_ENCODED_FEATURE_SHA256 = (
    "26566e4ee1a927318375c6c64729e38a674f3823272cb10f51581f32a5bed8a1"
)
PHASE4D_LEGACY_ENCODED_FEATURE_SHA256 = (
    "6959beeb2f0bd298b1b97907dcac9ea1f22402c8bbba5e33efe3e480afa10b1a"
)


def _encoded_fingerprint(context) -> str:
    feats = build_sample_features(context)
    payload = json.dumps(
        {"positions": feats["positions"],
         "entity_positions": feats["entity_positions"],
         "entity_ids": feats["entity_ids"]},
        sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def test_phase4d_encoded_feature_anchor_is_stable():
    """★ Phase 4-④ 新锚点（organism 形 context，含 `self` 位置）。

    改动**实体编码**必须同时更新这个常量 —— 它是"我知道自己在改模型输入"的
    显式确认，不是"跑不过就改数字"。世界侧锚点不在此文件。
    """
    assert _encoded_fingerprint(_organism_context()) == PHASE4D_ORGANISM_ENCODED_FEATURE_SHA256


def test_phase4d_legacy_encoded_feature_anchor_is_stable():
    """旧数据集形状（`state` 无 `observation`）的新锚点。"""
    assert _encoded_fingerprint(_legacy_context()) == PHASE4D_LEGACY_ENCODED_FEATURE_SHA256


def test_entity_numeric_channel_is_not_constant():
    """★ ④-1 核心绊线：实体数值通道必须随属性变化。

    修复前 `_entity_position` 的 `"num": []` → `encode_batched` 静默补零 →
    `numeric_proj(0) = bias` 是个**常量**（实测 1032 个实体位置 100% 逐位相同、
    逐列 std = 0）。于是"哪块食物能量更高"这个**教师 target 的唯一判据**在输入里
    不存在 → `TargetHead` 只能瞎猜。**这条测试在修复前必红。**
    """
    feats = build_sample_features(_organism_context())
    nums = [tuple(p["num"]) for p in feats["positions"] if p["kind"] == "entity"]
    assert nums, "没有 entity 位置"
    assert len(set(nums)) > 1, f"实体数值通道仍是常量：{nums[0]}"


def test_entity_numeric_channel_uses_the_single_shared_extractor():
    """`num` 必须与模块级 `numeric_features` 同口径（否则两条路径又会漂移）。"""
    context = _organism_context()
    feats = build_sample_features(context)
    entity_positions = [p for p in feats["positions"] if p["kind"] == "entity"]
    assert len(entity_positions) == len(context["state"]["entities"])
    for position, entity in zip(entity_positions, context["state"]["entities"]):
        assert tuple(position["num"]) == tuple(numeric_features(entity["attributes"]))
        assert len(position["num"]) == DEFAULT_MAX_NUMERIC


def test_entity_attr_tokens_are_discretized():
    """★ 离散化：相近能量必须共享同一个 attr token（泛化来源）。

    修复前 `energy=8.0` 与 `energy=8.4` 落在**不同哈希桶** → 每个取值独占一个桶，
    桶嵌入拿不到第二个样本。同时 `num` 通道必须**仍能区分**它们 ——
    粗桶给泛化、连续量给精度，两者是互补的。
    """
    base = _organism_context()
    near = copy.deepcopy(base)
    near["state"]["entities"][0]["attributes"]["energy"] = 8.4  # 原 8.0

    def attr_energy(context):
        return [t for t in build_sample_features(context)["positions"][2]["attr"]
                if t.startswith("energy=")]

    def num_of(context):
        return build_sample_features(context)["positions"][2]["num"]

    assert attr_energy(base) == attr_energy(near), "相近能量没有共享 attr 桶"
    assert num_of(base) != num_of(near), "num 通道丢了连续量精度"


def test_entity_encoder_forward_matches_encode_batched():
    """★ 两条编码路径必须逐位一致。

    历史上 `EntityEncoder.forward` 与 `encode_batched` 有**三处**不一致
    （`attr` 是否离散化 / `num` 是否 log1p / `num` 取值来源），而 `forward`
    在真实流程里**从不被调用**（`decision_model._forward_features` 走
    `encode_batched`）→ 不一致长期隐身。现在 `forward` 直接复用批量路径。
    """
    torch = pytest.importorskip("torch")
    encoder = EntityEncoder(dim=32, num_buckets=512)
    for entity in _organism_context()["state"]["entities"]:
        single = encoder(entity)
        batched = encoder.encode_batched([encoder.feature_group(entity)])[0]
        assert torch.equal(single, batched), entity["id"]


def test_numeric_features_is_deterministic_padded_and_skips_non_numeric():
    assert numeric_features({"a": 3.0}) == numeric_features({"a": 3.0})
    assert numeric_features({}) == [0.0] * DEFAULT_MAX_NUMERIC
    assert len(numeric_features({"a": 1.0})) == DEFAULT_MAX_NUMERIC
    # 字符串与布尔不算数值属性
    assert numeric_features({"zone": "z", "alive": True, "energy": 3.0})[0] == \
        numeric_features({"energy": 3.0})[0]
