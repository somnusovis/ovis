"""Phase 4 接入前的两条 LDM 绊线（tripwire）。

**裁定 4：纯测试，不改实现。** 目的不是"修"什么，而是把两个**静默**行为钉死，
避免 Phase 4 把 Brain 接进 Digital Organism 时出现
"明明设置了 organism 工具，加载模型后又悄悄变回旧配置"这类幽灵问题。

两条都是**实测确认过**的行为（2026-09-22 只读探针），不是猜测：

① `TorchDecisionModel.load_state_dict()` 会用 checkpoint 里的 `config`
   覆盖 `self.cfg`（含 `tool_ids` / `max_actions`）。
   → 正确顺序是 **先 load，再改 cfg**。"先构造带 organism tool_ids 的 config、
     再 load" 是最自然的写法，而它**是错的**。

② `RuleBasedModel.decide()` 是目标分派式的：只认 6 个数据集 goal，
   其余一律 `finish("unknown_goal")`。
   → 它**不能**当 Digital Organism 的规则脑（organism 的 goal 是 `SURVIVE`），
     只能继续作为 LDM 数据集侧的 fallback。
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from ldm.model.decision_model import DATASET_TOOL_IDS, ModelConfig, RuleBasedModel, TorchDecisionModel

# Phase 3.1–3.3 定的 organism 动作空间（4 个，别在这里造第二份真相源）
ORGANISM_TOOLS: tuple[str, ...] = (
    "organism.search",
    "organism.move",
    "organism.eat",
    "organism.rest",
)

# `RuleBasedModel` 认识的全部 goal（源码里就是这几条 if 分支）
KNOWN_GOALS = (
    "READ_CONFIG",
    "READ_FILE",
    "FIND_FILE",
    "LIST_DIRECTORY",
    "IDENTIFY_PORT_OWNER",
    "INSPECT_PROCESS",
    "PORT_OWNER_DETAILS",
)


def _small_cfg(tool_ids: tuple[str, ...]) -> ModelConfig:
    """能跑得起来的最小配置（不碰默认 10M）。"""
    return ModelConfig(layers=1, hidden_size=32, num_heads=2, hash_buckets=64,
                       max_entities=8, tool_ids=tool_ids)


def _organism_context() -> dict:
    """一个**真实形状**的 organism context（键与 `bridge/sensor.py` 一致）。

    只保留 `_context_tools` / `_features` 会读的字段。
    """
    return {
        "task": {"goal": "SURVIVE", "parameters": {}},
        "state": {
            "entities": [
                {"id": "food:000001", "type": "food", "attributes": {"energy": 4.0}},
                {"id": "location:z1", "type": "location", "attributes": {}},
            ],
            "observation": {"self": {"energy": 50.0, "health": 100.0}},
            "relations": [],
        },
        "tools": list(ORGANISM_TOOLS),
        "history": [],
    }


# =============================================================================
# 陷阱 ①：load_state_dict() 用 checkpoint 的 config 覆盖 self.cfg
# =============================================================================

def test_load_state_dict_overwrites_the_callers_tool_ids():
    """绊线：加载 checkpoint 会**静默撤销**调用方设置的 `tool_ids`。

    这不是 bug，是 `load_state_dict()` 的既有语义（`decision_model.py:718`）：

        self.cfg = replace(self.cfg, **{k: v for k, v in state["config"].items() ...})

    钉死它的理由：Phase 4 必须用 organism 工具表，而"先建 cfg 再 load"是最自然的
    写法 —— 一旦被覆盖，模型只会输出 filesystem/network 工具，再经
    `apply_action` 抛 `ToolError` → 回退 `idle` → **生物饿死**，且全程无报错。
    """
    pytest.importorskip("torch")

    src = TorchDecisionModel(_small_cfg(DATASET_TOOL_IDS))
    ckpt = src.state_dict()

    dst = TorchDecisionModel(_small_cfg(ORGANISM_TOOLS))
    assert dst.cfg.tool_ids == ORGANISM_TOOLS          # 构造后确实是我们设的

    dst.load_state_dict(ckpt)

    # ↓ 绊线本体：调用方设的值**没了**，被 checkpoint 里的 9 个 fs/net 工具顶掉
    assert dst.cfg.tool_ids == DATASET_TOOL_IDS
    assert dst.cfg.tool_ids != ORGANISM_TOOLS


def test_every_config_field_is_overwritten_not_just_tool_ids():
    """绊线：被覆盖的不止 `tool_ids` —— **每一个** config 字段都会。

    这里用**不改模块形状**的字段（`dropout` / `learning_rate`）来观测，
    避免形状错误混进来干扰判断。
    """
    pytest.importorskip("torch")

    src = TorchDecisionModel(_small_cfg(DATASET_TOOL_IDS))
    ckpt = src.state_dict()

    # checkpoint 的 config 里带着全部字段 —— 包括会改形状的那些
    for key in ("tool_ids", "max_actions", "hidden_size", "layers", "dropout", "learning_rate"):
        assert key in ckpt["config"], key

    cfg = replace(_small_cfg(DATASET_TOOL_IDS), dropout=0.9, learning_rate=9e-9)
    dst = TorchDecisionModel(cfg)
    assert (dst.cfg.dropout, dst.cfg.learning_rate) == (0.9, 9e-9)

    dst.load_state_dict(ckpt)

    assert dst.cfg.dropout == src.cfg.dropout
    assert dst.cfg.learning_rate == src.cfg.learning_rate
    assert (dst.cfg.dropout, dst.cfg.learning_rate) != (0.9, 9e-9)


def test_a_shape_changing_mismatch_pollutes_cfg_even_on_the_error_path():
    """绊线：`max_actions` 不一致时，`load_state_dict` 会**先改 cfg、再抛形状错**。

    也就是说**异常路径上 cfg 也已经被污染了** —— 不能靠"它抛错了所以没生效"
    来自我安慰。修法永远是"load 之后再设"，而不是"看看有没有报错"。
    """
    pytest.importorskip("torch")

    src = TorchDecisionModel(_small_cfg(DATASET_TOOL_IDS))
    ckpt = src.state_dict()

    dst = TorchDecisionModel(replace(_small_cfg(ORGANISM_TOOLS), max_actions=8))
    assert dst.cfg.max_actions == 8

    with pytest.raises(RuntimeError, match="size mismatch"):
        dst.load_state_dict(ckpt)

    # 抛错之后 cfg 已经是 checkpoint 的值了
    assert dst.cfg.max_actions == src.cfg.max_actions == 16
    assert dst.cfg.tool_ids == DATASET_TOOL_IDS


def test_the_only_correct_order_is_load_then_override():
    """正面锁：**先 load、再改 cfg** 才有效 —— 这是 Phase 4 必须遵守的顺序。

    同时证明改完之后 `_context_tools` 真的跟着变（否则等于没改）。
    """
    pytest.importorskip("torch")

    src = TorchDecisionModel(_small_cfg(DATASET_TOOL_IDS))
    ckpt = src.state_dict()

    model = TorchDecisionModel(_small_cfg(ORGANISM_TOOLS))
    model.load_state_dict(ckpt)
    assert model._context_tools(_organism_context()) == list(DATASET_TOOL_IDS)  # 错序的结果

    # ✅ 正确顺序
    model.cfg = replace(model.cfg, tool_ids=ORGANISM_TOOLS)
    assert model.cfg.tool_ids == ORGANISM_TOOLS
    assert model._context_tools(_organism_context()) == list(ORGANISM_TOOLS)


def test_the_overwrite_trap_reproduces_blocker_one_end_to_end():
    """把陷阱与"阻塞 1"的后果串起来（这是 Phase 4 侦察的实测结论）。

    用错序加载 → `_context_tools` 回退到 `cfg.tool_ids`（那 9 个 fs/net 工具）
    → 模型**永远不可能**输出 organism 工具。
    """
    pytest.importorskip("torch")

    src = TorchDecisionModel(_small_cfg(DATASET_TOOL_IDS))
    model = TorchDecisionModel(_small_cfg(ORGANISM_TOOLS))
    model.load_state_dict(src.state_dict())        # 错序

    tools = model._context_tools(_organism_context())
    # 上游 context 里是 organism 工具，与 cfg 无交集 → 回退分支
    assert tools == list(DATASET_TOOL_IDS)
    assert not any(t.startswith("organism.") for t in tools)

    # 模型只能在这 9 个里 argmax —— 输出一定不是 organism 动作
    for decision in model.decode_batch([_organism_context()] * 8):
        assert decision["tool_id"] is None or not decision["tool_id"].startswith("organism.")


# =============================================================================
# 陷阱 ②：RuleBasedModel 对未知 goal 一律 finish("unknown_goal")
# =============================================================================

def test_rule_model_finishes_on_the_organism_goal():
    """绊线：organism 的 goal 是 `SURVIVE`，`RuleBasedModel` 不认识它。

    → 它**不能**当 Digital Organism 的规则脑（bridge 有自己的规则策略）。
    """
    decision = RuleBasedModel().decide(_organism_context())

    assert decision.action_type == "finish"
    assert decision.tool_id is None
    assert decision.reason == "unknown_goal"


@pytest.mark.parametrize("goal", KNOWN_GOALS)
def test_rule_model_does_recognise_the_dataset_goals(goal: str):
    """反向锁：这 6 个 goal 是**认识**的（不是所有 goal 都走 unknown 分支）。

    否则上面那条测试可能只是因为 `RuleBasedModel` 整体坏掉才通过。
    """
    context = {
        "task": {"goal": goal, "parameters": {}},
        "state": {"cwd": ".", "files": [], "processes": []},
        "tools": ["filesystem.list", "filesystem.stat"],
        "history": [],
    }
    decision = RuleBasedModel().decide(context)

    assert decision.action_type in ("tool_call", "finish")
    assert decision.reason != "unknown_goal"


def test_unknown_goal_is_a_hard_dispatch_cliff_not_a_fallback_chain():
    """绊线：goal 分派是**悬崖**，不是"不匹配就往下试"的链。

    任意非 6 个 goal 的字符串都直接 finish —— 包括拼写近似值。
    """
    model = RuleBasedModel()
    for goal in ("SURVIVE", "survive", "READ_CONFIGS", "", "ORGANISM_SURVIVE"):
        context = {
            "task": {"goal": goal, "parameters": {}},
            "state": {"cwd": ".", "files": ["config.yaml"], "processes": []},
            "tools": ["filesystem.read"],
            "history": [],
        }
        assert model.decide(context).reason == "unknown_goal", goal
