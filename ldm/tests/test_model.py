"""决策模型测试(方案 3.5/4 验收:接口合法 Decision、规则策略驱动、Transformer 骨架)。"""

import os

import pytest

from ldm.context.task_types import DEFAULT_TOOLSET, TOOL_LIST, TOOL_NETWORK
from ldm.model.decision_model import ModelConfig, RuleBasedModel, TorchDecisionModel


def make_context(goal, parameters=None, files=None, history=None, cwd=".", tools=None):
    return {
        "task": {"goal": goal, "parameters": parameters or {}, "description": ""},
        "state": {"cwd": cwd, "files": files or [], "processes": []},
        "tools": list(tools or DEFAULT_TOOLSET),
        "history": history or [],
    }


# -- RuleBasedModel ------------------------------------------------------------

def test_read_config_first_step_lists_when_no_files():
    decision = RuleBasedModel().decide(make_context("READ_CONFIG", files=[]))
    assert decision.action_type == "tool_call"
    assert decision.tool_id == TOOL_LIST


def test_read_config_reads_candidate_then_finishes():
    model = RuleBasedModel()
    d1 = model.decide(make_context("READ_CONFIG", files=["config.yaml"], cwd="/w"))
    assert d1.tool_id == "filesystem.read"
    assert d1.arguments["path"] == os.path.abspath("/w/config.yaml") or d1.arguments["path"].endswith("config.yaml")
    assert d1.target_id.startswith("file:")

    history = [
        {
            "step": 1,
            "decision": d1.model_dump(mode="json"),
            "observation": {"success": True, "data": {"content": "db: x"}},
        }
    ]
    d2 = model.decide(make_context("READ_CONFIG", files=["config.yaml"], cwd="/w", history=history))
    assert d2.action_type == "finish" and d2.reason == "read_completed"


def test_read_config_finishes_after_failed_read():
    model = RuleBasedModel()
    d1 = model.decide(make_context("READ_CONFIG", files=["config.yaml"], cwd="/w"))
    history = [{"step": 1, "decision": d1.model_dump(mode="json"), "observation": {"success": False, "error": "ToolError: x"}}]
    d2 = model.decide(make_context("READ_CONFIG", files=["config.yaml"], cwd="/w", history=history))
    assert d2.action_type == "finish" and d2.reason == "read_failed"


def test_find_file_matches_then_finishes():
    model = RuleBasedModel()
    d = model.decide(make_context("FIND_FILE", parameters={"suffix": ".py"}, files=["src/main.py", "notes.md"]))
    assert d.action_type == "finish" and d.reason == "found:src/main.py"


def test_find_file_explores_subdirs():
    model = RuleBasedModel()
    d = model.decide(make_context("FIND_FILE", parameters={"suffix": ".py"}, files=["data/"]))
    assert d.action_type == "tool_call" and d.tool_id == TOOL_LIST
    assert d.arguments["path"].endswith("data")


def test_port_owner_flow():
    model = RuleBasedModel()
    d1 = model.decide(make_context("IDENTIFY_PORT_OWNER", parameters={"port": 8080}))
    assert d1.tool_id == TOOL_NETWORK
    history = [
        {
            "step": 1,
            "decision": {"tool_id": TOOL_NETWORK, "arguments": {}},
            "observation": {
                "success": True,
                "data": {"connections": [{"laddr_port": 8080, "status": "LISTEN", "pid": 4321}]},
            },
        }
    ]
    d2 = model.decide(make_context("IDENTIFY_PORT_OWNER", parameters={"port": 8080}, history=history))
    assert d2.action_type == "finish" and d2.reason == "port_8080_owner_pid_4321"


def test_unknown_goal_finishes():
    decision = RuleBasedModel().decide(make_context("SOMETHING_ELSE"))
    assert decision.action_type == "finish"


def test_decision_schema_valid():
    """模型输出必须通过 Decision 协议校验(方案 3.5 验收)。"""
    decision = RuleBasedModel().decide(make_context("READ_CONFIG", files=["config.yaml"]))
    from ldm.core.schemas.decision import Decision

    parsed = Decision.model_validate(decision.model_dump(mode="json"))
    assert parsed.version == "1.0"


# -- TorchDecisionModel(架构验证,torch 缺失时跳过) -------------------------------


def test_torch_model_forward_and_decide():
    pytest.importorskip("torch")
    cfg = ModelConfig(layers=2, hidden_size=64, num_heads=2, hash_buckets=1024, max_entities=16)
    model = TorchDecisionModel(cfg)
    context = make_context(
        "READ_CONFIG",
        files=["config.yaml", "notes.md"],
        cwd="/w",
        tools=list(cfg.tool_ids),
    )
    decision = model.decide(context)
    # 输出必须是合法 Decision(方案 3.5 验收:工具在注册列表中,参数字段合法)
    assert decision.action_type in ("tool_call", "finish")
    if decision.action_type == "tool_call":
        assert decision.tool_id in cfg.tool_ids
        assert all(k in ("path", "pid", "port", "offset", "limit", "command", "suffix", "filename", "depth", "max_entries") for k in decision.arguments)


def test_torch_decode_is_deterministic_dropout_disabled():
    """回归:评估必须关掉 dropout。

    此前全仓库从未调用 `.eval()`,模型停在 train 模式,dropout(p=0.1)在评估时激活 ——
    同一 checkpoint、同一输入两次 decode 会给出不同结果,使消融差值淹没在噪声里。
    """
    pytest.importorskip("torch")
    cfg = ModelConfig(layers=2, hidden_size=64, num_heads=2, hash_buckets=1024,
                      max_entities=16, dropout=0.5)
    model = TorchDecisionModel(cfg)
    contexts = [
        make_context("READ_CONFIG", files=["config.yaml", "notes.md"], cwd="/w", tools=list(cfg.tool_ids))
        for _ in range(4)
    ]
    first = model.decode_batch(contexts)
    second = model.decode_batch(contexts)
    third = model.decode_batch(contexts)
    assert first == second == third


def test_torch_inference_mode_restores_training_state():
    """inference_mode 只应临时关闭 dropout,退出后必须还原(否则训练会被悄悄置为 eval)。"""
    pytest.importorskip("torch")
    cfg = ModelConfig(layers=1, hidden_size=32, num_heads=2, hash_buckets=512, max_entities=8)
    model = TorchDecisionModel(cfg)
    model.backbone.train()
    assert model.backbone.training is True
    with model.inference_mode():
        assert model.backbone.training is False
    assert model.backbone.training is True          # 还原
    model.backbone.eval()
    with model.inference_mode():
        assert model.backbone.training is False
    assert model.backbone.training is False         # 原本就是 eval,不应被改成 train


def test_torch_model_train_batch():
    pytest.importorskip("torch")
    cfg = ModelConfig(layers=1, hidden_size=32, num_heads=2, hash_buckets=512, max_entities=8)
    model = TorchDecisionModel(cfg)
    contexts = [
        make_context("READ_CONFIG", files=["config.yaml"], cwd="/w", tools=list(cfg.tool_ids)),
        make_context("READ_CONFIG", files=["other.yaml"], cwd="/w", tools=list(cfg.tool_ids)),
    ]
    actions = [{"tool_id": "filesystem.read"}, {"action_type": "finish"}]
    loss1 = model.train_batch(contexts, actions)
    loss2 = model.train_batch(contexts, actions)
    assert isinstance(loss1, float) and loss1 >= 0.0
    assert isinstance(loss2, float)


def test_model_config_from_yaml():
    """configs/small_model.yaml 应能加载为 ModelConfig(方案 12 节)。"""
    import yaml

    data = yaml.safe_load(open("ldm/configs/small_model.yaml", encoding="utf-8"))
    cfg = ModelConfig.from_dict(data["model"])
    assert cfg.layers == 6 and cfg.hidden_size == 256 and cfg.num_heads == 4
