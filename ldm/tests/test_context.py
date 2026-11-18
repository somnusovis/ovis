"""上下文构建器测试(方案 3.4/6 验收:相关性筛选、压缩、预算控制)。"""

import json

from ldm.context.builder import ContextBuilder
from ldm.context.compressor import enforce_budget, json_size, truncate_history
from ldm.context.selector import relevance_filter
from ldm.core.schemas.task import Task
from ldm.core.schemas.world_state import (
    HardwareState,
    NetworkState,
    SystemState,
    WorldState,
)
from ldm.context.task_types import DEFAULT_TOOLSET, GOAL_READ_CONFIG


def make_world_state(workspace, files):
    return WorldState(
        system=SystemState(os="test", version="1", arch="x86"),
        hardware=HardwareState(cpu_count=4, total_memory_gb=8),
        network=NetworkState(interfaces=["eth0"], ip_addresses=["10.0.0.2"]),
        cwd=str(workspace),
        files=files,
        processes=list(range(100, 130)),
    )


def test_selector_read_config_keeps_configs(workspace):
    ws = make_world_state(workspace, ["app.log", "notes.md", "config.yaml", "data/"])
    state = relevance_filter(ws.model_dump(mode="json"), Task(goal=GOAL_READ_CONFIG).to_dict())
    assert state["files"] == ["config.yaml"]
    assert "processes" not in state  # 无关信息被过滤


def test_selector_suffix_matching(workspace):
    ws = make_world_state(workspace, ["a.yaml", "b.txt", "c.yaml"])
    state = relevance_filter(ws.model_dump(mode="json"), Task(goal="FIND_FILE", parameters={"suffix": ".yaml"}).to_dict())
    # FIND_FILE 保留全部条目,匹配由决策模型完成
    assert set(state["files"]) == {"a.yaml", "b.txt", "c.yaml"}


def test_truncate_history():
    history = [{"step": i} for i in range(1, 11)]
    assert [h["step"] for h in truncate_history(history, max_steps=3)] == [8, 9, 10]


def test_enforce_budget_shrinks():
    ctx = {
        "task": {"goal": "X", "parameters": {}},
        "state": {"cwd": "/x", "files": [f"file_{i}.txt" for i in range(200)], "processes": list(range(500))},
        "tools": ["filesystem.read"],
        "history": [{"step": i, "decision": {"tool_id": "t"}, "observation": {"data": "x" * 50}} for i in range(20)],
    }
    budget = 1200
    trimmed = enforce_budget(ctx, budget)
    size = json_size(trimmed)
    assert size <= budget, f"裁剪后 {size} 字符应 <= 预算 {budget}"
    assert trimmed["task"]["goal"] == "X"  # task 始终保留


def test_builder_output_shape(workspace):
    ws = make_world_state(workspace, ["config.yaml", "data/"])
    builder = ContextBuilder(budget_chars=2048, default_tools=DEFAULT_TOOLSET)
    context = builder.build(ws, Task(goal=GOAL_READ_CONFIG), list(DEFAULT_TOOLSET), history=[])
    data = context.model_dump(mode="json")
    assert set(data) == {"task", "state", "tools", "history"}
    assert data["tools"] == list(DEFAULT_TOOLSET)
    assert data["state"]["files"] == ["config.yaml"]
    assert json_size(data) <= 2048


def test_builder_truncates_history(workspace):
    ws = make_world_state(workspace, ["config.yaml"])
    builder = ContextBuilder(max_history_steps=3, default_tools=DEFAULT_TOOLSET)
    history = [{"step": i, "decision": {}, "observation": {}} for i in range(10)]
    context = builder.build(ws, Task(goal=GOAL_READ_CONFIG), [], history=history)
    assert len(context.history) == 3
    assert context.history[-1]["step"] == 9
