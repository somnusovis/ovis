"""Agent 集成测试(方案 3.8/10 验收:Dummy 模型跑通完整任务,无须人工干预)。"""

import json
import socket
from pathlib import Path

from ldm.agent.loop import AgentLoop
from ldm.agent.scheduler import Scheduler
from ldm.cli.ldm_cli import main as cli_main
from ldm.context.task_types import (
    GOAL_FIND_FILE,
    GOAL_IDENTIFY_PORT_OWNER,
    GOAL_READ_CONFIG,
    GOAL_LIST_DIRECTORY,
    GOAL_READ_FILE,
)
from ldm.core.schemas.task import Task
from ldm.data.exporter import load_jsonl
from ldm.model.decision_model import RuleBasedModel


def make_loop(workspace: Path, **overrides) -> AgentLoop:
    params = dict(
        model=RuleBasedModel(),
        workspace=str(workspace),
        max_steps=12,
        fs_depth=2,
    )
    params.update(overrides)
    return AgentLoop(**params)


def test_full_episode_read_config(workspace: Path):
    """验收标准:循环调用工具并最终完成任务,无须人工干预。"""
    loop = make_loop(workspace)
    try:
        result = loop.run_episode(Task(goal=GOAL_READ_CONFIG))
    finally:
        loop.recorder.close()
        loop.close()
    assert result.success, f"任务应完成: {result.summary()}"
    assert result.stop_reason == "finished"
    assert result.final_reason == "read_completed"
    tools_called = [d.tool_id for d in result.decisions if d.action_type == "tool_call"]
    assert "filesystem.read" in tools_called
    assert result.steps <= 6


def test_episode_records_trajectory(workspace: Path, tmp_path: Path):
    traj = tmp_path / "trajectory.jsonl"
    loop = make_loop(workspace, trajectory_path=traj)
    try:
        loop.run_episode(Task(goal=GOAL_READ_CONFIG))
    finally:
        loop.recorder.close()
        loop.close()
    records = load_jsonl(traj)
    assert records
    first = records[0]
    # 方案 2.5 节 TrajectoryStep 完整字段
    assert {"step", "state", "context", "decision", "observation", "next_state", "episode_id"} <= set(first)
    assert first["context"]["task"]["goal"] == GOAL_READ_CONFIG
    assert first["step"] == 1


def test_episode_find_file_navigates_subdirs(workspace: Path):
    loop = make_loop(workspace)
    try:
        result = loop.run_episode(Task(goal=GOAL_FIND_FILE, parameters={"suffix": ".py"}))
    finally:
        loop.recorder.close()
        loop.close()
    assert result.success and result.final_reason == "found:src/main.py"


def test_episode_list_directory(workspace: Path):
    loop = make_loop(workspace)
    try:
        result = loop.run_episode(Task(goal=GOAL_LIST_DIRECTORY))
    finally:
        loop.recorder.close()
        loop.close()
    assert result.success and result.final_reason == "listed"


def test_episode_identify_port_owner(workspace: Path):
    """真实端口:本进程监听,决策模型应通过 network.sockets 找到归属 PID。"""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.listen(1)
    try:
        loop = make_loop(workspace)
        try:
            result = loop.run_episode(Task(goal=GOAL_IDENTIFY_PORT_OWNER, parameters={"port": port}))
        finally:
            loop.recorder.close()
            loop.close()
    finally:
        sock.close()
    assert result.success, result.summary()
    assert f"port_{port}_owner_pid_" in result.final_reason


def test_permission_denied_stops_episode(workspace: Path):
    """安全验收:无 read 权限时验证器持续拒绝,循环在上限内终止(方案 3.6/8 节)。"""

    class StubbornModel:
        """总是提出同一个无权限调用,验证 invalid_action_loop 终止策略。"""

        def decide(self, context):
            from ldm.core.schemas.decision import Decision

            return Decision(action_type="tool_call", tool_id="filesystem.read", arguments={"path": "config.yaml"})

    loop = make_loop(workspace, model=StubbornModel(), granted_permissions=())
    try:
        result = loop.run_episode(Task(goal=GOAL_READ_CONFIG))
    finally:
        loop.recorder.close()
        loop.close()
    assert not result.success
    assert result.stop_reason == "invalid_action_loop"
    assert result.steps <= 4  # 1 次正常 + 达到连续非法上限即终止


def test_max_steps_terminates_failing_loop(workspace: Path):
    """工具反复失败(非非法动作)时,轮次上限兜底(方案 10 节恢复率场景)。"""

    class RetryingModel:
        def decide(self, context):
            from ldm.core.schemas.decision import Decision

            return Decision(action_type="tool_call", tool_id="filesystem.read", arguments={"path": "ghost.txt"})

    loop = make_loop(workspace, model=RetryingModel(), granted_permissions=("read", "query"), max_steps=4)
    try:
        result = loop.run_episode(Task(goal=GOAL_READ_FILE, parameters={"path": "ghost.txt"}))
    finally:
        loop.recorder.close()
        loop.close()
    assert not result.success
    assert result.stop_reason == "max_steps_reached"
    assert result.steps == 5


def test_scheduler_runs_batch(workspace: Path):
    loop = make_loop(workspace)
    try:
        results = Scheduler(loop).run_all(
            [Task(goal=GOAL_READ_CONFIG), Task(goal=GOAL_LIST_DIRECTORY)]
        )
        summary = Scheduler.summarize(results)
    finally:
        loop.recorder.close()
        loop.close()
    assert summary["episodes"] == 2
    assert summary["completed"] == 2
    assert summary["task_completion_rate"] == 1.0


def test_cli_run_end_to_end(workspace: Path, tmp_path: Path):
    """CLI 验收:python -m ldm.cli.ldm_cli run --task read_config。"""
    traj = tmp_path / "traj.jsonl"
    code = cli_main(
        [
            "run",
            "--task",
            "read_config",
            "--path",
            str(workspace),
            "--trajectory-out",
            str(traj),
            "--json",
        ]
    )
    assert code == 0
    assert traj.exists()
    assert json.loads(json.dumps(load_jsonl(traj)[0]))["step"] == 1


def test_cli_inspect_runs(workspace: Path, capsys):
    code = cli_main(["inspect", "--path", str(workspace)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["version"] == "1.0"
    assert "config.yaml" in payload["files"]


def test_cli_tools_lists_plugins(capsys):
    assert cli_main(["tools"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    ids = {line["tool_id"] for line in lines}
    assert "filesystem.read" in ids and "system.command" in ids


def test_exporter_masks_and_filters(workspace: Path, tmp_path: Path):
    """方案 9 节:导出脱敏(凭证/IP)与按目标过滤。"""
    from ldm.data.exporter import export

    traj = tmp_path / "raw.jsonl"
    loop = make_loop(workspace, trajectory_path=traj)
    try:
        loop.run_episode(Task(goal=GOAL_READ_CONFIG))
    finally:
        loop.recorder.close()
        loop.close()

    records = load_jsonl(traj)
    records[0]["context"]["password"] = "hunter2"
    records[0]["state"]["ip_addresses"] = ["10.1.2.3"]
    out = tmp_path / "clean.jsonl"
    count = export(records, out, mask_ips=True)
    assert count == len(records)

    rows = load_jsonl(out)
    assert rows[0]["context"]["password"] == "***MASKED***"
    assert rows[0]["state"]["ip_addresses"] == ["<IP>"]
    # 原始记录中的决策内容不被破坏
    assert rows[0]["decision"]["tool_id"] in (None, "filesystem.read")

    # 按目标过滤:导出 0 条
    assert export(records, tmp_path / "none.jsonl", goal_filter="NO_SUCH_GOAL") == 0
