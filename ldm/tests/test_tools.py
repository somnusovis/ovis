"""工具注册/插件/沙箱/验证器/执行器测试(方案 3.3/3.6/5 节验收)。"""

import os

import pytest

from ldm.core.schemas.decision import Decision
from ldm.core.schemas.observation import Observation
from ldm.executor.executor import ToolExecutor
from ldm.executor.sandbox import CommandNotAllowed, PathForbidden, ToolError, check_path, run_subprocess
from ldm.executor.validator import Validator
from ldm.tools.registry import build_default_registry
from ldm.world.manager import StateManager
from ldm.world.store import SqliteStateStore

EXPECTED_TOOLS = {"filesystem.read", "filesystem.list", "system.command", "process.inspect", "network.sockets"}


def test_registry_loads_all_plugins():
    registry = build_default_registry()
    ids = {spec.tool_id for spec in registry.list_tools()}
    assert EXPECTED_TOOLS <= ids
    read_spec = registry.get_tool("filesystem.read")
    assert read_spec.permissions == ["read"]
    assert read_spec.risk_level == "low"
    assert registry.get_tool("system.command").risk_level == "high"
    param_names = {p.name for p in read_spec.parameters}
    assert "path" in param_names


# -- read_file ---------------------------------------------------------------

def test_read_file_ok(workspace):
    registry = build_default_registry()
    handler = registry.get_handler("filesystem.read")
    data = handler(path="config.yaml")
    assert "database" in data["content"]
    assert data["path"] == str(workspace / "config.yaml")


def test_read_file_missing(workspace):
    handler = build_default_registry().get_handler("filesystem.read")
    with pytest.raises(ToolError):
        handler(path="no_such_file.txt")


def test_read_file_outside_sandbox_denied():
    """沙箱外的绝对路径必须被拒绝(方案 5 节安全策略)。"""
    with pytest.raises(PathForbidden):
        check_path(os.path.expanduser("~/definitely_not_in_sandbox.txt"))


# -- list_dir ----------------------------------------------------------------

def test_list_dir(workspace):
    handler = build_default_registry().get_handler("filesystem.list")
    data = handler(path=".")
    names = {e["name"] for e in data["entries"]}
    assert {"config.yaml", "notes.md", "data", "src"} <= names
    nested = handler(path=str(workspace / "data"), depth=1)
    assert nested["entries"][0]["name"] == "nested.txt"


def test_list_dir_not_a_directory(workspace):
    handler = build_default_registry().get_handler("filesystem.list")
    with pytest.raises(ToolError):
        handler(path="config.yaml")


# -- run_command(白名单 + 无 shell) -------------------------------------------

def test_run_command_whitelist_violation():
    handler = build_default_registry().get_handler("system.command")
    with pytest.raises(CommandNotAllowed):
        handler(command="definitely-not-a-real-program-xyz --evil")


def test_run_command_allowed():
    handler = build_default_registry().get_handler("system.command")
    import sys

    result = handler(command=f'"{sys.executable}" -c "print(40+2)"', timeout_s=15)
    assert result["returncode"] == 0
    assert "42" in result["stdout"]


def test_sandbox_no_shell_injection():
    """shell 元字符不允许逃逸:整条命令按 argv 拆分,白名单校验第一个词。"""
    with pytest.raises(CommandNotAllowed):
        run_subprocess(["echo", "hello && rm -rf /"])


# -- get_process / get_network -------------------------------------------------

def test_get_process_all():
    handler = build_default_registry().get_handler("process.inspect")
    data = handler()
    assert data["count"] > 0
    assert all("pid" in p for p in data["processes"])


def test_get_process_by_pid():
    handler = build_default_registry().get_handler("process.inspect")
    data = handler(pid=os.getpid())
    assert data["processes"][0]["pid"] == os.getpid()
    assert data["processes"][0]["name"]


def test_get_network():
    handler = build_default_registry().get_handler("network.sockets")
    data = handler()
    assert "connections" in data and "interfaces" in data


# -- Validator(方案 3.6 验收:非法决策被拒绝) -----------------------------------


@pytest.fixture()
def validator_with_state(workspace):
    registry = build_default_registry()
    store = SqliteStateStore(":memory:")
    manager = StateManager(store)
    from ldm.core.schemas.world_state import HardwareState, NetworkState, SystemState, WorldState

    ws = WorldState(
        system=SystemState(os="test", version="1", arch="x86"),
        hardware=HardwareState(cpu_count=1, total_memory_gb=1),
        network=NetworkState(),
        cwd=str(workspace),
        files=["config.yaml"],
        processes=[],
    )
    manager.sync_world_state(ws)
    return Validator(registry, granted_permissions=["read", "query"], state_manager=manager)


def test_validator_accepts_valid_call(validator_with_state, workspace):
    decision = Decision(
        action_type="tool_call",
        tool_id="filesystem.read",
        target_id=f"file:{workspace / 'config.yaml'}",
        arguments={"path": str(workspace / "config.yaml")},
    )
    assert validator_with_state.validate(decision).ok


def test_validator_finish_ok(validator_with_state):
    assert validator_with_state.validate(Decision(action_type="finish")).ok


def test_validator_unknown_tool(validator_with_state):
    result = validator_with_state.validate(Decision(action_type="tool_call", tool_id="nope.exec"))
    assert not result.ok and result.code == "TOOL_NOT_FOUND"


def test_validator_bad_param_type(validator_with_state):
    result = validator_with_state.validate(
        Decision(action_type="tool_call", tool_id="filesystem.read", arguments={"path": 123})
    )
    assert not result.ok and result.code == "INVALID_PARAMS"


def test_validator_missing_required(validator_with_state):
    result = validator_with_state.validate(
        Decision(action_type="tool_call", tool_id="filesystem.read", arguments={})
    )
    assert not result.ok and result.code == "INVALID_PARAMS"


def test_validator_undeclared_arg(validator_with_state):
    result = validator_with_state.validate(
        Decision(action_type="tool_call", tool_id="filesystem.read", arguments={"path": "config.yaml", "evil": True})
    )
    assert not result.ok and result.code == "INVALID_PARAMS"


def test_validator_permission_denied(validator_with_state):
    """execute 权限默认不授予,system.command 必须被拒。"""
    result = validator_with_state.validate(
        Decision(action_type="tool_call", tool_id="system.command", arguments={"command": "python -V"})
    )
    assert not result.ok and result.code == "PERMISSION_DENIED"


def test_validator_target_not_found(validator_with_state):
    result = validator_with_state.validate(
        Decision(
            action_type="tool_call",
            tool_id="filesystem.read",
            target_id="file:/nowhere/ghost.txt",
            arguments={"path": "/nowhere/ghost.txt"},
        )
    )
    assert not result.ok and result.code == "INVALID_TARGET"


# -- Executor(方案 3.7 验收) ---------------------------------------------------

def test_executor_success_and_error(workspace):
    executor = ToolExecutor(build_default_registry())
    good = executor.execute(Decision(action_type="tool_call", tool_id="filesystem.read", arguments={"path": "config.yaml"}))
    assert good.success and "database" in good.data["content"]

    bad = executor.execute(Decision(action_type="tool_call", tool_id="filesystem.read", arguments={"path": "missing.txt"}))
    assert not bad.success and "ToolError" in bad.error


def test_executor_rejects_non_tool_call(workspace):
    executor = ToolExecutor(build_default_registry())
    with pytest.raises(ValueError):
        executor.execute(Decision(action_type="finish"))
