"""沙箱与资源限制(方案 3.3 / 3.7 / 5 节)。

- 路径限制:文件读写仅允许在沙箱根目录内(默认:当前工作目录 + 系统临时目录,
  可用环境变量 LDM_SANDBOX_ROOTS 扩展,Windows 下用分号分隔)。
- 命令限制:禁用 shell(参数列表形式传给 subprocess),程序白名单,
  限制执行时间与输出大小。不使用 eval/exec。
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from ldm.core.logging_utils import get_json_logger, log_json

logger = get_json_logger("ldm.sandbox")

DEFAULT_TIMEOUT_S = 5
DEFAULT_MAX_OUTPUT = 64 * 1024  # 最大输出字节数

# 命令白名单:仅允许真实可执行程序,不允许 shell 内建/任意程序
DEFAULT_COMMAND_WHITELIST = (
    "python", "python3", "py",
    "pip", "git",
    "where", "tasklist", "ipconfig", "ping", "hostname", "whoami", "systeminfo",
    "ls", "cat", "uname", "ifconfig", "ps",
)


class SandboxViolation(Exception):
    """违反沙箱策略。"""


class PathForbidden(SandboxViolation):
    """访问了沙箱根目录之外的路径。"""


class CommandNotAllowed(SandboxViolation):
    """命令不在白名单内。"""


class ToolError(Exception):
    """工具执行失败(非沙箱原因,如文件不存在、超时)。"""


def sandbox_roots() -> list[Path]:
    """允许读写的根目录列表。"""
    roots = [Path(os.getcwd()).resolve(), Path(tempfile.gettempdir()).resolve()]
    extra = os.environ.get("LDM_SANDBOX_ROOTS", "")
    for part in extra.split(";"):
        if part.strip():
            roots.append(Path(part.strip()).resolve())
    return roots


def check_path(path: str | Path) -> Path:
    """校验路径在沙箱根目录内,返回其绝对路径;否则抛 PathForbidden。"""
    if not str(path).strip():
        raise PathForbidden("empty path")
    candidate = Path(str(path)).expanduser()
    if not candidate.is_absolute():
        candidate = Path(os.getcwd()) / candidate
    resolved = candidate.resolve()
    for root in sandbox_roots():
        try:
            resolved.relative_to(root)
            return resolved
        except ValueError:
            continue
    raise PathForbidden(f"path outside sandbox roots: {resolved}")


def command_whitelist() -> set[str]:
    extra = os.environ.get("LDM_ALLOWED_COMMANDS", "")
    names = {w.strip().lower() for w in extra.split(";") if w.strip()}
    names.update(DEFAULT_COMMAND_WHITELIST)
    return names


def check_command(argv: list[str]) -> None:
    """校验命令(取 argv[0] 的 basename)是否在白名单内。"""
    if not argv:
        raise CommandNotAllowed("empty command")
    exe = Path(argv[0].replace("\\", "/")).name.lower()
    if exe.endswith(".exe"):  # Windows 可执行文件后缀
        exe = exe[:-4]
    if exe not in command_whitelist():
        raise CommandNotAllowed(f"command not whitelisted: {exe}")


def run_subprocess(
    argv: list[str],
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_output: int = DEFAULT_MAX_OUTPUT,
) -> dict[str, Any]:
    """受限执行外部命令:参数列表形式(无 shell)、白名单、超时、输出截断。"""
    check_command(argv)
    log_json(logger, {"event": "subprocess", "argv": argv, "timeout_s": timeout_s})
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            timeout=timeout_s,
            shell=False,  # 禁用 shell 特性,避免注入
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"command timeout after {timeout_s}s: {argv[0]}") from exc
    except OSError as exc:
        raise ToolError(f"command failed to start: {exc}") from exc
    return {
        "stdout": proc.stdout[:max_output].decode("utf-8", errors="replace"),
        "stderr": proc.stderr[:max_output].decode("utf-8", errors="replace"),
        "returncode": proc.returncode,
        "truncated": len(proc.stdout) > max_output or len(proc.stderr) > max_output,
    }
