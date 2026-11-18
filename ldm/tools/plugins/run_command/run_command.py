"""run_command 插件:受限执行命令行(高风险,需 execute 权限)。

安全策略(方案 5 节):
- 禁用 shell 特性:shlex 拆分为参数列表后以 shell=False 执行;
- 程序白名单限制(见 executor.sandbox.DEFAULT_COMMAND_WHITELIST);
- 限制执行时间与输出大小。
"""

from __future__ import annotations

import shlex
from typing import Any

from ldm.executor.sandbox import CommandNotAllowed, ToolError, run_subprocess


def run(command: str, timeout_s: int = 10) -> dict[str, Any]:
    try:
        argv = shlex.split(command)
    except ValueError as exc:
        raise ToolError(f"cannot parse command: {exc}") from exc
    if not argv:
        raise ToolError("empty command")
    try:
        return run_subprocess(argv, timeout_s=max(1, min(int(timeout_s), 60)))
    except CommandNotAllowed:
        raise  # 沙箱违规需向 Validator/Executor 保留原始类型
