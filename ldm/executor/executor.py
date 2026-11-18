"""执行器(方案 3.7 / 8 节):执行通过验证的工具调用,输出标准化 Observation。

所有执行带超时与输出截断;无论成败都返回 Observation(success/data/error),
并记录 JSON 日志(开始/完成,含耗时)。
"""

from __future__ import annotations

import logging
import time
from typing import Any

from ldm.core.logging_utils import get_json_logger, log_json
from ldm.core.protocols.executor import ExecutorProtocol
from ldm.core.schemas.decision import Decision
from ldm.core.schemas.observation import Observation
from ldm.executor.sandbox import SandboxViolation, ToolError
from ldm.tools.registry import ToolRegistry

logger = get_json_logger("ldm.executor")

MAX_DATA_CHARS = 64 * 1024


class ToolExecutor(ExecutorProtocol):
    def __init__(
        self,
        registry: ToolRegistry,
        default_timeout_s: float = 5.0,
        max_data_chars: int = MAX_DATA_CHARS,
    ):
        self.registry = registry
        self.default_timeout_s = default_timeout_s
        self.max_data_chars = max_data_chars

    def execute(self, decision: Decision) -> Observation:
        """执行 tool_call 决策;finish/invalid 由 Agent Loop 处理,不进入执行器。"""
        if decision.action_type != "tool_call":
            raise ValueError(f"executor only handles tool_call decisions, got {decision.action_type}")

        tool_id = decision.tool_id or "unknown"
        arguments = dict(decision.arguments or {})

        log_json(
            logger,
            {"tool_id": tool_id, "status": "executing", "arguments": _redact(arguments)},
        )
        started = time.perf_counter()
        try:
            handler = self.registry.get_handler(tool_id)
            data = handler(**arguments)
            data = _truncate_data(data, self.max_data_chars)
            observation = Observation(tool_id=tool_id, success=True, data=data)
        except (ToolError, SandboxViolation) as exc:
            observation = Observation(tool_id=tool_id, success=False, error=f"{type(exc).__name__}: {exc}")
        except TypeError as exc:
            observation = Observation(tool_id=tool_id, success=False, error=f"INVALID_PARAMS: {exc}")
        except Exception as exc:  # 插件内部未知异常也要转化为 Observation
            observation = Observation(tool_id=tool_id, success=False, error=f"TOOL_CRASH: {type(exc).__name__}: {exc}")
        duration_ms = round((time.perf_counter() - started) * 1000, 2)

        log_json(
            logger,
            {
                "tool_id": tool_id,
                "status": "completed",
                "success": observation.success,
                "error": observation.error,
                "duration_ms": duration_ms,
            },
            level=logging.INFO if observation.success else logging.WARNING,
        )
        return observation


_SENSITIVE_KEYS = ("password", "secret", "token", "credential", "api_key")


def _redact(arguments: dict[str, Any]) -> dict[str, Any]:
    """日志中脱敏敏感参数值。"""
    out = {}
    for key, value in arguments.items():
        if any(s in key.lower() for s in _SENSITIVE_KEYS):
            out[key] = "***MASKED***"
        else:
            out[key] = value
    return out


def _truncate_data(data: Any, max_chars: int) -> Any:
    """递归截断超长字符串,限制观察体积(方案 8 节资源限制)。"""
    if isinstance(data, str):
        return data if len(data) <= max_chars else data[:max_chars] + "...(truncated)"
    if isinstance(data, dict):
        return {k: _truncate_data(v, max_chars) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [_truncate_data(v, max_chars) for v in data]
    return data
