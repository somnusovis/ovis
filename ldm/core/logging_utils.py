"""JSON 日志工具(方案 3.7/8 节):每次执行记录结构化日志,便于审计与调试。"""

from __future__ import annotations

import json
import logging
from typing import Any


class JsonFormatter(logging.Formatter):
    """把 dict 消息序列化为单行 JSON,附带时间戳与级别。"""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
        }
        if isinstance(record.msg, dict):
            payload.update(record.msg)
        else:
            payload["message"] = record.getMessage()
        return json.dumps(payload, ensure_ascii=True, default=str)


def get_json_logger(name: str = "ldm", level: int = logging.INFO) -> logging.Logger:
    """获取带 JSON 格式 Handler 的 logger(幂等)。"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


def log_json(logger: logging.Logger, event: dict[str, Any], level: int = logging.INFO) -> None:
    """记录一条结构化 JSON 日志。"""
    logger.log(level, event)
