"""轨迹导出器(方案 9 节):遍历轨迹记录导出标准 JSONL,支持过滤与脱敏。

- 凭证类字段(password/secret/token/credential/api_key)默认掩码;
- 可选对 IP 地址做占位符替换;
- 可按任务目标过滤。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from ldm.core.schemas.trajectory import TrajectoryStep

_SENSITIVE_KEY_PARTS = ("password", "secret", "token", "credential", "api_key", "authorization")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def mask_sensitive(obj: Any) -> Any:
    """递归掩码敏感键的值。"""
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            if any(part in str(key).lower() for part in _SENSITIVE_KEY_PARTS) and not isinstance(value, (dict, list)):
                out[key] = "***MASKED***"
            else:
                out[key] = mask_sensitive(value)
        return out
    if isinstance(obj, list):
        return [mask_sensitive(v) for v in obj]
    return obj


def mask_ip_strings(obj: Any) -> Any:
    """递归把 IPv4 字符串替换为占位符。"""
    if isinstance(obj, dict):
        return {k: mask_ip_strings(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [mask_ip_strings(v) for v in obj]
    if isinstance(obj, str):
        return _IPV4_RE.sub("<IP>", obj)
    return obj


def export(
    records: Iterable[TrajectoryStep | dict],
    out_path: str | Path,
    mask_credentials: bool = True,
    mask_ips: bool = False,
    goal_filter: str | None = None,
) -> int:
    """导出 JSONL,返回写出条数。"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(out, "w", encoding="utf-8") as fh:
        for record in records:
            data = record.to_json() if isinstance(record, TrajectoryStep) else dict(record)
            if goal_filter:
                goal = (data.get("context") or {}).get("task", {}).get("goal", "")
                if goal != goal_filter:
                    continue
            if mask_credentials:
                data = mask_sensitive(data)
            if mask_ips:
                data = mask_ip_strings(data)
            fh.write(json.dumps(data, ensure_ascii=True, default=str) + "\n")
            count += 1
    return count


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """读取 JSONL 轨迹文件。"""
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
