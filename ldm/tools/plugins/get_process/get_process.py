"""get_process 插件:查询进程详细信息(参数 pid 可选),低风险,需 query 权限。"""

from __future__ import annotations

from typing import Any

import psutil

from ldm.executor.sandbox import ToolError

_MAX_PROCS = 30
_ATTRS = ["pid", "name", "status", "cmdline", "username", "create_time"]


def run(pid: int | None = None) -> dict[str, Any]:
    processes: list[dict[str, Any]] = []
    if pid is not None:
        try:
            proc = psutil.Process(int(pid))
            processes.append(_safe_attrs(proc))
        except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
            raise ToolError(f"process not accessible: pid={pid} ({exc.__class__.__name__})") from exc
    else:
        for proc in psutil.process_iter(attrs=_ATTRS):
            info = proc.info
            processes.append(
                {
                    "pid": info.get("pid"),
                    "name": info.get("name"),
                    "status": info.get("status"),
                    "cmdline": " ".join(info.get("cmdline") or [])[:200] or None,
                    "username": info.get("username"),
                }
            )
            if len(processes) >= _MAX_PROCS:
                break
        processes.sort(key=lambda p: p.get("pid") or 0)
    return {"processes": processes, "count": len(processes)}


def _safe_attrs(proc: psutil.Process) -> dict[str, Any]:
    try:
        info = proc.as_dict(attrs=_ATTRS)
    except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
        raise ToolError(f"process not accessible: {exc.__class__.__name__}") from exc
    info["cmdline"] = " ".join(info.get("cmdline") or [])[:200] or None
    return info
