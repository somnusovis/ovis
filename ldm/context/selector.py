"""相关性筛选(方案 6 节 Selection):按任务目标保留相关实体,丢弃无关信息。"""

from __future__ import annotations

import os
from typing import Any

from ldm.context.task_types import (
    CONFIG_SUFFIXES,
    GOAL_FIND_FILE,
    GOAL_IDENTIFY_PORT_OWNER,
    GOAL_INSPECT_PROCESS,
    GOAL_LIST_DIRECTORY,
    GOAL_READ_CONFIG,
    GOAL_READ_FILE,
)

DEFAULT_FILE_CAP = 30
DEFAULT_PROC_CAP = 15


def relevance_filter(state: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    """从 WorldState dict 中筛选与任务相关的片段。输出保持稳定键序。"""
    goal = task.get("goal", "")
    params = task.get("parameters", {}) or {}
    files = [f for f in state.get("files", []) if isinstance(f, str)]
    cwd = state.get("cwd", "")

    if goal in (GOAL_READ_CONFIG, GOAL_READ_FILE):
        picked = _pick_files(files, goal, params)
        return {"cwd": cwd, "files": picked}

    if goal in (GOAL_FIND_FILE, GOAL_LIST_DIRECTORY):
        # FIND_FILE 的匹配由决策模型完成,这里保留全部条目(含目录)
        return {"cwd": cwd, "files": files[:100]}

    if goal == GOAL_IDENTIFY_PORT_OWNER:
        return {"cwd": cwd, "ports": _ports_from_state(state)}

    if goal == GOAL_INSPECT_PROCESS:
        return {"cwd": cwd, "processes": state.get("processes", [])[:DEFAULT_PROC_CAP]}

    # 默认(GENERIC/未知目标):保留一份适度的全貌
    return {
        "cwd": cwd,
        "files": files[:DEFAULT_FILE_CAP],
        "processes": state.get("processes", [])[:DEFAULT_PROC_CAP],
        "network": state.get("network", {}),
    }


def _pick_files(files: list[str], goal: str, params: dict[str, Any]) -> list[str]:
    """按任务参数匹配文件;匹配不到时回退为通用候选列表。"""
    filename = str(params.get("filename", "") or "")
    suffix = str(params.get("suffix", "") or "")
    path = str(params.get("path", "") or "")

    # 指定了路径:直接给出
    if goal == GOAL_READ_FILE and path:
        name = os.path.basename(path.replace("\\", "/"))
        return [name] if name in files else [name]

    if filename:
        exact = [f for f in files if os.path.basename(f) == filename]
        if exact:
            return exact
    if suffix:
        matched = [f for f in files if f.endswith(suffix) and not f.endswith("/")]
        if matched:
            return matched
    if goal == GOAL_READ_CONFIG:
        configs = [f for f in files if f.lower().endswith(CONFIG_SUFFIXES) and not f.endswith("/")]
        if configs:
            return configs
    # 回退:非目录条目
    return [f for f in files if not f.endswith("/")][:DEFAULT_FILE_CAP]


def _ports_from_state(state: dict[str, Any]) -> list[dict[str, Any]]:
    """端口信息来自 network.sockets 观察回写后的实体(若上下文提供了)。"""
    return list(state.get("ports", []))
