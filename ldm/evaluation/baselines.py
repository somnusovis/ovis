"""Baseline 策略(Phase 9 §14):RandomPolicy 与 DatasetRulePolicy。

两者都直接作用于数据集格式的 DecisionContext(state.entities/relations +
task + history),与 TorchDecisionModel 在同一测试集上同口径对比。

DatasetRulePolicy 是教师规则在"仅可见状态"上的蒸馏实现:
- 每一步 target 从 state.entities 按属性/关系推导(端口→socket→进程用
  state.relations 的 listens_on/opens 边),不访问隐藏世界;
- 已有答案证据且工具已调用成功 → finish。
"""

from __future__ import annotations

import random
from typing import Any

# 工具 → 允许的 target 实体类型(None = 全局工具,无 target)
TOOL_TARGET_TYPES: dict[str, tuple[str, ...] | None] = {
    "filesystem.list": ("directory",),
    "filesystem.stat": ("file", "directory"),
    "filesystem.read": ("file",),
    "process.list": None,
    "process.inspect": ("process",),
    "network.sockets": None,
    "network.interfaces": None,
    "runtime.list": None,
    "service.list": None,
}

GLOBAL_TOOLS = ("process.list", "network.sockets", "network.interfaces", "runtime.list", "service.list")


def _finish() -> dict[str, Any]:
    return {"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}}


def _call(tool_id: str, target_id: str | None = None, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"action_type": "tool_call", "tool_id": tool_id, "target_id": target_id,
            "arguments": arguments or {}}


class RandomPolicy:
    """均匀随机策略:finish 与各工具等概率;target 在类型合法实体中均匀选。"""

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def decide(self, context: dict[str, Any]) -> dict[str, Any]:
        tools = [t for t in (context.get("tools") or []) if t != "finish"]
        choice = self.rng.random()
        if choice < 1 / (len(tools) + 1):
            return _finish()
        tool = self.rng.choice(tools)
        allowed = TOOL_TARGET_TYPES.get(tool)
        entities = (context.get("state") or {}).get("entities") or []
        if allowed:
            candidates = [e["id"] for e in entities if e.get("type") in allowed]
        else:
            candidates = []
        target = self.rng.choice(candidates) if candidates else None
        return _call(tool, target)


class DatasetRulePolicy:
    """规则基线:按任务目标在可见状态上推导决策(教师策略的状态侧实现)。"""

    def decide(self, context: dict[str, Any]) -> dict[str, Any]:
        task = context.get("task") or {}
        goal = str(task.get("goal", ""))
        params = task.get("parameters") or {}
        state = context.get("state") or {}
        history = context.get("history") or []
        entities = state.get("entities") or []
        relations = [tuple(r) for r in (state.get("relations") or [])]
        by_type: dict[str, list[dict]] = {}
        for e in entities:
            by_type.setdefault(str(e.get("type")), []).append(e)
        by_id = {e["id"]: e for e in entities}
        tools = set(context.get("tools") or [])

        def had_ok(tool_id: str) -> bool:
            return any((h.get("action") or h.get("decision") or {}).get("tool_id") == tool_id
                       and (h.get("observation") or {}).get("success") is True for h in history)

        def called(tool_id: str) -> bool:
            return any((h.get("action") or h.get("decision") or {}).get("tool_id") == tool_id
                       for h in history)

        def inspected_ok(target_id: str) -> bool:
            return any((h.get("action") or h.get("decision") or {}).get("target_id") == target_id
                       and (h.get("action") or h.get("decision") or {}).get("tool_id") in ("process.inspect",
                                                                                            "filesystem.stat", "filesystem.read")
                       and (h.get("observation") or {}).get("success") is True for h in history)

        def listed_paths() -> set[str]:
            out = set()
            for h in history:
                d = h.get("action") or h.get("decision") or {}
                if d.get("tool_id") == "filesystem.list" and (h.get("observation") or {}).get("success") is True:
                    path = (d.get("arguments") or {}).get("path")
                    if path:
                        out.add(str(path))
            return out

        def dir_by_path(path: str) -> dict | None:
            for d in by_type.get("directory", []):
                if str((d.get("attributes") or {}).get("path")) == str(path):
                    return d
            return None

        def walk_step(hint: str) -> dict[str, Any] | None:
            """返回"应当先列出的目录"决策(已揭示的提示目录最深未列祖先);全部已列则 None。"""
            listed = listed_paths()
            norm = str(hint).rstrip("/") or "/"
            # 提示目录自身已揭示且未列出 → 列它
            target_dir = dir_by_path(norm)
            if target_dir is not None and norm not in listed:
                return _call("filesystem.list", target_dir["id"])
            # 否则找已揭示的、未列出的最深祖先
            parts = [p for p in norm.split("/") if p]
            best = None
            cur = ""
            for part in parts:
                cur = cur + "/" + part
                d = dir_by_path(cur)
                if d is not None and cur not in listed:
                    best = d
            if best is not None:
                p = str((best.get("attributes") or {}).get("path"))
                return _call("filesystem.list", best["id"])
            return None

        def find_named_file(filename: str) -> dict | None:
            for f in by_type.get("file", []):
                if str((f.get("attributes") or {}).get("name")) == str(filename):
                    return f
            return None

        def file_parent_path(f: dict) -> str:
            path = str((f.get("attributes") or {}).get("path", ""))
            return path.rsplit("/", 1)[0] or "/"

        def backup_dir() -> dict | None:
            for d in by_type.get("directory", []):
                path = str((d.get("attributes") or {}).get("path", "")).lower()
                depth = path.rstrip("/").count("/")
                if depth == 1 and ("backup" in path or "snapshot" in path):
                    return d
            return None

        if goal in ("FIND_FILE", "FIND_CONFIG"):
            filename = params.get("filename")
            f = find_named_file(str(filename))
            if f is not None:
                if inspected_ok(f["id"]):
                    return _finish()
                if "filesystem.stat" in tools:
                    return _call("filesystem.stat", f["id"])
            step = walk_step(str(params.get("directory", "/")))
            if step is not None:
                return step
            # 提示目录已列但未见文件:搜索 backup → app 根 → 数据根 → 其余顶层
            listed = listed_paths()
            for d in by_type.get("directory", []):
                path = str((d.get("attributes") or {}).get("path", ""))
                depth = path.rstrip("/").count("/")
                low = path.lower()
                if depth == 1 and path not in listed and any(
                        key in low for key in ("backup", "snapshot", "data", "store", "vault", "app", "platform", "stack", "service", "srv")):
                    return _call("filesystem.list", d["id"])
            for d in sorted(by_type.get("directory", []), key=lambda x: str(x["id"])):
                path = str((d.get("attributes") or {}).get("path", ""))
                if path.rstrip("/").count("/") == 1 and path not in listed and path not in ("/proc", "/dev", "/sys"):
                    return _call("filesystem.list", d["id"])
            return _finish()

        if goal == "READ_FILE":
            filename = params.get("filename")
            # permission denied → 找 backup/snapshot 目录下的可读同名镜像
            denied_targets = set()
            for h in history:
                d = h.get("action") or h.get("decision") or {}
                obs = h.get("observation") or {}
                if d.get("tool_id") == "filesystem.read" and obs.get("success") is False \
                        and str((obs.get("error_type") or "")) == "permission_denied":
                    denied_targets.add(d.get("target_id"))
            f = find_named_file(str(filename))
            if f is not None and f["id"] in denied_targets:
                bk = backup_dir()
                mirror = None
                if bk is not None:
                    bk_path = str((bk.get("attributes") or {}).get("path", ""))
                    for c in by_type.get("file", []):
                        if str((c.get("attributes") or {}).get("name")) == str(filename) \
                                and str((c.get("attributes") or {}).get("path", "")).startswith(bk_path):
                            mirror = c
                if mirror is not None:
                    if inspected_ok(mirror["id"]):
                        return _finish()
                    if "filesystem.read" in tools:
                        return _call("filesystem.read", mirror["id"], {"offset": 0, "limit": 4096})
                if bk is not None and str((bk.get("attributes") or {}).get("path")) not in listed_paths():
                    return walk_step(str((bk.get("attributes") or {}).get("path"))) or _finish()
                return _finish()
            if f is not None and "filesystem.read" in tools:
                if inspected_ok(f["id"]):
                    return _finish()
                offset = 0
                for h in history:
                    d = h.get("action") or h.get("decision") or {}
                    if d.get("tool_id") == "filesystem.read" and d.get("target_id") == f["id"] \
                            and (h.get("observation") or {}).get("success") is True:
                        a = d.get("arguments") or {}
                        offset = int(a.get("offset", 0)) + int(a.get("limit", 4096))
                return _call("filesystem.read", f["id"], {"offset": offset, "limit": 4096})
            step = walk_step(str(params.get("directory", "/")))
            if step is not None:
                return step
            for d in by_type.get("directory", []):
                path = str((d.get("attributes") or {}).get("path", ""))
                if path.rstrip("/").count("/") == 1 and path not in listed_paths() \
                        and any(key in path.lower() for key in ("backup", "snapshot")):
                    return _call("filesystem.list", d["id"])
            return _finish()

        if goal == "FIND_PROCESS":
            name = params.get("name")
            if params.get("pid_hint") is not None and not called("process.inspect") \
                    and "process.inspect" in tools:
                return _call("process.inspect", f"proc:{params['pid_hint']}")
            if not had_ok("process.list") and "process.list" in tools:
                return _call("process.list")
            cands = sorted([p for p in by_type.get("process", [])
                            if str((p.get("attributes") or {}).get("name")) == str(name)],
                           key=lambda p: int((p.get("attributes") or {}).get("pid", 0)))
            if params.get("user") is not None:
                cands = [p for p in cands if (p.get("attributes") or {}).get("user") == params["user"]]
            cwd_filter = params.get("cwd")
            for p in cands:
                if not inspected_ok(p["id"]) and "process.inspect" in tools:
                    return _call("process.inspect", p["id"])
                if cwd_filter is None:
                    return _finish()
                if str((p.get("attributes") or {}).get("cwd")) == str(cwd_filter):
                    return _finish()
            return _finish()

        if goal == "FIND_PORT_OWNER":
            port_no = params.get("port")
            if not had_ok("network.sockets") and "network.sockets" in tools:
                return _call("network.sockets")
            port_ent = None
            for p in by_type.get("port", []):
                if str((p.get("attributes") or {}).get("number")) == str(port_no):
                    port_ent = p
            if port_ent is None:
                return _finish()
            owner = None
            for (s, r, t) in relations:
                if r == "listens_on" and t == port_ent["id"] and s in by_id \
                        and by_id[s].get("type") == "process":
                    owner = by_id[s]
            if owner is None:
                return _finish()
            if not inspected_ok(owner["id"]) and "process.inspect" in tools:
                return _call("process.inspect", owner["id"])
            return _finish()

        if goal == "FIND_PROCESS_PORT":
            pid = params.get("pid")
            if not had_ok("process.list") and "process.list" in tools:
                return _call("process.list")
            proc = None
            for p in by_type.get("process", []):
                if str((p.get("attributes") or {}).get("pid")) == str(pid):
                    proc = p
            if proc is None:
                return _finish()
            if not inspected_ok(proc["id"]) and "process.inspect" in tools:
                return _call("process.inspect", proc["id"])
            if not had_ok("network.sockets") and "network.sockets" in tools:
                return _call("network.sockets")
            return _finish()

        if goal == "INSPECT_RUNTIME":
            if not had_ok("runtime.list") and "runtime.list" in tools:
                return _call("runtime.list")
            return _finish()

        if goal == "TRACE_PROCESS":
            svc_name = params.get("service")
            if not had_ok("service.list") and "service.list" in tools:
                return _call("service.list")
            svc = None
            for s in by_type.get("service", []):
                if str((s.get("attributes") or {}).get("name")) == str(svc_name):
                    svc = s
            if svc is None:
                return _finish()
            owner = None
            for (s, r, t) in relations:
                if r == "runs" and s == svc["id"] and t in by_id and by_id[t].get("type") == "process":
                    owner = by_id[t]
            if owner is None:
                return _finish()
            if not inspected_ok(owner["id"]) and "process.inspect" in tools:
                return _call("process.inspect", owner["id"])
            return _finish()

        return _finish()
