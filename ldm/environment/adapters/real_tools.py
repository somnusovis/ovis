"""真实只读工具执行器(Phase 10 §三/§五)。

9 个只读工具面向真实机器执行;观察 shape 与训练分布
(dataset_generator/tools/*.py)逐字段一致,模型无需感知环境切换:
- filesystem.list / stat / read:实时访问真实磁盘(只读);
- process.list / inspect、network.sockets / interfaces、runtime.list、
  service.list:读取 collect() 采集的真实快照。
system.command 不注册;错误 taxonomy 与合成环境一致(file_not_found /
permission_denied / invalid_arguments / process_not_found / timeout)。
"""

from __future__ import annotations

import os
from typing import Any

from ldm.environment.adapters.local import LocalMachineAdapter

READ_LIMIT = 4096


def _fail(tool_id: str, etype: str, target_id: str | None, detail: str = "") -> dict[str, Any]:
    err: dict[str, Any] = {"type": etype, "target_id": target_id}
    if detail:
        err["detail"] = detail
    return {"tool_id": tool_id, "success": False, "data": None, "error": err}


def _ok(tool_id: str, data: dict[str, Any]) -> dict[str, Any]:
    return {"tool_id": tool_id, "success": True, "data": data, "error": None}


class RealToolExecutor:
    """只读工具执行器。decision 为 dict(action_type/tool_id/target_id/arguments)。"""

    TOOL_IDS = ("filesystem.list", "filesystem.stat", "filesystem.read", "process.list",
                "process.inspect", "network.sockets", "network.interfaces", "runtime.list", "service.list")

    def __init__(self, adapter: LocalMachineAdapter):
        self.adapter = adapter

    # -- 入口 ------------------------------------------------------------------
    def execute(self, decision: dict[str, Any]) -> dict[str, Any]:
        tool_id = decision.get("tool_id")
        handler = {
            "filesystem.list": self.fs_list, "filesystem.stat": self.fs_stat, "filesystem.read": self.fs_read,
            "process.list": self.proc_list, "process.inspect": self.proc_inspect,
            "network.sockets": self.net_sockets, "network.interfaces": self.net_ifs,
            "runtime.list": self.runtime_list, "service.list": self.service_list,
        }.get(tool_id)
        if handler is None:
            return _fail("finish" if not tool_id else tool_id, "tool_not_found", None, f"unknown tool {tool_id}")
        try:
            return handler(decision)
        except PermissionError as exc:
            return _fail(tool_id, "permission_denied", decision.get("target_id"), str(exc))
        except (FileNotFoundError, ProcessLookupError) as exc:
            return _fail(tool_id, "file_not_found", decision.get("target_id"), str(exc))
        except OSError as exc:
            return _fail(tool_id, "timeout", decision.get("target_id"), str(exc)[:120])

    # -- filesystem(实时读真实磁盘) --------------------------------------------
    def _target_entity(self, target_id: str | None):
        return self.adapter.world.get(target_id) if target_id else None

    def _target_path(self, decision: dict[str, Any]) -> str | None:
        e = self._target_entity(decision.get("target_id"))
        if e is not None:
            return e.attributes.get("path")
        return (decision.get("arguments") or {}).get("path")

    def fs_list(self, decision: dict[str, Any]) -> dict[str, Any]:
        path = self._target_path(decision)
        if not path or not os.path.isdir(path):
            return _fail("filesystem.list", "file_not_found", decision.get("target_id"), "no such directory")
        dir_id = decision.get("target_id") or self.adapter._path_index.get(os.path.abspath(path))
        try:
            names = sorted(os.listdir(path))[:400]
        except PermissionError:
            return _fail("filesystem.list", "permission_denied", dir_id, "directory not listable")
        entries = []
        for name in names:
            full = os.path.join(path, name)
            is_dir = os.path.isdir(full)
            ent = self.adapter._ensure_dir(full) if is_dir else self.adapter._ensure_file(full)
            if ent is None:
                continue
            entries.append({"name": name, "type": ent.type, "size": ent.attributes.get("size"),
                            "entity_id": ent.id})
        return _ok("filesystem.list", {"path": path, "dir_entity_id": dir_id,
                                       "count": len(entries), "entries": entries})

    def fs_stat(self, decision: dict[str, Any]) -> dict[str, Any]:
        path = self._target_path(decision)
        if not path or not os.path.exists(path):
            return _fail("filesystem.stat", "file_not_found", decision.get("target_id"), "no such file")
        e = self.adapter._ensure_file(path) if os.path.isfile(path) else self.adapter._ensure_dir(path)
        st = os.stat(path)
        return _ok("filesystem.stat", {"entity_id": e.id, "type": e.type, "path": path,
                                       "name": os.path.basename(path) or path, "size": st.st_size,
                                       "mode": oct(st.st_mode & 0o777), "owner": e.attributes.get("owner"),
                                       "modified": st.st_mtime})

    def fs_read(self, decision: dict[str, Any]) -> dict[str, Any]:
        path = self._target_path(decision)
        args = decision.get("arguments") or {}
        offset = int(args.get("offset", 0))
        limit = int(args.get("limit", READ_LIMIT))
        if offset < 0 or limit <= 0 or limit > 65536:
            return _fail("filesystem.read", "invalid_arguments", decision.get("target_id"), "bad offset/limit")
        if not path or not os.path.isfile(path):
            return _fail("filesystem.read", "file_not_found", decision.get("target_id"), "no such file")
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                fh.seek(offset)
                content = fh.read(limit)
        except UnicodeError:
            return _fail("filesystem.read", "invalid_arguments", decision.get("target_id"), "binary file")
        except PermissionError:
            return _fail("filesystem.read", "permission_denied", decision.get("target_id"), "file not readable")
        size = os.path.getsize(path)
        e = self.adapter._ensure_file(path)
        return _ok("filesystem.read", {"entity_id": e.id, "path": path, "name": os.path.basename(path),
                                       "size": size, "content": content, "offset": offset, "limit": limit})

    # -- 其余工具(真实快照) -----------------------------------------------------
    def proc_list(self, _decision: dict[str, Any]) -> dict[str, Any]:
        rows = [{"entity_id": p.id, "pid": p.attributes.get("pid"), "name": p.attributes.get("name"),
                 "user": p.attributes.get("user"), "state": p.attributes.get("state")}
                for p in sorted(self.adapter.world.by_type("process"),
                                key=lambda e: int(e.attributes.get("pid", 0)))]
        return _ok("process.list", {"count": len(rows), "processes": rows})

    def proc_inspect(self, decision: dict[str, Any]) -> dict[str, Any]:
        p = self._target_entity(decision.get("target_id"))
        if p is None or p.type != "process":
            return _fail("process.inspect", "process_not_found", decision.get("target_id"), "no such process")
        a = p.attributes
        open_files = [{"entity_id": fid, "path": self.adapter.world.get(fid).attributes.get("path")}
                      for fid in (a.get("open_files") or []) if self.adapter.world.get(fid) is not None]
        return _ok("process.inspect", {"entity_id": p.id, "pid": a.get("pid"), "name": a.get("name"),
                                       "user": a.get("user"), "state": a.get("state"), "ppid": a.get("ppid"),
                                       "cmdline": a.get("cmdline"), "exe": a.get("exe"), "cwd": a.get("cwd"),
                                       "open_files": open_files})

    def net_sockets(self, _decision: dict[str, Any]) -> dict[str, Any]:
        rows = []
        for s in self.adapter.world.by_type("socket"):
            a = s.attributes
            owner = None
            for (src, rel, _t) in self.adapter.world.to_entity(s.id, "opens"):
                owner = src
                break
            port_ent = None
            for (_s, _r, t) in self.adapter.world.from_entity(s.id, "listens_on"):
                port_ent = t
                break
            rows.append({"entity_id": s.id, "protocol": a.get("protocol"), "local_addr": a.get("local_addr"),
                         "local_port": a.get("local_port"), "remote_addr": a.get("remote_addr"),
                         "remote_port": a.get("remote_port"), "state": a.get("state"),
                         "process_entity_id": owner, "port_entity_id": port_ent})
        return _ok("network.sockets", {"count": len(rows), "sockets": rows})

    def net_ifs(self, _decision: dict[str, Any]) -> dict[str, Any]:
        rows = []
        for itf in self.adapter.world.by_type("network_interface"):
            ips = [{"entity_id": t} for (_s, _r, t) in self.adapter.world.from_entity(itf.id, "has_ip")]
            rows.append({"entity_id": itf.id, "name": itf.attributes.get("name"), "ip_addresses": ips})
        return _ok("network.interfaces", {"count": len(rows), "interfaces": rows})

    def runtime_list(self, _decision: dict[str, Any]) -> dict[str, Any]:
        rows = [{"entity_id": r.id, "name": r.attributes.get("name"), "version": r.attributes.get("version"),
                 "path": r.attributes.get("path")} for r in self.adapter.world.by_type("runtime")]
        return _ok("runtime.list", {"count": len(rows), "runtimes": rows})

    def service_list(self, _decision: dict[str, Any]) -> dict[str, Any]:
        rows = []
        for s in self.adapter.world.by_type("service"):
            owner = None
            for (_s2, _r, t) in self.adapter.world.from_entity(s.id, "runs"):
                owner = t
                break
            rows.append({"entity_id": s.id, "name": s.attributes.get("name"), "status": s.attributes.get("status"),
                         "description": s.attributes.get("description"), "process_entity_id": owner})
        return _ok("service.list", {"count": len(rows), "services": rows})


# 只读 ToolSpec(供 Validator 校验;与训练词表一致)
def build_real_tool_specs() -> list[dict[str, Any]]:
    from ldm.core.schemas.tool_spec import ToolParam, ToolSpec

    def spec(tool_id, desc, params, perms=("read",)):
        return ToolSpec(tool_id=tool_id, description=desc,
                        parameters=[ToolParam(**p) for p in params],
                        permissions=list(perms), risk_level="low")

    return [
        spec("filesystem.list", "List entries of a directory with entity ids.", []),
        spec("filesystem.stat", "Show file/dir attributes: size, mode, owner.", []),
        spec("filesystem.read", "Read file content slice by offset/limit.",
             [{"name": "offset", "type": "int", "description": "char offset", "required": False},
              {"name": "limit", "type": "int", "description": "max chars", "required": False}]),
        spec("process.list", "List processes: pid, name, user, state.", []),
        spec("process.inspect", "Inspect a process: exe, cwd, open files.", []),
        spec("network.sockets", "List sockets with owning process ids.", []),
        spec("network.interfaces", "List network interfaces and IPs.", []),
        spec("runtime.list", "List runtimes: name, version, path.", []),
        spec("service.list", "List services with owning process.", []),
    ]
