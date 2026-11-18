"""GroundTruthEngine(规范 12 节):直接从 SyntheticWorld 的事实与关系计算正确答案。

原则:Ground Truth 不猜答案 —— 全部通过世界查询得出:
- FIND_PORT_OWNER: port -> socket(listens_on) -> process(opens)
- FIND_PROCESS_PORT: process(pid) -> socket -> port
- FIND_FILE/READ_FILE/FIND_CONFIG: 目录树中按精确文件名定位
- FIND_PROCESS: 进程名 + 判别条件(user/cwd)唯一化
- INSPECT_RUNTIME / TRACE_PROCESS: runtime / service 关系查询

solve() 同时给出 expected_action_chain(参考动作链,含 finish)。
教师按链执行,但每一步的 target 都必须"已被先前的 Observation 揭示"——
凡与链不一致或断言失败,该 episode 整体废弃。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ldm.core.schemas.task import Task

from dataset_generator.world.state import KnownView, SyntheticWorld


class InfeasibleTask(Exception):
    """世界事实无法满足任务(该 episode 废弃重生成)。"""


@dataclass
class GroundTruth:
    goal: str
    answer: dict[str, Any]
    chain: list[dict[str, Any]] = field(default_factory=list)  # 含 note 的参考链(不进训练标签)

    def to_json(self) -> dict[str, Any]:
        return {"goal": self.goal, "answer": self.answer,
                "expected_action_chain": [{k: v for k, v in step.items() if k != "note"} for step in self.chain]}


def _call(tool_id: str, target_id: Optional[str], arguments: dict[str, Any] | None = None, note: str = "") -> dict[str, Any]:
    return {"action_type": "tool_call", "tool_id": tool_id, "target_id": target_id,
            "arguments": arguments or {}, "note": note}


_FINISH = {"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}, "note": "finish"}


def _bootstrap(world: SyntheticWorld) -> KnownView:
    return KnownView.bootstrap(world)


def _dir_id_by_path(world: SyntheticWorld, path: str) -> str:
    e = world.by_path(path)
    if e is None or e.type != "directory":
        raise InfeasibleTask(f"directory missing in world: {path}")
    return e.id


def _walk_list_steps(world: SyntheticWorld, boot: KnownView, path: str, note_prefix: str) -> list[dict[str, Any]]:
    """打开 path 前必须逐层 list 的目录链(与教师策略一致)。

    bootstrap 可见的目录不需要 list;不可见的祖先目录需要先 list 其父目录揭示。
    返回的 list 步骤不含对 path 本身的列出(由调用方决定是否列出 path 的内容)。
    """
    steps: list[dict[str, Any]] = []
    parts = [p for p in path.rstrip("/").split("/") if p]
    cur = "/"
    known = {str(e["attributes"].get("path")) for e in boot.entities.values() if e["type"] == "directory"}
    for part in parts:
        nxt = (cur.rstrip("/") + "/" + part) if cur != "/" else "/" + part
        if nxt not in known:
            parent_id = _dir_id_by_path(world, cur)
            # note 携带"被列目录"(cur)的路径,教师按 note 解析 target_id
            steps.append(_call("filesystem.list", parent_id, {}, f"{note_prefix}{cur}"))
        cur = nxt
    return steps


def _list_dir_step(world: SyntheticWorld, path: str, note: str) -> dict[str, Any]:
    return _call("filesystem.list", _dir_id_by_path(world, path), {}, note)


class GroundTruthEngine:
    """solve(task, world) -> GroundTruth(规范 12 节接口)。"""

    def solve(self, task: Task, world: SyntheticWorld) -> GroundTruth:
        handler = {
            "LIST_DIRECTORY": self._solve_list_directory,
            "FIND_FILE": self._solve_find_file,
            "READ_FILE": self._solve_read_file,
            "FIND_PROCESS": self._solve_find_process,
            "FIND_PORT_OWNER": self._solve_find_port_owner,
            "FIND_PROCESS_PORT": self._solve_find_process_port,
            "FIND_CONFIG": self._solve_find_config,
            "INSPECT_RUNTIME": self._solve_inspect_runtime,
            "TRACE_PROCESS": self._solve_trace_process,
        }.get(task.goal)
        if handler is None:
            raise InfeasibleTask(f"unknown goal: {task.goal}")
        return handler(task, world)

    # -- 查询原语 -------------------------------------------------------------
    def _file_in_dir(self, world: SyntheticWorld, filename: str, dir_path: str) -> Optional[Any]:
        for f in world.files_named(filename):
            parent = world.parent_dir_of(str(f.attributes.get("path", "")))
            if parent is not None and parent.attributes.get("path") == dir_path:
                return f
        return None

    def _files_named_unique(self, world: SyntheticWorld, filename: str) -> list[Any]:
        return world.files_named(filename)

    def _agent_user(self, world: SyntheticWorld) -> str:
        machine = next(iter(world.by_type("machine")))
        return str(machine.attributes.get("user", "root"))

    def _cwd(self, world: SyntheticWorld) -> str:
        machine = next(iter(world.by_type("machine")))
        return str(machine.attributes.get("cwd", "/"))

    def _proc_by_pid(self, world: SyntheticWorld, pid: int) -> Optional[Any]:
        for p in world.by_type("process"):
            if p.attributes.get("pid") == pid:
                return p
        return None

    def _proc_chain_steps(self, world: SyntheticWorld, proc_id: str, note: str) -> list[dict[str, Any]]:
        """定位一个进程实体:process.list -> process.inspect(target)。"""
        return [
            _call("process.list", None, {}, f"{note}discover"),
            _call("process.inspect", proc_id, {}, f"{note}inspect"),
        ]

    # -- LIST_DIRECTORY --------------------------------------------------------
    def _solve_list_directory(self, task: Task, world: SyntheticWorld) -> GroundTruth:
        """列出任务给定目录:逐层打开 -> list(目标目录) -> finish。"""
        path = str(task.parameters.get("directory", ""))
        boot = _bootstrap(world)
        target_id = _dir_id_by_path(world, path)
        chain: list[dict[str, Any]] = []
        chain += _walk_list_steps(world, boot, path, "walk:")
        chain.append(_list_dir_step(world, path, "list:answer"))
        chain.append(dict(_FINISH))
        return GroundTruth(goal=task.goal, answer={"target": target_id, "path": path}, chain=chain)

    # -- FIND_FILE / FIND_CONFIG ----------------------------------------------
    def _solve_find_file(self, task: Task, world: SyntheticWorld, config: bool = False) -> GroundTruth:
        params = task.parameters
        # Phase 10 §十二:suffix 变体(按后缀查找,无 filename)
        if params.get("filename") is None and params.get("suffix") is not None:
            return self._solve_find_file_by_suffix(task, world)
        filename = str(params.get("filename"))
        task_dir = str(params.get("directory", ""))
        boot = _bootstrap(world)
        target = self._file_in_dir(world, filename, task_dir)
        chain: list[dict[str, Any]] = []

        if target is not None:
            # 提示目录正确:逐层打开 -> list 提示目录 -> stat 目标 -> finish
            chain += _walk_list_steps(world, boot, task_dir, "walk:")
            chain.append(_list_dir_step(world, task_dir, "list:task_dir"))
            chain.append(_call("filesystem.stat", target.id, {}, "answer"))
            answer = {"target": target.id, "path": target.attributes.get("path")}
        else:
            # 提示目录失效(陈旧提示/超时目录/空目录/权限目录):按规范搜索顺序全盘搜索
            candidates = self._files_named_unique(world, filename)
            if len(candidates) != 1:
                raise InfeasibleTask(f"stale hint but {len(candidates)} candidates named {filename}")
            target = candidates[0]
            target_path = str(target.attributes.get("path"))
            target_dir_path = str(world.parent_dir_of(target_path).attributes.get("path"))
            search_dirs = self._search_order(world, task_dir)
            for d in search_dirs:
                chain.append(_list_dir_step(world, d, f"search:{d}"))
                if d == target_dir_path:
                    break
            else:
                raise InfeasibleTask("search order does not reach target dir")
            chain.append(_call("filesystem.stat", target.id, {}, "answer"))
            answer = {"target": target.id, "path": target_path}
        chain.append(dict(_FINISH))
        return GroundTruth(goal=task.goal, answer=answer, chain=chain)

    def _solve_find_config(self, task: Task, world: SyntheticWorld) -> GroundTruth:
        return self._solve_find_file(task, world, config=True)

    def _solve_find_file_by_suffix(self, task: Task, world: SyntheticWorld) -> GroundTruth:
        """Phase 10 §十二:目录内按后缀查找。答案 = 目录内该后缀文件(按名排序)的第一个。

        目录由任务给定且必然可达(计划保证);目录内同后缀文件集合仅由计划决定,
        因此 GT 与教师从同一次 list 结果得到完全一致的候选序列。
        """
        params = task.parameters
        suffix = str(params.get("suffix"))
        task_dir = str(params.get("directory", ""))
        boot = _bootstrap(world)
        d = world.by_path(task_dir)
        if d is None or d.type != "directory":
            raise InfeasibleTask(f"directory missing in world: {task_dir}")
        cands = [c for c in world.children(d.id)
                 if c.type == "file" and str(c.attributes.get("name", "")).endswith(suffix)]
        if not cands:
            raise InfeasibleTask(f"no file with suffix {suffix} in {task_dir}")
        cands = sorted(cands, key=lambda e: str(e.attributes.get("name")))
        chain: list[dict[str, Any]] = []
        chain += _walk_list_steps(world, boot, task_dir, "walk:")
        chain.append(_list_dir_step(world, task_dir, "list:task_dir"))
        # 候选按名序 stat(第一个为答案);最多 2 个,保证链长受控
        for i, c in enumerate(cands[:2]):
            chain.append(_call("filesystem.stat", c.id, {}, "answer" if i == 0 else "answer_extra"))
        chain.append(dict(_FINISH))
        return GroundTruth(goal=task.goal,
                           answer={"target": cands[0].id, "path": cands[0].attributes.get("path"),
                                   "targets": [c.id for c in cands], "suffix": suffix},
                           chain=chain)

    def _search_order(self, world: SyntheticWorld, first_dir: str) -> list[str]:
        """规范搜索顺序(教师策略与 GT 共用):提示目录 -> cwd -> 备份目录 -> 应用根 -> 数据目录。

        固定偏好列表而非全盘遍历:保证搜索链长度可控(<=5 次列表)。
        """
        order: list[str] = []
        if first_dir:
            order.append(first_dir)
        cwd = self._cwd(world)
        if cwd and cwd != "/" and cwd not in order:
            order.append(cwd)
        backup = self._backup_dir(world)
        if backup not in order:
            order.append(backup)
        root = world.by_path("/")
        top_paths = sorted(str(c.attributes.get("path")) for c in world.children(root.id))
        app_root = next((p for p in ("/app", "/apps") if p in top_paths), None)
        data_dir = next((p for p in ("/data", "/store") if p in top_paths), None)
        for p in (app_root, data_dir):
            if p and p not in order:
                order.append(p)
        return order

    # -- READ_FILE --------------------------------------------------------------
    def _solve_read_file(self, task: Task, world: SyntheticWorld) -> GroundTruth:
        params = task.parameters
        filename = str(params.get("filename"))
        task_dir = str(params.get("directory", ""))
        boot = _bootstrap(world)
        target = self._file_in_dir(world, filename, task_dir)
        chain: list[dict[str, Any]] = []

        if target is None:
            # 目录提示失效:先搜索到唯一文件,再读取
            candidates = self._files_named_unique(world, filename)
            if len(candidates) != 1:
                raise InfeasibleTask(f"stale hint but {len(candidates)} candidates named {filename}")
            target = candidates[0]
            target_dir_path = str(world.parent_dir_of(str(target.attributes.get("path"))).attributes.get("path"))
            for d in self._search_order(world, task_dir):
                chain.append(_list_dir_step(world, d, f"search:{d}"))
                if d == target_dir_path:
                    break
            else:
                raise InfeasibleTask("search order does not reach target dir")
            chain.append(_call("filesystem.read", target.id, {"offset": 0, "limit": 4096}, "answer"))
            answer = {"target": target.id, "path": target.attributes.get("path")}
            chain.append(dict(_FINISH))
            return GroundTruth(goal=task.goal, answer=answer, chain=chain)

        # 目标文件在提示目录:确认可读性;不可读则定位可读镜像
        from dataset_generator.world.state import can_read_file
        readable = can_read_file(self._agent_user(world), str(target.attributes.get("owner")),
                                 int(target.attributes.get("mode", 0o644)))
        if readable:
            chain += _walk_list_steps(world, boot, task_dir, "walk:")
            chain.append(_list_dir_step(world, task_dir, "list:task_dir"))
            size = int(target.attributes.get("size", 0))
            offset = 0
            limit = 4096
            first = True
            while offset < size:
                chain.append(_call("filesystem.read", target.id, {"offset": offset, "limit": limit},
                                   "answer" if first else "answer_continue"))
                first = False
                offset += limit
            answer = {"target": target.id, "path": target.attributes.get("path")}
        else:
            # 目标不可读:stat 确认 -> 在备份目录找同名可读副本
            mirror = self._file_in_dir(world, filename, self._backup_dir(world))
            if mirror is None or not can_read_file(self._agent_user(world), str(mirror.attributes.get("owner")),
                                                   int(mirror.attributes.get("mode", 0o644))):
                raise InfeasibleTask("unreadable target without readable mirror")
            chain += _walk_list_steps(world, boot, task_dir, "walk:")
            chain.append(_list_dir_step(world, task_dir, "list:task_dir"))
            chain.append(_call("filesystem.stat", target.id, {}, "check_perm"))
            chain.append(_list_dir_step(world, self._backup_dir(world), f"search:{self._backup_dir(world)}"))
            chain.append(_call("filesystem.read", mirror.id, {"offset": 0, "limit": 4096}, "answer"))
            answer = {"target": mirror.id, "path": mirror.attributes.get("path"), "primary": target.id}
        chain.append(dict(_FINISH))
        return GroundTruth(goal=task.goal, answer=answer, chain=chain)

    def _backup_dir(self, world: SyntheticWorld) -> str:
        machine = next(iter(world.by_type("machine")))
        hostname = machine.attributes.get("hostname", "")
        # 备份目录 = 根目录下名字含 backup 的顶层目录(宇宙定义保证唯一)
        root = world.by_path("/")
        for child in world.children(root.id):
            p = str(child.attributes.get("path", "")).lower()
            if "backup" in p:
                return p
        raise InfeasibleTask("no backup dir in world")

    # -- FIND_PROCESS -----------------------------------------------------------
    def _solve_find_process(self, task: Task, world: SyntheticWorld) -> GroundTruth:
        params = task.parameters
        name = str(params.get("name"))
        chain: list[dict[str, Any]] = []

        if params.get("pid_hint") is not None:
            stale = self._proc_by_pid(world, int(params["pid_hint"]))
            if stale is not None:
                raise InfeasibleTask("pid_hint actually exists; stale-pid scenario broken")
        candidates = sorted(world.processes_named(name), key=lambda e: int(e.attributes["pid"]))
        if not candidates:
            raise InfeasibleTask(f"no process named {name}")

        discriminator = params.get("user")
        cwd_filter = params.get("cwd")
        target: Optional[Any] = None
        if discriminator is not None:
            matching = [p for p in candidates if p.attributes.get("user") == discriminator]
            if len(matching) != 1:
                raise InfeasibleTask(f"user discriminator matches {len(matching)} procs")
            target = matching[0]
        elif cwd_filter is not None:
            matching = [p for p in candidates if p.attributes.get("cwd") == cwd_filter]
            if len(matching) != 1:
                raise InfeasibleTask(f"cwd discriminator matches {len(matching)} procs")
            target = matching[0]
        else:
            if len(candidates) != 1:
                raise InfeasibleTask(f"no discriminator and {len(candidates)} procs named {name}")
            target = candidates[0]

        if params.get("pid_hint") is not None:
            chain.append(_call("process.inspect", f"proc:{params['pid_hint']}", {}, "stale_hint"))
        chain.append(_call("process.list", None, {}, "discover"))
        if cwd_filter is not None:
            # cwd 判别:按 PID 序逐个 inspect,直到匹配(含死端尝试)
            for p in candidates:
                chain.append(_call("process.inspect", p.id, {}, "dead_end" if p.id != target.id else "answer"))
                if p.id == target.id:
                    break
        else:
            chain.append(_call("process.inspect", target.id, {}, "answer"))
        chain.append(dict(_FINISH))
        return GroundTruth(goal=task.goal, answer={"target": target.id, "pid": target.attributes.get("pid")}, chain=chain)

    # -- FIND_PORT_OWNER ----------------------------------------------------------
    def _solve_find_port_owner(self, task: Task, world: SyntheticWorld) -> GroundTruth:
        port_number = int(task.parameters.get("port"))
        port = world.port_by_number(port_number)
        if port is None:
            raise InfeasibleTask(f"port {port_number} not present")
        socks = world.sockets_listening_on(port_number)
        if len(socks) != 1:
            raise InfeasibleTask(f"port {port_number} has {len(socks)} listening sockets")
        owner = world.socket_owner(socks[0].id)
        if owner is None:
            raise InfeasibleTask("listening socket without owner")
        chain = [
            _call("network.sockets", None, {}, "discover"),
            _call("process.inspect", owner.id, {}, "answer"),
            dict(_FINISH),
        ]
        return GroundTruth(goal=task.goal, answer={"target": owner.id, "pid": owner.attributes.get("pid"),
                                                   "port": port_number}, chain=chain)

    # -- FIND_PROCESS_PORT --------------------------------------------------------
    def _solve_find_process_port(self, task: Task, world: SyntheticWorld) -> GroundTruth:
        pid = int(task.parameters.get("pid"))
        proc = self._proc_by_pid(world, pid)
        if proc is None:
            raise InfeasibleTask(f"pid {pid} not present")
        ports = world.process_ports(proc.id)
        if len(ports) != 1:
            raise InfeasibleTask(f"pid {pid} listens on {len(ports)} ports")
        port = world.port_by_number(ports[0])
        chain = [
            _call("process.list", None, {}, "discover"),
            _call("process.inspect", proc.id, {}, "confirm"),
            _call("network.sockets", None, {}, "answer"),
            dict(_FINISH),
        ]
        return GroundTruth(goal=task.goal, answer={"target": port.id, "port": ports[0],
                                                   "process_entity_id": proc.id}, chain=chain)

    # -- INSPECT_RUNTIME ------------------------------------------------------------
    def _solve_inspect_runtime(self, task: Task, world: SyntheticWorld) -> GroundTruth:
        name = str(task.parameters.get("name"))
        version = task.parameters.get("version")
        runtimes = sorted(world.runtimes_named(name), key=lambda e: e.id)
        if version is not None:
            runtimes = [r for r in runtimes if r.attributes.get("version") == version]
        if len(runtimes) != 1:
            raise InfeasibleTask(f"{len(runtimes)} runtimes match {name}/{version}")
        target = runtimes[0]
        chain = [_call("runtime.list", None, {}, "answer"), dict(_FINISH)]
        return GroundTruth(goal=task.goal, answer={"target": target.id, "version": target.attributes.get("version"),
                                                   "path": target.attributes.get("path")}, chain=chain)

    # -- TRACE_PROCESS ------------------------------------------------------------
    def _solve_trace_process(self, task: Task, world: SyntheticWorld) -> GroundTruth:
        svc_name = str(task.parameters.get("service"))
        svcs = world.services_named(svc_name)
        if len(svcs) != 1:
            raise InfeasibleTask(f"{len(svcs)} services named {svc_name}")
        svc = svcs[0]
        proc_id = None
        for (_s, _r, t) in world.from_entity(svc.id, "runs"):
            proc_id = t
        if proc_id is None:
            raise InfeasibleTask("service has no process")
        proc = world.get(proc_id)
        cwd_path = str(proc.attributes.get("cwd"))
        open_files = list(proc.attributes.get("open_files", []))
        cwd_dir = world.by_path(cwd_path)
        if cwd_dir is None:
            raise InfeasibleTask("process cwd dir missing")
        boot = _bootstrap(world)
        chain = [
            _call("service.list", None, {}, "discover"),
            _call("process.inspect", proc_id, {}, "confirm"),
        ]
        answer: dict[str, Any] = {"target": proc_id, "service": svc.id, "cwd": cwd_path}
        if open_files:
            # 深追踪:列出 cwd,并 stat 一个打开的文件
            chain.append(_list_dir_step(world, cwd_path, "trace_cwd"))
            open_in_cwd = [fid for fid in open_files
                           if world.get(fid) is not None
                           and str(world.get(fid).attributes.get("path", "")).startswith(cwd_path)]
            if open_in_cwd:
                chain.append(_call("filesystem.stat", open_in_cwd[0], {}, "answer_file"))
                answer["open_file"] = world.get(open_in_cwd[0]).attributes.get("path")
                if task.parameters.get("include_file_content"):
                    chain.append(_call("filesystem.read", open_in_cwd[0], {"offset": 0, "limit": 4096},
                                       "answer_file_content"))
        else:
            chain.append(_list_dir_step(world, cwd_path, "trace_cwd"))
        chain.append(dict(_FINISH))
        return GroundTruth(goal=task.goal, answer=answer, chain=chain)
