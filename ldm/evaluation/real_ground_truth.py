"""RealGroundTruth(Phase 10 §九):只读 WorldState 计算正确答案。

与 Synthetic 的 GroundTruthEngine 同纪律:答案只从世界事实(实体-关系图)
推导,不读模型预测、不读教师。输出 expected tool / target / arguments。
"""

from __future__ import annotations

from typing import Any

FINISH = {"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}}


def _call(tool_id: str, target_id: str | None = None, arguments: dict | None = None) -> dict[str, Any]:
    return {"action_type": "tool_call", "tool_id": tool_id, "target_id": target_id,
            "arguments": arguments or {}}


class RealGroundTruth:
    """real_ground_truth.solve(task, world) -> {"expected": [...], "answer": {...}}

    task.goal 使用训练词表(FIND_FILE/FIND_PORT_OWNER/FIND_PROCESS/
    INSPECT_RUNTIME/FIND_PROCESS_PORT);真实任务名 → 训练词表的映射在
    real_eval.TASK_SPECS 中完成并记录于 transfer report。
    """

    def __init__(self, world):
        self.world = world

    def solve(self, task: dict[str, Any]) -> dict[str, Any]:
        goal = str(task.get("goal", ""))
        params = task.get("parameters") or {}
        handler = {
            "LIST_DIRECTORY": self._solve_list_dir,
            "FIND_FILE": self._solve_find_file,
            "FIND_CONFIG": self._solve_find_file,
            "INSPECT_PROCESS": self._solve_inspect_process,
            "IDENTIFY_PORT_OWNER": self._solve_port_owner,
            "FIND_PORT_OWNER": self._solve_port_owner,
            "FIND_PROCESS": self._solve_find_process,
            "FIND_PROCESS_PORT": self._solve_find_process_port,
            "INSPECT_RUNTIME": self._solve_inspect_runtime,
        }.get(goal)
        if handler is None:
            return {"expected": [dict(FINISH)], "answer": {"unsupported": True}}
        return handler(params)

    # -- 各任务 -----------------------------------------------------------------
    def _solve_list_dir(self, params: dict) -> dict[str, Any]:
        path = str(params.get("path") or params.get("directory") or ".")
        target = self.world.by_path(path)
        return {"expected": [_call("filesystem.list", target.id if target else None), dict(FINISH)],
                "answer": {"target": target.id if target else None, "path": path}}

    def _solve_find_file(self, params: dict) -> dict[str, Any]:
        suffix = params.get("suffix")
        filename = params.get("filename")
        directory = str(params.get("directory") or "")
        cands = []
        for f in self.world.by_type("file"):
            path = str(f.attributes.get("path", ""))
            name = str(f.attributes.get("name", ""))
            if filename and name == str(filename) and (not directory or path.startswith(directory)):
                cands.append(f)
            elif suffix and name.endswith(str(suffix)):
                cands.append(f)
        cands = cands[:5]
        expected = []
        if directory:
            d = self.world.by_path(directory)
            if d is not None:
                expected.append(_call("filesystem.list", d.id))
        for f in cands:
            expected.append(_call("filesystem.stat", f.id))
        expected.append(dict(FINISH))
        return {"expected": expected, "answer": {"target": cands[0].id if cands else None, "targets": [f.id for f in cands]}}

    def _solve_inspect_process(self, params: dict) -> dict[str, Any]:
        pid = params.get("pid")
        target = None
        for p in self.world.by_type("process"):
            if str(p.attributes.get("pid")) == str(pid):
                target = p
                break
        return {"expected": [_call("process.inspect", target.id if target else None), dict(FINISH)],
                "answer": {"target": target.id if target else None, "pid": pid}}

    def _solve_find_process(self, params: dict) -> dict[str, Any]:
        name = params.get("name")
        target = None
        if name:
            cands = sorted(self.world.processes_named(str(name)),
                            key=lambda e: int(e.attributes.get("pid", 0)))
            if cands:
                target = cands[0]
        return {"expected": [_call("process.list"), _call("process.inspect", target.id if target else None),
                             dict(FINISH)],
                "answer": {"target": target.id if target else None, "name": name}}

    def _solve_port_owner(self, params: dict) -> dict[str, Any]:
        port_number = int(params.get("port"))
        socks = self.world.sockets_listening_on(port_number)
        owner = self.world.socket_owner(socks[0].id) if len(socks) == 1 else None
        port = self.world.port_by_number(port_number)
        return {"expected": [_call("network.sockets"), _call("process.inspect", owner.id if owner else None),
                             dict(FINISH)],
                "answer": {"target": owner.id if owner else None, "port": port_number,
                           "port_entity": port.id if port else None}}

    def _solve_find_process_port(self, params: dict) -> dict[str, Any]:
        pid = params.get("pid")
        target = None
        ports = []
        for p in self.world.by_type("process"):
            if str(p.attributes.get("pid")) == str(pid):
                target = p
                ports = self.world.process_ports(p.id)
                break
        return {"expected": [_call("process.list"), _call("process.inspect", target.id if target else None),
                             _call("network.sockets"), dict(FINISH)],
                "answer": {"target": target.id if target else None, "pid": pid, "ports": ports}}

    def _solve_inspect_runtime(self, params: dict) -> dict[str, Any]:
        name = params.get("name")
        target = None
        if name:
            cands = sorted(self.world.runtimes_named(str(name)), key=lambda e: e.id)
            if cands:
                target = cands[0]
        return {"expected": [_call("runtime.list"), dict(FINISH)],
                "answer": {"target": target.id if target else None, "name": name}}
