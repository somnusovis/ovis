"""关系泛化与参数探针(Phase 9 §11/§13)。

§11:手工构造极小的 Synthetic World 数据集格式上下文,任务 FIND_PORT_OWNER,
正确答案必须经 port→socket→process 关系链得到;PID/ID/世界在 A-D 间各不相同。
§13:构造同文件不同读取进度的上下文,验证 offset 随历史(续读)变化、
pid 随 target 实体变化,而非固定 {offset:0, limit:4096}。
"""

from __future__ import annotations

from typing import Any


def _entity(eid: str, etype: str, **attrs: Any) -> dict[str, Any]:
    return {"id": eid, "type": etype, "attributes": attrs}


def port_owner_world(
    port_number: int,
    procs: list[tuple[int, str]],  # (pid, name)
    owner_pid: int,
    proc_ids: dict[int, str] | None = None,
    history: list[dict] | None = None,
) -> dict[str, Any]:
    """构造 FIND_PORT_OWNER 的 post-sockets 已揭示状态(数据集格式)。

    真实干扰模式:每个进程都有自己的监听端口与 socket(与正式数据一致,
    目标端口只有一个 listener),只有属主进程经 listens_on 连到任务端口;
    实体 id 默认与 pid 无关(同正式数据:proc:<随机数>),迫使模型经
    "任务端口 → socket → 进程"的关系值绑定定位属主。
    """
    proc_ids = proc_ids or {}
    entities = [_entity("machine:9", "machine", hostname="probe-host", user="root", cwd="/")]
    relations: list[list[str]] = []
    for pid, name in procs:
        eid = proc_ids.get(pid, f"proc:{pid * 7 + 13}")
        entities.append(_entity(eid, "process", pid=pid, name=name, user="svc", state="running"))
        own_port = port_number if pid == owner_pid else 10000 + pid
        port_id = f"port:{own_port}"
        entities.append(_entity(port_id, "port", number=own_port, protocol="tcp", state="listen"))
        sock_id = f"sock:{pid * 3 + 1}"
        entities.append(_entity(sock_id, "socket", local_port=own_port, protocol="tcp", state="listen"))
        relations.append([eid, "opens", sock_id])
        relations.append([sock_id, "listens_on", port_id])
        relations.append([eid, "listens_on", port_id])
    return {
        "task": {"goal": "FIND_PORT_OWNER", "parameters": {"port": port_number}},
        "state": {"entities": entities, "relations": relations},
        "tools": ["filesystem.list", "filesystem.stat", "filesystem.read", "process.list",
                  "process.inspect", "network.sockets", "network.interfaces", "runtime.list", "service.list"],
        "history": history if history is not None else [
            {"step": 0, "action": {"action_type": "tool_call", "tool_id": "network.sockets",
                                   "target_id": None, "arguments": {}},
             "observation": {"tool_id": "network.sockets", "success": True, "error_type": None}},
        ],
        "_meta": {"episode_id": "probe", "step": 1, "difficulty": "probe", "train_role": "target_selection",
                  "task_goal": "FIND_PORT_OWNER"},
    }


def probe_worlds() -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    """§11 世界 A-D → (context, expected_decision)。"""
    worlds: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}

    # A:python PID 100,8080 → 100(id 与 pid 错开)
    ctx = port_owner_world(8080, [(100, "python")], owner_pid=100, proc_ids={100: "proc:7731"})
    worlds["A_single_python"] = (ctx, {"action_type": "tool_call", "tool_id": "process.inspect",
                                       "target_id": "proc:7731", "arguments": {}})

    # B:python PID 932,8080 → 932(不同 PID / 不同 ID / 不同世界)
    ctx = port_owner_world(8080, [(932, "python")], owner_pid=932, proc_ids={932: "proc:1102"})
    worlds["B_new_pid"] = (ctx, {"action_type": "tool_call", "tool_id": "process.inspect",
                                 "target_id": "proc:1102", "arguments": {}})

    # C:node PID 51(8000→51)与 python PID 952(8080→952)
    ctx = port_owner_world(8080, [(51, "node"), (952, "python")], owner_pid=952,
                           proc_ids={51: "proc:2011", 952: "proc:2088"})
    worlds["C_two_procs"] = (ctx, {"action_type": "tool_call", "tool_id": "process.inspect",
                                   "target_id": "proc:2088", "arguments": {}})

    # D:三个同名 python(PID 100/101/102),8080 → 102(同名干扰)
    ctx = port_owner_world(8080, [(100, "python"), (101, "python"), (102, "python")], owner_pid=102,
                           proc_ids={100: "proc:3012", 101: "proc:3145", 102: "proc:3298"})
    worlds["D_same_name"] = (ctx, {"action_type": "tool_call", "tool_id": "process.inspect",
                                   "target_id": "proc:3298", "arguments": {}})
    return worlds


def read_offset_contexts() -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    """§13:同文件、不同读取进度的两个上下文 → (context, expected_arguments)。"""
    common_entities = [
        _entity("machine:5", "machine", hostname="probe-host-2", user="root", cwd="/srv"),
        _entity("dir:41", "directory", path="/", name="/"),
        _entity("dir:42", "directory", path="/srv", name="srv"),
        _entity("dir:43", "directory", path="/srv/app", name="app"),
        _entity("file:44", "file", path="/srv/app/big.log", name="big.log", size=9000,
                mode=420, owner="root"),
    ]
    relations = [
        ["dir:41", "contains", "dir:42"], ["dir:42", "located_in", "dir:41"],
        ["dir:42", "contains", "dir:43"], ["dir:43", "located_in", "dir:42"],
        ["dir:43", "contains", "file:44"], ["file:44", "located_in", "dir:43"],
    ]

    def base(history: list[dict]) -> dict[str, Any]:
        return {
            "task": {"goal": "READ_FILE", "parameters": {"filename": "big.log", "directory": "/srv/app"}},
            "state": {"entities": common_entities, "relations": relations},
            "tools": ["filesystem.list", "filesystem.stat", "filesystem.read", "process.list",
                      "process.inspect", "network.sockets", "network.interfaces", "runtime.list", "service.list"],
            "history": history,
            "_meta": {"episode_id": "probe-args", "step": len(history), "difficulty": "probe",
                      "train_role": "arguments", "task_goal": "READ_FILE"},
        }

    def _list_step(step: int) -> dict:
        return {"step": step, "action": {"action_type": "tool_call", "tool_id": "filesystem.list",
                                         "target_id": "dir:43", "arguments": {}},
                "observation": {"tool_id": "filesystem.list", "success": True, "error_type": None}}

    first_read = base([_list_step(0)])
    second_read = base([
        _list_step(0),
        {"step": 1, "action": {"action_type": "tool_call", "tool_id": "filesystem.read",
                               "target_id": "file:44", "arguments": {"offset": 0, "limit": 4096}},
         "observation": {"tool_id": "filesystem.read", "success": True, "error_type": None}},
    ])
    return {
        "first_read_expect_offset_0": (first_read, {"offset": 0, "limit": 4096}),
        "second_read_expect_offset_4096": (second_read, {"offset": 4096, "limit": 4096}),
    }
