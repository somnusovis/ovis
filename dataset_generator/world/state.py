"""合成世界(规范 3/11 节):隐藏的完整实体-关系图 + agent 可见的 KnownView。

- SyntheticWorld:情景生成器构造的"真实"机器世界,GroundTruth 直接在它上面计算答案;
- KnownView:agent 已经观察到的部分(bootstrap + 工具 Observation 逐步揭示),
  轨迹里的 state / next_state 就是 KnownView 的序列化。
  这与规范 1 节闭环一致:Observation -> WorldState Update。
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

from ldm.world.entity import Entity

from dataset_generator.schema import (
    CHILD_OF,
    CONTAINS,
    HAS_INTERFACE,
    HAS_IP,
    LISTENS_ON,
    LOCATED_IN,
    OPENS,
    PARENT_OF,
    RUNS,
    USES_RUNTIME,
)


def can_read_file(user: str, owner: str, mode: int) -> bool:
    if user == "root":
        return True
    if owner == user:
        return bool(mode & 0o400)
    return bool(mode & 0o004)


def can_enter_dir(user: str, owner: str, mode: int) -> bool:
    if user == "root":
        return True
    if owner == user:
        return (mode & 0o500) == 0o500
    return (mode & 0o005) == 0o005


class SyntheticWorld:
    """隐藏的完整世界:实体 + 关系(有向边,内部用三元组集合)。"""

    def __init__(self) -> None:
        self.entities: dict[str, Entity] = {}
        self.relations: set[tuple[str, str, str]] = set()
        self._path_index: dict[str, str] = {}  # path -> entity id (file/directory)

    # -- 构建 --------------------------------------------------------------
    def add(self, entity: Entity) -> Entity:
        if entity.id in self.entities:
            raise ValueError(f"duplicate entity id: {entity.id}")
        self.entities[entity.id] = entity
        path = entity.attributes.get("path")
        if entity.type in ("file", "directory") and isinstance(path, str):
            self._path_index[path] = entity.id
        return entity

    def link(self, source: str, relation: str, target: str) -> None:
        if source not in self.entities or target not in self.entities:
            raise ValueError(f"relation references unknown entity: {source} -{relation}-> {target}")
        self.relations.add((source, relation, target))

    # -- 查询 --------------------------------------------------------------
    def get(self, entity_id: str) -> Optional[Entity]:
        return self.entities.get(entity_id)

    def by_type(self, entity_type: str) -> list[Entity]:
        return [e for e in self.entities.values() if e.type == entity_type]

    def by_path(self, path: str) -> Optional[Entity]:
        eid = self._path_index.get(path)
        return self.entities.get(eid) if eid else None

    def from_entity(self, entity_id: str, relation: str | None = None) -> list[tuple[str, str, str]]:
        return [
            (s, r, t)
            for (s, r, t) in self.relations
            if s == entity_id and (relation is None or r == relation)
        ]

    def to_entity(self, entity_id: str, relation: str | None = None) -> list[tuple[str, str, str]]:
        return [
            (s, r, t)
            for (s, r, t) in self.relations
            if t == entity_id and (relation is None or r == relation)
        ]

    def children(self, dir_id: str) -> list[Entity]:
        """dir 的直接子项(contains 边)。"""
        out = []
        for (_s, _r, t) in self.from_entity(dir_id, CONTAINS):
            e = self.entities.get(t)
            if e is not None:
                out.append(e)
        return out

    def dir_of_path(self, path: str) -> Optional[Entity]:
        return self.by_path(path)

    def port_by_number(self, number: int) -> Optional[Entity]:
        for e in self.by_type("port"):
            if e.attributes.get("number") == number:
                return e
        return None

    def sockets_listening_on(self, port_number: int) -> list[Entity]:
        port = self.port_by_number(port_number)
        if port is None:
            return []
        return [self.entities[s] for (s, r, t) in self.to_entity(port.id, LISTENS_ON)
                if s in self.entities and self.entities[s].type == "socket"]

    def socket_owner(self, socket_id: str) -> Optional[Entity]:
        for (s, r, t) in self.to_entity(socket_id, OPENS):
            e = self.entities.get(s)
            if e is not None and e.type == "process":
                return e
        return None

    def process_ports(self, proc_id: str) -> list[int]:
        ports = []
        for (_s, _r, t) in self.from_entity(proc_id, LISTENS_ON):
            e = self.entities.get(t)
            if e is not None and e.type == "port":
                ports.append(int(e.attributes["number"]))
        return sorted(ports)

    def files_named(self, name: str) -> list[Entity]:
        return [e for e in self.by_type("file") if e.attributes.get("name") == name]

    def processes_named(self, name: str) -> list[Entity]:
        return [e for e in self.by_type("process") if e.attributes.get("name") == name]

    def runtimes_named(self, name: str) -> list[Entity]:
        return [e for e in self.by_type("runtime") if e.attributes.get("name") == name]

    def services_named(self, name: str) -> list[Entity]:
        return [e for e in self.by_type("service") if e.attributes.get("name") == name]

    def user_by_name(self, username: str) -> Optional[Entity]:
        for e in self.by_type("user"):
            if e.attributes.get("username") == username:
                return e
        return None

    def parent_dir_of(self, path: str) -> Optional[Entity]:
        if path == "/":
            return None
        parent_path = path.rstrip("/").rsplit("/", 1)[0] or "/"
        return self.by_path(parent_path)

    # -- 序列化 --------------------------------------------------------------
    def serialize_hidden(self) -> dict[str, Any]:
        """完整世界(含隐藏事实),仅用于 examples/example_episode.json。"""
        return {
            "entities": [e.model_dump() for e in sorted(self.entities.values(), key=lambda x: x.id)],
            "relations": sorted([s, r, t] for (s, r, t) in self.relations),
        }


class KnownView:
    """agent 可见状态:实体(属性子集)+ 关系,随 Observation 增长(只增不减)。"""

    def __init__(self) -> None:
        self.entities: dict[str, dict[str, Any]] = {}  # id -> {"id","type","attributes"}
        self.relations: set[tuple[str, str, str]] = set()

    # -- 揭示 --------------------------------------------------------------
    def reveal(self, entity: Entity, attrs: dict[str, Any] | None = None) -> bool:
        """揭示实体(或其属性子集)。返回是否引入了新信息。"""
        attrs = attrs if attrs is not None else dict(entity.attributes)
        cur = self.entities.get(entity.id)
        if cur is None:
            self.entities[entity.id] = {"id": entity.id, "type": entity.type, "attributes": dict(attrs)}
            return True
        merged = dict(cur["attributes"])
        changed = False
        for k, v in attrs.items():
            if k not in merged or merged[k] != v:
                merged[k] = v
                changed = True
        if changed:
            cur["attributes"] = merged
        return changed

    def reveal_relation(self, triple: tuple[str, str, str]) -> bool:
        if triple in self.relations:
            return False
        self.relations.add(triple)
        return True

    def has(self, entity_id: str) -> bool:
        return entity_id in self.entities

    def entity_ids(self) -> set[str]:
        return set(self.entities)

    # -- bootstrap(episode 初始可见状态) -----------------------------------
    @staticmethod
    def bootstrap(world: SyntheticWorld) -> "KnownView":
        view = KnownView()
        machine = next(iter(world.by_type("machine")), None)
        if machine is not None:
            view.reveal(machine)
        cwd = None
        if machine is not None:
            cwd = world.by_path(str(machine.attributes.get("cwd", "")))
        # 根目录与顶层目录(path/name,不含 mode/owner —— stat 才揭示)
        for d in world.by_type("directory"):
            path = str(d.attributes.get("path", ""))
            depth = path.rstrip("/").count("/")
            is_top = depth <= 1
            is_cwd_ancestor = cwd is not None and cwd.attributes.get("path", "").startswith(path) and path != "/"
            if is_top or is_cwd_ancestor:
                view.reveal(d, {"path": d.attributes.get("path"), "name": d.attributes.get("name")})
        # 顶层目录关系
        for d in [e for e in view.entities.values() if e["type"] == "directory"]:
            did = d["id"]
            parent = world.parent_dir_of(str(d["attributes"].get("path", "")))
            if parent is not None:
                view.reveal_relation((did, LOCATED_IN, parent.id))
                view.reveal_relation((parent.id, CONTAINS, did))
        # cwd 目录标记 + 运行时(仅名称,版本/路径需 runtime.list 揭示)
        if cwd is not None:
            view.reveal(cwd, {"cwd": True})
        for rt in world.by_type("runtime"):
            view.reveal(rt, {"name": rt.attributes.get("name")})
        return view

    # -- Observation -> 状态更新(规范 1 节闭环) -----------------------------
    def update_from_observation(self, obs_dict: dict[str, Any], world: SyntheticWorld) -> dict[str, Any]:
        """把一次 Observation 揭示的信息并入视图,返回增量(next_state)。"""
        if not obs_dict.get("success"):
            return {"added_entities": [], "added_relations": []}
        tool_id = obs_dict.get("tool_id")
        data = obs_dict.get("data") or {}

        reveal_plan: list[tuple[Entity, dict[str, Any] | None]] = []
        new_relations: list[tuple[str, str, str]] = []

        def reveal_full(eid: str) -> None:
            e = world.get(eid)
            if e is not None:
                reveal_plan.append((e, None))

        def reveal_subset(eid: str, attrs: dict[str, Any]) -> None:
            e = world.get(eid)
            if e is not None:
                reveal_plan.append((e, attrs))

        def link(source: str, relation: str, target: str) -> None:
            if source in world.entities and target in world.entities:
                new_relations.append((source, relation, target))

        if tool_id == "filesystem.list":
            dir_id = data.get("dir_entity_id")
            for entry in data.get("entries", []):
                eid = entry.get("entity_id")
                if not eid:
                    continue
                e = world.get(eid)
                if e is None:
                    continue
                reveal_subset(eid, {"path": e.attributes.get("path"), "name": e.attributes.get("name"),
                                    "size": e.attributes.get("size"), "type": e.type})
                if dir_id:
                    link(eid, LOCATED_IN, dir_id)
                    link(dir_id, CONTAINS, eid)
                if e.type == "directory":
                    link(eid, CHILD_OF, dir_id)
                    link(dir_id, PARENT_OF, eid)
        elif tool_id == "filesystem.stat":
            eid = data.get("entity_id")
            if eid and world.get(eid) is not None:
                e = world.get(eid)
                reveal_subset(eid, {"path": e.attributes.get("path"), "name": e.attributes.get("name"),
                                    "type": e.type, "size": e.attributes.get("size"),
                                    "mode": e.attributes.get("mode"), "owner": e.attributes.get("owner"),
                                    "modified": e.attributes.get("modified")})
        elif tool_id == "filesystem.read":
            eid = data.get("entity_id")
            if eid and world.get(eid) is not None:
                e = world.get(eid)
                reveal_subset(eid, {"path": e.attributes.get("path"), "name": e.attributes.get("name"),
                                    "type": e.type, "size": e.attributes.get("size"),
                                    "mode": e.attributes.get("mode"), "owner": e.attributes.get("owner")})
        elif tool_id == "process.list":
            machine = next(iter(world.by_type("machine")), None)
            for p in data.get("processes", []):
                eid = p.get("entity_id")
                if not eid:
                    continue
                reveal_subset(eid, {"pid": p.get("pid"), "name": p.get("name"),
                                    "user": p.get("user"), "state": p.get("state")})
                if machine is not None:
                    link(machine.id, RUNS, eid)
        elif tool_id == "process.inspect":
            eid = data.get("entity_id")
            reveal_full(eid)
            if eid:
                proc = world.get(eid)
                cwd_path = (proc.attributes.get("cwd") if proc else None)
                cwd_dir = world.by_path(str(cwd_path)) if cwd_path else None
                if cwd_dir is not None:
                    link(eid, LOCATED_IN, cwd_dir.id)
                    link(cwd_dir.id, CONTAINS, eid)
                    # 揭示 cwd 目录实体(后续 list(cwd) 的 target 必须在视图中)
                    reveal_subset(cwd_dir.id, {"path": cwd_dir.attributes.get("path"),
                                               "name": cwd_dir.attributes.get("name")})
                ppid = proc.attributes.get("ppid") if proc else None
                if ppid is not None:
                    for parent in world.by_type("process"):
                        if parent.attributes.get("pid") == ppid:
                            link(eid, CHILD_OF, parent.id)
                            link(parent.id, PARENT_OF, eid)
                            reveal_subset(parent.id, {"pid": ppid, "name": parent.attributes.get("name")})
                for f in data.get("open_files", []):
                    fid = f.get("entity_id")
                    if fid:
                        fe = world.get(fid)
                        if fe is not None:
                            reveal_subset(fid, {"path": fe.attributes.get("path"), "name": fe.attributes.get("name"),
                                                "size": fe.attributes.get("size")})
        elif tool_id == "network.sockets":
            for s in data.get("sockets", []):
                sid, pid_e, port_e = s.get("entity_id"), s.get("process_entity_id"), s.get("port_entity_id")
                if sid:
                    reveal_full(sid)
                if port_e:
                    reveal_full(port_e)
                if pid_e:
                    # 揭示进程子集:后续 process.inspect 的合法 target 必须已在视图中
                    pe = world.get(pid_e)
                    if pe is not None:
                        reveal_subset(pid_e, {"pid": pe.attributes.get("pid"), "name": pe.attributes.get("name"),
                                              "user": pe.attributes.get("user"), "state": pe.attributes.get("state")})
                if sid and port_e:
                    link(sid, LISTENS_ON, port_e)
                if pid_e and sid:
                    link(pid_e, OPENS, sid)
                if pid_e and port_e:
                    link(pid_e, LISTENS_ON, port_e)
                remote_ip = s.get("remote_ip_entity_id")
                if sid and remote_ip:
                    reveal_full(remote_ip)
                    link(sid, "connected_to", remote_ip)
        elif tool_id == "network.interfaces":
            machine = next(iter(world.by_type("machine")), None)
            for itf in data.get("interfaces", []):
                iid = itf.get("entity_id")
                if not iid:
                    continue
                reveal_full(iid)
                if machine is not None:
                    link(machine.id, HAS_INTERFACE, iid)
                for ip_item in itf.get("ip_addresses", []):
                    ipid = ip_item.get("entity_id") if isinstance(ip_item, dict) else None
                    if ipid:
                        reveal_full(ipid)
                        link(iid, HAS_IP, ipid)
        elif tool_id == "runtime.list":
            for r in data.get("runtimes", []):
                if r.get("entity_id"):
                    reveal_full(r["entity_id"])
        elif tool_id == "service.list":
            for sv in data.get("services", []):
                sid = sv.get("entity_id")
                if not sid:
                    continue
                reveal_subset(sid, {"name": sv.get("name"), "status": sv.get("status"),
                                    "description": sv.get("description")})
                pid_e = sv.get("process_entity_id")
                if pid_e:
                    link(sid, RUNS, pid_e)
                    pe = world.get(pid_e)
                    if pe is not None:
                        reveal_subset(pid_e, {"pid": pe.attributes.get("pid"), "name": pe.attributes.get("name")})
        # finish: 无状态更新;失败观察:无状态更新

        return self._apply(reveal_plan, new_relations)

    def _apply(
        self,
        reveal_plan: list[tuple[Entity, dict[str, Any] | None]],
        new_relations: list[tuple[str, str, str]],
    ) -> dict[str, Any]:
        added_entities: list[dict[str, Any]] = []
        for entity, attrs in reveal_plan:
            if self.reveal(entity, attrs):
                added_entities.append(dict(self.entities[entity.id]))
        added_relations: list[list[str]] = []
        for triple in new_relations:
            if self.reveal_relation(triple):
                added_relations.append(list(triple))
        # 去重(next_state 增量内不重复)
        seen: set[str] = set()
        uniq_entities = []
        for e in added_entities:
            if e["id"] not in seen:
                seen.add(e["id"])
                uniq_entities.append(e)
        uniq_relations = [list(t) for t in dict.fromkeys(map(tuple, added_relations))]
        return {"added_entities": uniq_entities, "added_relations": uniq_relations}

    # -- 序列化(轨迹 state 字段) -------------------------------------------
    def serialize(self) -> dict[str, Any]:
        return {
            "entities": [dict(e) for e in sorted(self.entities.values(), key=lambda x: x["id"])],
            "relations": sorted([s, r, t] for (s, r, t) in self.relations),
        }

    def copy(self) -> "KnownView":
        v = KnownView()
        v.entities = {eid: {"id": e["id"], "type": e["type"], "attributes": dict(e["attributes"])}
                      for eid, e in self.entities.items()}
        v.relations = set(self.relations)
        return v
