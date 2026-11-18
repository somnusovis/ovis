"""StateManager:世界状态的高层 API(方案 3.2 / 7 节)。

- sync_world_state:把 EnvironmentCollector 的 WorldState 转成实体/关系图并入库,
  自动计算 added/removed/modified 的 Diff 快照。
- apply_observation:工具执行结果回写状态图(如 list_dir 产生文件实体、
  network.sockets 产生端口实体与 listens_on 关系)。
- 查询接口:get_entity / find_entities / find_relations。
"""

from __future__ import annotations

import logging
import os
from typing import Any

from ldm.core.logging_utils import get_json_logger, log_json
from ldm.core.schemas.observation import Observation
from ldm.core.schemas.world_state import WorldState
from ldm.world import entity as ent
from ldm.world import relation as rel
from ldm.world.entity import Entity
from ldm.world.relation import Relation
from ldm.world.store import SqliteStateStore

logger = get_json_logger("ldm.world")

# sync 只托管这些类型,避免工具产生的实体(如 port)被误删
_SYNC_MANAGED_TYPES = ("machine", "file", "directory", "process", "interface", "ip_address")


class StateManager:
    """所有状态访问都通过本抽象层(方案 3.2 节)。"""

    def __init__(self, store: SqliteStateStore):
        self.store = store

    # -- 采集结果同步 ------------------------------------------------------
    def sync_world_state(self, ws: WorldState, record_snapshot: bool = True) -> dict[str, Any]:
        """把 WorldState 转为实体/关系并入库,返回 {"added","removed","modified"} Diff。"""
        new_entities: dict[str, Entity] = {}
        new_relations: set[tuple[str, str, str]] = set()

        sys_attrs = {
            "os": ws.system.os,
            "version": ws.system.version,
            "arch": ws.system.arch,
            "cpu_count": ws.hardware.cpu_count,
            "total_memory_gb": ws.hardware.total_memory_gb,
        }
        new_entities[ent.MACHINE_ID] = Entity(id=ent.MACHINE_ID, type="machine", attributes=sys_attrs)

        if ws.cwd:
            new_entities[ent.make_dir_id(ws.cwd)] = Entity(
                id=ent.make_dir_id(ws.cwd), type="directory", attributes={"name": os.path.basename(ws.cwd) or ws.cwd}
            )

        for e in ent.entity_from_world_state_files(ws.cwd, ws.files):
            new_entities[e.id] = e
            if e.type == "file":
                new_relations.add((e.id, rel.LOCATED_IN, ent.make_dir_id(ws.cwd)))

        for pid in ws.processes:
            new_entities[ent.make_proc_id(pid)] = Entity(id=ent.make_proc_id(pid), type="process", attributes={})

        for iface in ws.network.interfaces:
            new_entities[ent.make_iface_id(iface)] = Entity(id=ent.make_iface_id(iface), type="interface", attributes={"name": iface})
            new_relations.add((ent.MACHINE_ID, rel.HAS_INTERFACE, ent.make_iface_id(iface)))
        for addr in ws.network.ip_addresses:
            new_entities[ent.make_ip_id(addr)] = Entity(id=ent.make_ip_id(addr), type="ip_address", attributes={"address": addr})

        # Diff 计算
        managed = {e.id: e for e in self.store.all_entities() if e.type in _SYNC_MANAGED_TYPES}

        # WorldState 只提供骨架属性;观察回写的富属性(进程名、文件摘要等)按 key 合并保留,
        # incoming 同名覆盖,避免每轮同步清空 apply_observation 写入的信息
        for eid in set(new_entities) & set(managed):
            old_attrs = managed[eid].attributes
            if old_attrs:
                merged = {**old_attrs, **new_entities[eid].attributes}
                if merged != new_entities[eid].attributes:
                    new_entities[eid] = new_entities[eid].model_copy(update={"attributes": merged})

        added = sorted(set(new_entities) - set(managed))
        removed = sorted(set(managed) - set(new_entities))
        modified: list[dict[str, Any]] = []
        for eid in sorted(set(new_entities) & set(managed)):
            if new_entities[eid].attributes != managed[eid].attributes:
                modified.append({"id": eid, "old": managed[eid].attributes, "new": new_entities[eid].attributes})

        changes: dict[str, Any] = {"added": [{"id": i} for i in added], "removed": [{"id": i} for i in removed], "modified": modified}

        for entity in new_entities.values():
            self.store.upsert_entity(entity)
        for eid in removed:
            self.store.delete_entity(eid)
        for source, name, target in new_relations:
            self.store.add_relation(Relation(source=source, name=name, target=target))

        if record_snapshot and any([added, removed, modified]):
            self.store.insert_snapshot(changes, timestamp=ws.timestamp.isoformat())
        self.store.commit()
        return changes

    # -- 工具观察回写 ------------------------------------------------------
    def apply_observation(self, obs: Observation) -> dict[str, Any]:
        """按工具类型把 Observation 结果写回状态图,返回变更摘要。"""
        updater = _OBS_UPDATERS.get(obs.tool_id)
        if updater is None or not obs.success:
            return {}
        changes = updater(obs, self)
        if changes.get("added") or changes.get("modified") or changes.get("relations_added"):
            self.store.insert_snapshot(changes, timestamp=obs.timestamp.isoformat())
        self.store.commit()
        log_json(logger, {"event": "state_updated", "tool_id": obs.tool_id, **_compact(changes)})
        return changes

    # -- 查询接口 ----------------------------------------------------------
    def get_entity(self, entity_id: str) -> Entity | None:
        return self.store.get_entity(entity_id)

    def find_entities(
        self,
        type: str | None = None,
        id_prefix: str | None = None,
        attr_contains: dict[str, Any] | None = None,
    ) -> list[Entity]:
        return self.store.list_entities(type=type, id_prefix=id_prefix, attr_contains=attr_contains)

    def find_relations(
        self,
        source: str | None = None,
        target: str | None = None,
        name: str | None = None,
    ) -> list[Relation]:
        return self.store.find_relations(source=source, target=target, name=name)

    def upsert_entity(self, entity: Entity) -> None:
        self.store.upsert_entity(entity)
        self.store.commit()

    def close(self) -> None:
        self.store.close()


# -- 各工具的观察回写实现 ---------------------------------------------------

def _upsert_from_listing(obs: Observation, mgr: "StateManager") -> dict[str, Any]:
    data = obs.data or {}
    base_dir = data.get("path") or os.getcwd()
    added: list[str] = []
    for entry in data.get("entries", []):
        name = entry.get("name", "")
        abs_path = os.path.abspath(os.path.join(base_dir, name.rstrip("/")))
        if entry.get("type") == "dir":
            entity = Entity(id=ent.make_dir_id(abs_path), type="directory", attributes={"name": name.rstrip("/")})
        else:
            attrs: dict[str, Any] = {"name": name}
            if entry.get("size") is not None:
                attrs["size"] = entry["size"]
            entity = Entity(id=ent.make_file_id(abs_path), type="file", attributes=attrs)
        if mgr.get_entity(entity.id) is None:
            added.append(entity.id)
        mgr.upsert_entity(entity)
        mgr.store.add_relation(Relation(source=entity.id, name=rel.LOCATED_IN, target=ent.make_dir_id(base_dir)))
    relations_added = len(mgr.store.find_relations(name=rel.LOCATED_IN))
    return {"added": [{"id": i} for i in added], "modified": [], "relations_added": relations_added}


def _upsert_from_read(obs: Observation, mgr: "StateManager") -> dict[str, Any]:
    data = obs.data or {}
    path = data.get("path")
    if not path:
        return {}
    eid = ent.make_file_id(path)
    content = str(data.get("content", ""))
    attrs = {"content_preview": content[:256], "size": data.get("size", len(content))}
    existing = mgr.get_entity(eid)
    mgr.upsert_entity(Entity(id=eid, type="file", attributes={**(existing.attributes if existing else {}), **attrs}))
    return {"added": [], "modified": [{"id": eid, "attrs": attrs}], "relations_added": 0}


def _upsert_from_process_info(obs: Observation, mgr: "StateManager") -> dict[str, Any]:
    modified: list[dict[str, Any]] = []
    for proc in (obs.data or {}).get("processes", []):
        pid = proc.get("pid")
        if pid is None:
            continue
        eid = ent.make_proc_id(int(pid))
        attrs = {k: v for k, v in proc.items() if k != "pid" and v is not None}
        mgr.upsert_entity(Entity(id=eid, type="process", attributes=attrs))
        modified.append({"id": eid, "attrs": attrs})
    return {"added": [], "modified": modified, "relations_added": 0}


def _upsert_from_sockets(obs: Observation, mgr: "StateManager") -> dict[str, Any]:
    added: list[str] = []
    relations_added = 0
    for conn in (obs.data or {}).get("connections", []):
        port = conn.get("laddr_port")
        if port is None:
            continue
        host = conn.get("laddr_addr", "0.0.0.0")
        eid = ent.make_port_id(int(port), host)
        if mgr.get_entity(eid) is None:
            added.append(eid)
        mgr.upsert_entity(
            Entity(id=eid, type="port", attributes={"port": port, "status": conn.get("status", "")})
        )
        pid = conn.get("pid")
        if pid is not None:
            if mgr.store.add_relation(Relation(source=ent.make_proc_id(int(pid)), name=rel.LISTENS_ON, target=eid)):
                relations_added += 1
    return {"added": [{"id": i} for i in added], "modified": [], "relations_added": relations_added}


_OBS_UPDATERS = {
    "filesystem.list": _upsert_from_listing,
    "filesystem.read": _upsert_from_read,
    "process.inspect": _upsert_from_process_info,
    "network.sockets": _upsert_from_sockets,
}


def _compact(changes: dict[str, Any]) -> dict[str, Any]:
    return {
        "added": len(changes.get("added", [])),
        "modified": len(changes.get("modified", [])),
        "relations_added": changes.get("relations_added", 0),
    }
