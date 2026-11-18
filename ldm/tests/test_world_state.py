"""世界状态存储测试(方案 3.2/7 验收:实体建模、查询、快照 Diff、观察回写)。"""

import os

import pytest

from ldm.core.schemas.observation import Observation
from ldm.core.schemas.world_state import (
    HardwareState,
    NetworkState,
    SystemState,
    WorldState,
)
from ldm.world import entity as ent
from ldm.world import relation as rel
from ldm.world.manager import StateManager
from ldm.world.store import SqliteStateStore


@pytest.fixture()
def world_state(workspace) -> WorldState:
    return WorldState(
        system=SystemState(os="windows", version="10.0", arch="x86_64"),
        hardware=HardwareState(cpu_count=8, total_memory_gb=31.5),
        network=NetworkState(interfaces=["eth0"], ip_addresses=["192.168.1.10"]),
        cwd=str(workspace),
        files=["config.yaml", "data/"],
        processes=[1234, 2345],
    )


def test_sync_computes_added_diff(world_state):
    manager = StateManager(SqliteStateStore(":memory:"))
    changes = manager.sync_world_state(world_state)
    added_ids = {c["id"] for c in changes["added"]}
    assert ent.MACHINE_ID in added_ids
    assert ent.make_file_id(os.path.join(str(world_state.cwd), "config.yaml")) in added_ids
    assert changes["removed"] == []
    # 再次同步无变化
    changes2 = manager.sync_world_state(world_state)
    assert changes2["added"] == [] and changes2["modified"] == [] and changes2["removed"] == []


def test_find_entities_and_get(world_state):
    manager = StateManager(SqliteStateStore(":memory:"))
    manager.sync_world_state(world_state)
    files = manager.find_entities(type="file")
    assert any(e.attributes.get("name") == "config.yaml" for e in files)
    target = ent.make_file_id(os.path.join(str(world_state.cwd), "config.yaml"))
    assert manager.get_entity(target).type == "file"
    procs = manager.find_entities(type="process")
    assert {p.id for p in procs} == {"proc:1234", "proc:2345"}


def test_relations(world_state):
    manager = StateManager(SqliteStateStore(":memory:"))
    manager.sync_world_state(world_state)
    located = manager.find_relations(name=rel.LOCATED_IN)
    assert located, "文件应与所在目录建立 located_in 关系"
    ifaces = manager.find_relations(name=rel.HAS_INTERFACE)
    assert (ent.MACHINE_ID, rel.HAS_INTERFACE, "iface:eth0") in [(r.source, r.name, r.target) for r in ifaces]


def test_snapshot_records(world_state):
    store = SqliteStateStore(":memory:")
    manager = StateManager(store)
    manager.sync_world_state(world_state)
    snapshots = store.list_snapshots()
    assert snapshots and snapshots[0]["changes"]["added"]


def test_apply_observation_listing(world_state):
    manager = StateManager(SqliteStateStore(":memory:"))
    manager.sync_world_state(world_state)
    obs = Observation(
        tool_id="filesystem.list",
        success=True,
        data={"path": str(world_state.cwd), "entries": [{"name": "new_file.txt", "type": "file", "size": 10}]},
    )
    changes = manager.apply_observation(obs)
    new_id = ent.make_file_id(os.path.join(str(world_state.cwd), "new_file.txt"))
    assert new_id in [c["id"] for c in changes["added"]]
    assert manager.get_entity(new_id).attributes["size"] == 10


def test_apply_observation_sockets_creates_port_entities():
    manager = StateManager(SqliteStateStore(":memory:"))
    obs = Observation(
        tool_id="network.sockets",
        success=True,
        data={"connections": [{"laddr_addr": "0.0.0.0", "laddr_port": 8080, "status": "LISTEN", "pid": 1234}]},
    )
    manager.apply_observation(obs)
    port_entity = manager.get_entity(ent.make_port_id(8080, "0.0.0.0"))
    assert port_entity is not None and port_entity.type == "port"
    rels = manager.find_relations(source="proc:1234", name=rel.LISTENS_ON)
    assert rels, "应建立 proc → listens_on → port 关系(可回答哪个进程监听端口)"


def test_port_entities_survive_resync(world_state):
    """工具产生的 port 实体不应被 WorldState 同步清除。"""
    manager = StateManager(SqliteStateStore(":memory:"))
    manager.sync_world_state(world_state)
    manager.apply_observation(
        Observation(tool_id="network.sockets", success=True, data={"connections": [{"laddr_addr": "0.0.0.0", "laddr_port": 9999, "status": "LISTEN", "pid": 1}]})
    )
    manager.sync_world_state(world_state)
    assert manager.get_entity(ent.make_port_id(9999, "0.0.0.0")) is not None
