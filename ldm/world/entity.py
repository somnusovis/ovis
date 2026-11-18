"""实体模型(方案 3.2 节):Machine / User / File / Directory / Process / Port / Interface 等。

实体 ID 命名约定:"<type>:<标识>",如 "file:/home/user/project/config.yaml"、"proc:1234"。
"""

from __future__ import annotations

import os
from typing import Any, Optional

from pydantic import BaseModel, Field

ENTITY_TYPES = (
    "machine",
    "user",
    "file",
    "directory",
    "process",
    "socket",
    "port",
    "interface",
    "ip_address",
    "route",
    "service",
    # Digital Organism 软环境实体（由 soft_environment/adapters/entity_adapter.py 单向生成）。
    # 注：本常量在全仓库**没有任何代码读取**（纯文档性质），加类型零风险。
    # 也不在 StateManager._SYNC_MANAGED_TYPES 里 —— 因此 sync_world_state 不会误删它们。
    "food",
    "sandbox_process",
    "organism",
)


class Entity(BaseModel):
    """状态图中的一个实体节点。"""

    id: str  # 如 "file:/home/project/main.py"
    type: str  # "file", "process", ...
    attributes: dict[str, Any] = Field(default_factory=dict)


def make_file_id(path: str) -> str:
    return f"file:{os.path.abspath(path)}"


def make_dir_id(path: str) -> str:
    return f"dir:{os.path.abspath(path)}"


def make_proc_id(pid: int) -> str:
    return f"proc:{pid}"


def make_port_id(port: int, host: str = "0.0.0.0") -> str:
    return f"port:{host}:{port}"


def make_iface_id(name: str) -> str:
    return f"iface:{name}"


def make_ip_id(addr: str) -> str:
    return f"ip:{addr}"


MACHINE_ID = "machine:local"


def entity_from_world_state_files(cwd: str, files: list[str]) -> list[Entity]:
    """把 WorldState.files(相对名,目录带 "/" 后缀)转为实体列表。"""
    entities: list[Entity] = []
    for name in files:
        if name == "...(truncated)":
            continue
        abs_path = os.path.abspath(os.path.join(cwd, name.rstrip("/")))
        if name.endswith("/"):
            entities.append(Entity(id=make_dir_id(abs_path), type="directory", attributes={"name": name.rstrip("/"), "parent": cwd}))
        else:
            entities.append(Entity(id=make_file_id(abs_path), type="file", attributes={"name": name, "parent": cwd}))
    return entities


def entity_id_to_path(entity_id: str) -> Optional[str]:
    """从 "file:<abs path>" / "dir:<abs path>" 形式的 ID 中取回路径。"""
    for prefix in ("file:", "dir:"):
        if entity_id.startswith(prefix):
            return entity_id[len(prefix):]
    return None
