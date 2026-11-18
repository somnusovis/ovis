"""实体构造(规范 4 节):ID 分配器 + 各类型实体工厂。

ID 规则:"<prefix>:<n>"(如 file:102、dir:10、proc:100、port:8080)。
- 同一 episode 内唯一(分配器保证);
- episode 内稳定(分配后不变);
- 分配起点带随机偏移(train/valid/test 使用不同区间),防止模型记忆 ID 模板。
port 实体直接用端口号作 ID(port:8080),由 ScenarioGenerator 保证端口不重复。
"""

from __future__ import annotations

import random
from typing import Any, Optional

from ldm.world.entity import Entity

from dataset_generator.schema import ID_PREFIX


class IdAllocator:
    """按类型分配递增 ID,起点随机。machine 固定为 machine:1。"""

    def __init__(self, rng: random.Random, base_range: tuple[int, int] = (100, 9000)):
        self._next: dict[str, int] = {}
        self._base = rng.randint(*base_range)

    def alloc(self, entity_type: str, number: Optional[int] = None) -> str:
        prefix = ID_PREFIX[entity_type]
        if number is None:
            n = self._next.get(prefix, self._base) 
            self._next[prefix] = n + 1
            number = n
        return f"{prefix}:{number}"

    def peek_next(self, entity_type: str) -> int:
        return self._next.get(ID_PREFIX[entity_type], self._base)


def make_machine(allocator: IdAllocator, attrs: dict[str, Any]) -> Entity:
    return Entity(id=allocator.alloc("machine", number=1), type="machine", attributes=attrs)


def make_directory(allocator: IdAllocator, path: str, attrs: dict[str, Any] | None = None) -> Entity:
    a = {"path": path, "name": path.rstrip("/").rsplit("/", 1)[-1] or "/"}
    a.update(attrs or {})
    return Entity(id=allocator.alloc("directory"), type="directory", attributes=a)


def make_file(allocator: IdAllocator, path: str, attrs: dict[str, Any] | None = None) -> Entity:
    a = {"path": path, "name": path.rstrip("/").rsplit("/", 1)[-1]}
    a.update(attrs or {})
    return Entity(id=allocator.alloc("file"), type="file", attributes=a)


def make_process(allocator: IdAllocator, attrs: dict[str, Any]) -> Entity:
    return Entity(id=allocator.alloc("process"), type="process", attributes=attrs)


def make_socket(allocator: IdAllocator, attrs: dict[str, Any]) -> Entity:
    return Entity(id=allocator.alloc("socket"), type="socket", attributes=attrs)


def make_port(allocator: IdAllocator, number: int, protocol: str = "tcp") -> Entity:
    return Entity(
        id=allocator.alloc("port", number=number),
        type="port",
        attributes={"number": number, "protocol": protocol, "state": "listen"},
    )


def make_user(allocator: IdAllocator, attrs: dict[str, Any]) -> Entity:
    return Entity(id=allocator.alloc("user"), type="user", attributes=attrs)


def make_group(allocator: IdAllocator, attrs: dict[str, Any]) -> Entity:
    return Entity(id=allocator.alloc("group"), type="group", attributes=attrs)


def make_interface(allocator: IdAllocator, attrs: dict[str, Any]) -> Entity:
    return Entity(id=allocator.alloc("network_interface"), type="network_interface", attributes=attrs)


def make_ip(allocator: IdAllocator, address: str, family: str = "inet") -> Entity:
    return Entity(
        id=allocator.alloc("ip_address"),
        type="ip_address",
        attributes={"address": address, "family": family},
    )


def make_runtime(allocator: IdAllocator, attrs: dict[str, Any]) -> Entity:
    return Entity(id=allocator.alloc("runtime"), type="runtime", attributes=attrs)


def make_service(allocator: IdAllocator, attrs: dict[str, Any]) -> Entity:
    return Entity(id=allocator.alloc("service"), type="service", attributes=attrs)


def make_package(allocator: IdAllocator, attrs: dict[str, Any]) -> Entity:
    return Entity(id=allocator.alloc("package"), type="package", attributes=attrs)
