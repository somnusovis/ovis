"""关系(规范 5 节):名称常量与工具函数。Relation 模型在 schema.py(复用层)。"""

from __future__ import annotations

from dataset_generator.schema import Relation

REL = {
    "located_in": "located_in",
    "contains": "contains",
    "owned_by": "owned_by",
    "child_of": "child_of",
    "parent_of": "parent_of",
    "runs": "runs",
    "opens": "opens",
    "listens_on": "listens_on",
    "connected_to": "connected_to",
    "uses_runtime": "uses_runtime",
    "installed_at": "installed_at",
    "belongs_to": "belongs_to",
    "has_interface": "has_interface",
    "has_ip": "has_ip",
}


def rel(source: str, relation: str, target: str) -> tuple[str, str, str]:
    """内部存储用的三元组。"""
    return (source, relation, target)


def to_json(triple: tuple[str, str, str]) -> list[str]:
    """序列化为规范 5 节的 [source, relation, target](state 内用紧凑数组)。"""
    return list(triple)


def as_relation(triple: tuple[str, str, str]) -> Relation:
    return Relation(source=triple[0], relation=triple[1], target=triple[2])
