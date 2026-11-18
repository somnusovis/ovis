"""关系模型(方案 3.2 节):实体间的有向关系边。"""

from __future__ import annotations

from pydantic import BaseModel

# 常用关系名
LOCATED_IN = "located_in"
HAS_INTERFACE = "has_interface"
HAS_IP = "has_ip"
LISTENS_ON = "listens_on"
OWNS = "owns"
USES = "uses"


class Relation(BaseModel):
    """source --name--> target 的有向边。"""

    source: str  # Entity ID
    name: str  # 关系名,如 "located_in", "listens_on"
    target: str  # Entity ID
