"""SQLite 存储层(方案 7 节):entities / relations / snapshots 三张表。

表结构:
- entities(id TEXT PRIMARY KEY, type TEXT, data TEXT)  -- data 为 Pydantic 序列化 JSON
- relations(src TEXT, name TEXT, dst TEXT)
- snapshots(id INTEGER PRIMARY KEY, timestamp TEXT, changes TEXT)
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Optional

from ldm.world.entity import Entity
from ldm.world.relation import Relation

_SCHEMA = """
CREATE TABLE IF NOT EXISTS entities (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS relations (
    src TEXT NOT NULL,
    name TEXT NOT NULL,
    dst TEXT NOT NULL,
    PRIMARY KEY (src, name, dst)
);
CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    changes TEXT NOT NULL
);
"""


class SqliteStateStore:
    """轻量嵌入式状态库。可传 ":memory:" 用于测试。"""

    def __init__(self, db_path: str | Path = ":memory:"):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    # -- 实体 -------------------------------------------------------------
    def upsert_entity(self, entity: Entity) -> None:
        self.conn.execute(
            "INSERT INTO entities (id, type, data) VALUES (?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET type=excluded.type, data=excluded.data",
            (entity.id, entity.type, entity.model_dump_json()),
        )

    def delete_entity(self, entity_id: str) -> None:
        self.conn.execute("DELETE FROM entities WHERE id = ?", (entity_id,))
        self.conn.execute("DELETE FROM relations WHERE src = ? OR dst = ?", (entity_id, entity_id))

    def get_entity(self, entity_id: str) -> Optional[Entity]:
        row = self.conn.execute("SELECT data FROM entities WHERE id = ?", (entity_id,)).fetchone()
        return Entity.model_validate(json.loads(row[0])) if row else None

    def list_entities(
        self,
        type: str | None = None,
        id_prefix: str | None = None,
        attr_contains: dict[str, Any] | None = None,
    ) -> list[Entity]:
        """查询实体:按类型、ID 前缀、属性包含条件过滤(方案 7 节查询 API)。"""
        sql = "SELECT data FROM entities WHERE 1=1"
        params: list[Any] = []
        if type is not None:
            sql += " AND type = ?"
            params.append(type)
        if id_prefix is not None:
            sql += " AND id LIKE ?"
            params.append(id_prefix + "%")
        sql += " ORDER BY id"
        rows = self.conn.execute(sql, params).fetchall()
        entities = [Entity.model_validate(json.loads(r[0])) for r in rows]
        if attr_contains:
            entities = [
                e
                for e in entities
                if all(str(e.attributes.get(k, "")).find(str(v)) >= 0 for k, v in attr_contains.items())
            ]
        return entities

    def all_entities(self) -> list[Entity]:
        return self.list_entities()

    # -- 关系 -------------------------------------------------------------
    def add_relation(self, relation: Relation) -> bool:
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO relations (src, name, dst) VALUES (?, ?, ?)",
            (relation.source, relation.name, relation.target),
        )
        return cur.rowcount > 0

    def delete_relation(self, relation: Relation) -> None:
        self.conn.execute(
            "DELETE FROM relations WHERE src=? AND name=? AND dst=?",
            (relation.source, relation.name, relation.target),
        )

    def find_relations(
        self,
        source: str | None = None,
        target: str | None = None,
        name: str | None = None,
    ) -> list[Relation]:
        sql = "SELECT src, name, dst FROM relations WHERE 1=1"
        params: list[Any] = []
        if source is not None:
            sql += " AND src = ?"
            params.append(source)
        if name is not None:
            sql += " AND name = ?"
            params.append(name)
        if target is not None:
            sql += " AND dst = ?"
            params.append(target)
        return [Relation(source=s, name=n, target=t) for s, n, t in self.conn.execute(sql, params)]

    # -- 快照 -------------------------------------------------------------
    def insert_snapshot(self, changes: dict[str, Any], timestamp: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO snapshots (timestamp, changes) VALUES (?, ?)",
            (timestamp, json.dumps(changes, ensure_ascii=False)),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def list_snapshots(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id, timestamp, changes FROM snapshots ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [{"id": r[0], "timestamp": r[1], "changes": json.loads(r[2])} for r in rows]

    # -- 事务/生命周期 ------------------------------------------------------
    def commit(self) -> None:
        self.conn.commit()

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()

    def __enter__(self) -> "SqliteStateStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # 并发场景(方案 10 节):SQLite 自带写锁,提供忙碌超时即可
    def set_busy_timeout(self, ms: int) -> None:
        self.conn.execute(f"PRAGMA busy_timeout = {int(ms)}")


def bulk_upsert(store: SqliteStateStore, entities: Iterable[Entity]) -> None:
    for entity in entities:
        store.upsert_entity(entity)
