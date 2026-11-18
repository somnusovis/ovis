"""Single transactional authority for checkpoints, ancestry and measured telemetry.

A checkpoint and its events commit in one SQLite transaction. Resume rolls back
no visible history: each stored event belongs to the committed checkpoint. The
previous checkpoint is retained for inspection; corrupt latest data fails loudly.
"""
from __future__ import annotations

from dataclasses import asdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import time

from .core import Config, World


class Store:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "world.sqlite3"
        self.db = sqlite3.connect(self.path, timeout=15, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS checkpoints (
                tick INTEGER PRIMARY KEY, fingerprint TEXT NOT NULL, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY, tick INTEGER, kind TEXT, organism INTEGER, detail TEXT);
            CREATE TABLE IF NOT EXISTS ancestry (
                id INTEGER PRIMARY KEY, parent INTEGER, generation INTEGER, born INTEGER,
                died INTEGER, genotype TEXT, code TEXT, changes INTEGER, offspring INTEGER DEFAULT 0);
            CREATE TABLE IF NOT EXISTS metrics (
                tick INTEGER PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS controls (
                id INTEGER PRIMARY KEY, at TEXT, tick INTEGER, action TEXT, detail TEXT);
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY, action TEXT, value TEXT,
                status TEXT DEFAULT 'pending', result TEXT DEFAULT '');
            CREATE INDEX IF NOT EXISTS ancestry_parent ON ancestry(parent);
        """)

    def load_or_create(self, config: Config | None = None) -> tuple[World, bool]:
        row = self.db.execute("SELECT fingerprint,payload FROM checkpoints ORDER BY tick DESC LIMIT 1").fetchone()
        if row:
            world = World.restore(json.loads(row[1]))
            if world.fingerprint() != row[0]:
                raise ValueError("checkpoint checksum mismatch; refusing silent reset")
            if config is not None and asdict(config) != asdict(world.config):
                raise ValueError("existing world configuration differs; use a new directory")
            return world, True
        world = World(config)
        self.db.execute("INSERT OR REPLACE INTO metadata VALUES ('created_at',?)", (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),))
        self.save(world)
        return world, False

    def save(self, world: World) -> None:
        payload = json.dumps(world.snapshot(), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(payload.encode()).hexdigest()
        events = world.pending[:]
        with self.db:
            for event in events:
                detail = event.detail
                self.db.execute("INSERT INTO events VALUES (?,?,?,?,?)", (
                    event.seq, event.tick, event.kind, event.organism, json.dumps(detail)))
                if event.kind == "BIRTH":
                    self.db.execute("INSERT INTO ancestry(id,parent,generation,born,genotype,code,changes) VALUES (?,?,?,?,?,?,?)", (
                        event.organism, detail["parent"], detail["generation"], event.tick,
                        detail["genotype"], json.dumps(detail["code"]), detail["changes"]))
                    if detail["parent"] is not None:
                        self.db.execute("UPDATE ancestry SET offspring=offspring+1 WHERE id=?", (detail["parent"],))
                elif event.kind == "DEATH":
                    self.db.execute("UPDATE ancestry SET died=? WHERE id=?", (event.tick, event.organism))
            self.db.execute("INSERT OR REPLACE INTO metrics VALUES (?,?)", (world.tick, json.dumps(world.metrics())))
            self.db.execute("INSERT OR REPLACE INTO checkpoints VALUES (?,?,?)", (world.tick, digest, payload))
            self.db.execute("DELETE FROM checkpoints WHERE tick NOT IN (SELECT tick FROM checkpoints ORDER BY tick DESC LIMIT 2)")
            # Keep recent high-resolution samples. Ancestry and events are never silently pruned.
            self.db.execute("DELETE FROM metrics WHERE tick < ? AND tick % 1000 != 0", (world.tick - 20000,))
        del world.pending[:len(events)]

    def history(self, limit: int = 180) -> list[dict]:
        rows = self.db.execute("SELECT payload FROM metrics ORDER BY tick DESC LIMIT ?", (limit,)).fetchall()
        return [json.loads(row[0]) for row in reversed(rows)]

    def lineage(self, limit: int = 240) -> list[dict]:
        rows = self.db.execute("SELECT id,parent,generation,born,died,genotype,changes,offspring FROM ancestry ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        keys = ("id", "parent", "generation", "born", "died", "genotype", "changes", "offspring")
        return [dict(zip(keys, r)) for r in reversed(rows)]

    def individual(self, oid: int) -> dict | None:
        row = self.db.execute("SELECT id,parent,generation,born,died,genotype,code,changes,offspring FROM ancestry WHERE id=?", (oid,)).fetchone()
        if row is None:
            return None
        result = dict(zip(("id", "parent", "generation", "born", "died", "genotype", "code", "changes", "offspring"), row))
        result["code"] = json.loads(result["code"])
        ancestors = []
        parent = result["parent"]
        while parent is not None and len(ancestors) < 64:
            r = self.db.execute("SELECT id,parent,generation,genotype,code FROM ancestry WHERE id=?", (parent,)).fetchone()
            if r is None:
                break
            ancestors.append({"id": r[0], "parent": r[1], "generation": r[2], "genotype": r[3], "code": json.loads(r[4])})
            parent = r[1]
        result["ancestors"] = ancestors
        result["ancestor_path_truncated"] = parent is not None
        result["children"] = [r[0] for r in self.db.execute("SELECT id FROM ancestry WHERE parent=? ORDER BY id LIMIT 256", (oid,))]
        return result

    def control(self, world: World, action: str, detail: str = "") -> None:
        with self.db:
            self.db.execute("INSERT INTO controls(at,tick,action,detail) VALUES (?,?,?,?)", (
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), world.tick, action, detail))

    def publish_runtime(self, data: dict) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO metadata VALUES ('runtime',?)", (json.dumps(data),))

    def requests(self) -> list[tuple]:
        return self.db.execute("SELECT id,action,value FROM requests WHERE status='pending' ORDER BY id LIMIT 16").fetchall()

    def finish_request(self, request_id: int, status: str, result: str) -> None:
        with self.db:
            self.db.execute("UPDATE requests SET status=?,result=? WHERE id=?", (status, result, request_id))
            self.db.execute("DELETE FROM requests WHERE status!='pending' AND id < ?", (request_id - 100,))

    def export(self, destination: Path) -> Path:
        """SQLite online backup: self-contained copy including committed WAL pages."""
        with closing(sqlite3.connect(destination)) as target:
            self.db.backup(target)
        return destination

    def disk_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.directory.rglob("*") if p.is_file())

    def close(self) -> None:
        self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.db.close()
