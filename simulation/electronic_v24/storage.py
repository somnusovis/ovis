"""Transactional persistence for the isolated electronic substrate v2.

Every observable tick is backed by one SQLite transaction containing the
checkpoint, its events, ancestry edges and aggregate flow sample.  The v2
store refuses v1 directories and never imports or rewrites a v1 database.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sqlite3
import time

from . import RULE_VERSION, SCHEMA_VERSION, STORE_FORMAT
from .core import Config, World


def _canonical(value) -> str:
    # Keep this byte-for-byte identical to ``World.fingerprint``.
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    )


class StoreV2:
    filename = "world-v24.sqlite3"

    def __init__(self, directory: str | Path):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        if any((self.directory / name).exists() for name in (
            "world.sqlite3", "world-v2.sqlite3", "world-v23.sqlite3",
        )):
            raise ValueError("目录含有 v1/v2/v2.3 数据库；v2.4 必须使用独立世界目录")
        self.path = self.directory / self.filename
        existed = self.path.exists()
        if existed:
            # Refuse a renamed, copied, or foreign database before opening it
            # read/write.  WAL mode and CREATE TABLE must never touch a world
            # whose identity has not already been proved to be v2.4.
            try:
                readonly = sqlite3.connect(
                    self.path.as_uri() + "?mode=ro", uri=True, timeout=5
                )
                try:
                    metadata = dict(readonly.execute(
                        "SELECT key,value FROM metadata"
                    ))
                finally:
                    readonly.close()
            except (sqlite3.Error, OSError) as exc:
                raise ValueError(
                    "现有 world-v24.sqlite3 不是可验证的 v2.4 数据库"
                ) from exc
            expected = {
                "format": STORE_FORMAT,
                "schema": str(SCHEMA_VERSION),
                "rules": RULE_VERSION,
            }
            if any(metadata.get(key) != value for key, value in expected.items()):
                raise ValueError("现有 world-v24.sqlite3 身份不匹配；拒绝写入")
            config_text = metadata.get("config")
            config_sha = metadata.get("config_sha256")
            if (not config_text or not config_sha
                    or hashlib.sha256(config_text.encode("utf-8")).hexdigest()
                    != config_sha):
                raise ValueError("现有 v2.4 数据库配置校验失败；拒绝写入")
        self.db: sqlite3.Connection | None = sqlite3.connect(
            self.path, timeout=15, check_same_thread=False
        )
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.executescript("""
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS checkpoints (
                tick INTEGER PRIMARY KEY,
                fingerprint TEXT NOT NULL,
                previous_fingerprint TEXT,
                payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY,
                tick INTEGER NOT NULL,
                kind TEXT NOT NULL,
                organism INTEGER,
                detail TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS ancestry (
                id INTEGER PRIMARY KEY,
                parent INTEGER,
                donor INTEGER,
                birth_mode TEXT NOT NULL,
                generation INTEGER NOT NULL,
                born INTEGER NOT NULL,
                died INTEGER,
                genotype TEXT NOT NULL,
                code TEXT NOT NULL,
                tape TEXT NOT NULL,
                changes INTEGER NOT NULL,
                inserted_at INTEGER,
                offspring INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS inheritance_edges (
                child INTEGER NOT NULL,
                source INTEGER NOT NULL,
                kind TEXT NOT NULL,
                detail TEXT NOT NULL,
                PRIMARY KEY(child, source, kind));
            CREATE TABLE IF NOT EXISTS metrics (
                tick INTEGER PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS flow_samples (
                tick INTEGER PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS task_samples (
                tick INTEGER PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS innovations (
                signature TEXT PRIMARY KEY,
                first_tick INTEGER NOT NULL,
                organism INTEGER,
                detail TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS controls (
                id INTEGER PRIMARY KEY,
                at TEXT NOT NULL,
                tick INTEGER NOT NULL,
                action TEXT NOT NULL,
                detail TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY,
                action TEXT NOT NULL,
                value TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                result TEXT NOT NULL DEFAULT '');
            CREATE INDEX IF NOT EXISTS ancestry_parent ON ancestry(parent);
            CREATE INDEX IF NOT EXISTS inheritance_source ON inheritance_edges(source);
            """)
            if existed:
                self._verify_identity(require=True)
        except BaseException:
            self.db.close()
            self.db = None
            raise

    def _connection(self) -> sqlite3.Connection:
        if self.db is None:
            raise RuntimeError("v2 store is closed")
        return self.db

    def _metadata(self) -> dict[str, str]:
        return dict(self._connection().execute("SELECT key,value FROM metadata"))

    def desired_status(self) -> str | None:
        value = self._metadata().get("desired_status")
        if value not in (None, "running", "paused", "guarded"):
            raise ValueError("invalid persisted v2 run state")
        return value

    def set_desired_status(self, status: str) -> None:
        if status not in ("running", "paused", "guarded"):
            raise ValueError("invalid v2 desired run state")
        with self._connection():
            self._connection().execute(
                "INSERT OR REPLACE INTO metadata(key,value) VALUES ('desired_status',?)",
                (status,),
            )

    def _verify_identity(self, *, require: bool) -> None:
        meta = self._metadata()
        expected = {
            "format": STORE_FORMAT,
            "schema": str(SCHEMA_VERSION),
            "rules": RULE_VERSION,
        }
        if not meta and not require:
            return
        for key, value in expected.items():
            if meta.get(key) != value:
                raise ValueError(
                    f"v2 database identity mismatch: {key}={meta.get(key)!r}, expected {value!r}"
                )
        config_text = meta.get("config")
        config_sha = meta.get("config_sha256")
        if not config_text or not config_sha:
            raise ValueError("v2 database identity is missing its configuration digest")
        if hashlib.sha256(config_text.encode("utf-8")).hexdigest() != config_sha:
            raise ValueError("v2 database configuration checksum mismatch")

    @staticmethod
    def _identity_values(config: Config) -> dict[str, str]:
        config_text = _canonical(asdict(config))
        return {
            "format": STORE_FORMAT,
            "schema": str(SCHEMA_VERSION),
            "rules": RULE_VERSION,
            "config": config_text,
            "config_sha256": hashlib.sha256(config_text.encode("utf-8")).hexdigest(),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    def load_or_create(self, config: Config | None = None) -> tuple[World, bool]:
        db = self._connection()
        row = db.execute(
            "SELECT fingerprint,payload FROM checkpoints ORDER BY tick DESC LIMIT 1"
        ).fetchone()
        if row is not None:
            self._verify_identity(require=True)
            world = World.restore(json.loads(row[1]))
            if world.fingerprint() != row[0]:
                raise ValueError("v2 checkpoint checksum mismatch; refusing silent reset")
            config_text = _canonical(asdict(world.config))
            meta = self._metadata()
            if meta.get("config") != config_text:
                raise ValueError("v2 checkpoint configuration differs from database identity")
            if config is not None and asdict(config) != asdict(world.config):
                raise ValueError("existing v2 world configuration differs; use a new directory")
            world.validate()
            rows = db.execute(
                "SELECT fingerprint,previous_fingerprint FROM checkpoints "
                "ORDER BY tick DESC LIMIT 2"
            ).fetchall()
            if len(rows) == 2 and rows[0][1] != rows[1][0]:
                raise ValueError("v2 checkpoint chain is broken")
            return world, True

        meta = self._metadata()
        if meta:
            self._verify_identity(require=True)
            raise ValueError("v2 database metadata exists without a checkpoint")
        world = World(config or Config())
        # The identity, founder events, first aggregate sample and first
        # checkpoint are one transaction.  A power loss cannot leave a
        # plausible v2 identity with no recoverable world.
        self.save(world, _initialize=True)
        return world, False

    def save(self, world: World, *, _initialize: bool = False) -> None:
        world.validate()
        snapshot = world.snapshot()
        payload = _canonical(snapshot)
        digest = world.fingerprint()
        canonical_digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        if digest != canonical_digest:
            raise ValueError("v2 fingerprint is not the canonical snapshot SHA256")
        self._verify_credit_ledger(world)
        events = list(world.pending)
        task_kinds = {"TASK_OPEN", "TASK_SUCCESS", "TASK_FAILURE", "TASK_EXPIRED"}
        task_events = [event for event in events if event.kind in task_kinds]
        metrics = world.metrics()
        flow = world.flow_metrics() if hasattr(world, "flow_metrics") else {
            key: value for key, value in metrics.items()
            if key.startswith("packet_") or key.startswith("flow_")
        }
        db = self._connection()
        with db:
            meta = self._metadata()
            if _initialize:
                if meta or db.execute("SELECT 1 FROM checkpoints LIMIT 1").fetchone():
                    raise ValueError("cannot initialize a non-empty v2 database")
                db.executemany(
                    "INSERT INTO metadata(key,value) VALUES (?,?)",
                    self._identity_values(world.config).items(),
                )
            else:
                self._verify_identity(require=True)
            previous = db.execute(
                "SELECT tick,fingerprint,previous_fingerprint FROM checkpoints "
                "ORDER BY tick DESC LIMIT 1"
            ).fetchone()
            if previous is not None and world.tick < previous[0]:
                raise ValueError("refusing to move the v2 checkpoint tick backwards")
            previous_fingerprint = (
                previous[2] if previous is not None and world.tick == previous[0]
                else previous[1] if previous is not None
                else None
            )
            if task_events:
                existing = db.execute(
                    "SELECT payload FROM task_samples WHERE tick=?", (world.tick,)
                ).fetchone()
                sample = json.loads(existing[0]) if existing else {
                    "tick": world.tick, "from_seq": task_events[0].seq,
                    "to_seq": task_events[-1].seq, "counts": {},
                    "reward_by_task": {},
                }
                sample["from_seq"] = min(sample["from_seq"], task_events[0].seq)
                sample["to_seq"] = max(sample["to_seq"], task_events[-1].seq)
                for event in task_events:
                    task = str(event.detail.get("task", "unknown"))
                    counts = sample["counts"].setdefault(task, {})
                    counts[event.kind] = counts.get(event.kind, 0) + 1
                    if event.kind == "TASK_SUCCESS":
                        rewards = sample["reward_by_task"]
                        rewards[task] = rewards.get(task, 0.0) + float(
                            event.detail.get("reward", 0.0)
                        )
                db.execute(
                    "INSERT OR REPLACE INTO task_samples VALUES (?,?)",
                    (world.tick, _canonical(sample)),
                )
            for event in events:
                detail = dict(event.detail)
                if event.kind not in task_kinds:
                    db.execute(
                        "INSERT INTO events VALUES (?,?,?,?,?)",
                        (event.seq, event.tick, event.kind, event.organism,
                         _canonical(detail)),
                    )
                if event.kind == "BIRTH":
                    raw_donors = detail.get("donor_ids")
                    if raw_donors is None:
                        raw_donors = [] if detail.get("donor") is None else [detail["donor"]]
                    donor_ids = sorted(set(int(value) for value in raw_donors))
                    first_donor = donor_ids[0] if donor_ids else None
                    db.execute(
                        """INSERT INTO ancestry
                           (id,parent,donor,birth_mode,generation,born,genotype,code,tape,changes,inserted_at)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            event.organism,
                            detail.get("parent"),
                            first_donor,
                            detail.get("birth_mode", "programmed"),
                            detail["generation"],
                            event.tick,
                            detail["genotype"],
                            _canonical(detail["code"]),
                            _canonical(detail.get("tape", [])),
                            detail.get("changes", 0),
                            detail.get("inserted_at"),
                        ),
                    )
                    if detail.get("parent") is not None:
                        db.execute(
                            "UPDATE ancestry SET offspring=offspring+1 WHERE id=?",
                            (detail["parent"],),
                        )
                        db.execute(
                            "INSERT OR REPLACE INTO inheritance_edges VALUES (?,?,?,?)",
                            (event.organism, detail["parent"], "parent", "{}"),
                        )
                    for donor_id in donor_ids:
                        donor_detail = {
                            "all_donors": donor_ids,
                            "recombined": bool(detail.get("recombined", donor_ids)),
                        }
                        extra = detail.get("donor_detail")
                        if isinstance(extra, dict):
                            donor_detail.update(extra)
                        db.execute(
                            "INSERT OR REPLACE INTO inheritance_edges VALUES (?,?,?,?)",
                            (
                                event.organism,
                                donor_id,
                                "fragment_donor",
                                _canonical(donor_detail),
                            ),
                        )
                elif event.kind == "DEATH":
                    db.execute(
                        "UPDATE ancestry SET died=? WHERE id=?", (event.tick, event.organism)
                    )
                elif event.kind == "INNOVATION":
                    signature = str(detail.get("signature", ""))
                    if signature:
                        db.execute(
                            "INSERT OR IGNORE INTO innovations VALUES (?,?,?,?)",
                            (signature, event.tick, event.organism, _canonical(detail)),
                        )
            db.execute(
                "INSERT OR REPLACE INTO metrics VALUES (?,?)",
                (world.tick, _canonical(metrics)),
            )
            db.execute(
                "INSERT OR REPLACE INTO flow_samples VALUES (?,?)",
                (world.tick, _canonical(flow)),
            )
            db.execute(
                "INSERT OR REPLACE INTO checkpoints VALUES (?,?,?,?)",
                (world.tick, digest, previous_fingerprint, payload),
            )
            db.execute(
                "DELETE FROM checkpoints WHERE tick NOT IN "
                "(SELECT tick FROM checkpoints ORDER BY tick DESC LIMIT 2)"
            )
            db.execute(
                "DELETE FROM metrics WHERE tick < ? AND tick % 1000 != 0",
                (world.tick - 20000,),
            )
            db.execute(
                "DELETE FROM flow_samples WHERE tick < ? AND tick % 1000 != 0",
                (world.tick - 20000,),
            )
            db.execute(
                "DELETE FROM task_samples WHERE tick < ? AND tick % 1000 != 0",
                (world.tick - 20000,),
            )
        del world.pending[: len(events)]

    @staticmethod
    def _verify_credit_ledger(world: World) -> None:
        values = (
            world.initial_credits,
            world.credits_issued,
            world.credits_spent,
            world.credits_lost,
        )
        if any(not isinstance(value, (int, float)) or value < 0 for value in values):
            raise ValueError("invalid v2 credit ledger total")
        living = sum(program.credit for program in world.programs.values())
        packets = sum(
            packet.credit for queue in world.packet_queues for packet in queue
        ) + sum(
            program.inbox.credit
            for program in world.programs.values()
            if program.inbox is not None
        )
        expected = world.initial_credits + world.credits_issued
        accounted = living + packets + world.credits_spent + world.credits_lost
        tolerance = max(1e-7, abs(expected) * 1e-9)
        if abs(expected - accounted) > tolerance:
            raise ValueError(
                f"v2 credit ledger mismatch: expected {expected:.12g}, "
                f"accounted {accounted:.12g}"
            )

    def history(self, limit: int = 180) -> list[dict]:
        rows = self._connection().execute(
            "SELECT payload FROM metrics ORDER BY tick DESC LIMIT ?", (limit,)
        ).fetchall()
        return [json.loads(row[0]) for row in reversed(rows)]

    def flow_history(self, limit: int = 180) -> list[dict]:
        rows = self._connection().execute(
            "SELECT payload FROM flow_samples ORDER BY tick DESC LIMIT ?", (limit,)
        ).fetchall()
        return [json.loads(row[0]) for row in reversed(rows)]

    def lineage(self, limit: int = 240) -> list[dict]:
        rows = self._connection().execute(
            """SELECT id,parent,donor,birth_mode,generation,born,died,genotype,changes,offspring
               FROM ancestry ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        keys = (
            "id", "parent", "donor", "birth_mode", "generation", "born", "died",
            "genotype", "changes", "offspring",
        )
        return [dict(zip(keys, row)) for row in reversed(rows)]

    def individual(self, organism_id: int) -> dict | None:
        row = self._connection().execute(
            """SELECT id,parent,donor,birth_mode,generation,born,died,genotype,code,tape,
                      changes,offspring FROM ancestry WHERE id=?""",
            (organism_id,),
        ).fetchone()
        if row is None:
            return None
        keys = (
            "id", "parent", "donor", "birth_mode", "generation", "born", "died", "genotype",
            "code", "tape", "changes", "offspring",
        )
        result = dict(zip(keys, row))
        result["code"] = json.loads(result["code"])
        result["tape"] = json.loads(result["tape"])
        result["sources"] = [
            {"source": r[0], "kind": r[1], "detail": json.loads(r[2])}
            for r in self._connection().execute(
                "SELECT source,kind,detail FROM inheritance_edges WHERE child=?", (organism_id,)
            )
        ]
        return result

    def control(self, world: World, action: str, detail: str = "") -> None:
        db = self._connection()
        with db:
            db.execute(
                "INSERT INTO controls(at,tick,action,detail) VALUES (?,?,?,?)",
                (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), world.tick, action, detail),
            )

    def publish_runtime(self, data: dict) -> None:
        db = self._connection()
        with db:
            db.execute(
                "INSERT OR REPLACE INTO metadata(key,value) VALUES ('runtime',?)",
                (_canonical(data),),
            )

    def requests(self) -> list[tuple]:
        return self._connection().execute(
            "SELECT id,action,value FROM requests WHERE status='pending' ORDER BY id LIMIT 16"
        ).fetchall()

    def finish_request(self, request_id: int, status: str, result: str) -> None:
        db = self._connection()
        with db:
            db.execute(
                "UPDATE requests SET status=?,result=? WHERE id=?",
                (status, result, request_id),
            )
            db.execute(
                "DELETE FROM requests WHERE status!='pending' AND id < ?", (request_id - 100,)
            )

    def export(self, destination: Path) -> Path:
        destination = Path(destination).resolve()
        if destination == self.path:
            raise ValueError("v2 export destination cannot replace the live database")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        try:
            if temporary.exists():
                temporary.unlink()
            with closing(sqlite3.connect(temporary)) as target:
                self._connection().backup(target)
            temporary.replace(destination)
            return destination
        finally:
            if temporary.exists():
                temporary.unlink()

    def disk_bytes(self) -> int:
        return sum(path.stat().st_size for path in self.directory.rglob("*") if path.is_file())

    def close(self) -> None:
        db, self.db = self.db, None
        if db is None:
            return
        try:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            db.close()


# Short alias for callers that already use ``Store`` in a version-local package.
Store = StoreV2
