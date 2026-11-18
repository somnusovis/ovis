"""Read-only integrity verification for a saved v2 world."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.electronic_v2 import RULE_VERSION, SCHEMA_VERSION, STORE_FORMAT
from simulation.electronic_v2.core import World


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("world")
    args = parser.parse_args()
    path = Path(args.world).resolve() / "world-v2.sqlite3"
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        metadata = dict(db.execute("SELECT key,value FROM metadata"))
        row = db.execute(
            "SELECT tick,fingerprint,previous_fingerprint,payload FROM checkpoints "
            "ORDER BY tick DESC LIMIT 1"
        ).fetchone()
        integrity = db.execute("PRAGMA integrity_check").fetchone()[0]
    if metadata.get("format") != STORE_FORMAT:
        raise RuntimeError("format 不匹配")
    if metadata.get("schema") != str(SCHEMA_VERSION) or metadata.get("rules") != RULE_VERSION:
        raise RuntimeError("schema/rules 不匹配")
    if integrity != "ok" or row is None:
        raise RuntimeError(f"SQLite 完整性失败：{integrity}")
    payload_sha = hashlib.sha256(row[3].encode("utf-8")).hexdigest()
    world = World.restore(json.loads(row[3]))
    if payload_sha != row[1] or world.fingerprint() != row[1]:
        raise RuntimeError("检查点指纹不匹配")
    print(json.dumps({
        "result": "pass", "tick": row[0], "fingerprint": row[1],
        "previous_fingerprint": row[2], "metrics": world.metrics(),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
