"""Read-only host and deterministic-state preflight for the v2.4 canary."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation.electronic_v24 import RULE_VERSION, SCHEMA_VERSION, STORE_FORMAT
from simulation.electronic_v24.core import Config, INSTRUCTION_SET_SHA256, World


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    config_path = ROOT / "configs/electronic-v24/vm-canary.json"
    config = Config(**json.loads(config_path.read_text(encoding="utf-8")))
    world = World(config)
    restored = World.restore(json.loads(json.dumps(world.snapshot())))
    if restored.fingerprint() != world.fingerprint():
        raise RuntimeError("v2.4 内存快照恢复指纹不一致")
    disk = shutil.disk_usage(ROOT)
    memory = psutil.virtual_memory()
    cpus = psutil.cpu_count() or 0
    problems = []
    if sys.version_info < (3, 10):
        problems.append("需要 Python 3.10+")
    if cpus < 1:
        problems.append("未检测到可用 CPU")
    if memory.available < 512 * 1024**2:
        problems.append("可用内存不足 512 MiB")
    if disk.free < 2 * 1024**3:
        problems.append("项目磁盘可用空间不足 2 GiB")
    report = {
        "result": "fail" if problems else "pass",
        "problems": problems,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_logical": cpus,
        "memory_total_gib": round(memory.total / 1024**3, 3),
        "memory_available_gib": round(memory.available / 1024**3, 3),
        "disk_free_gib": round(disk.free / 1024**3, 3),
        "uid": os.getuid() if hasattr(os, "getuid") else None,
        "rules": RULE_VERSION,
        "store_format": STORE_FORMAT,
        "store_schema": SCHEMA_VERSION,
        "instruction_set_sha256": INSTRUCTION_SET_SHA256,
        "config_sha256": sha256(config_path),
        "seed_fingerprint": world.fingerprint(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
