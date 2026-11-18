"""Fail-fast VM checks for v2; does not create or advance a world."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import sys

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.electronic_v2.core import Config, World


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    config = Config(**json.loads((root / "configs/electronic-v2/vm-canary.json").read_text()))
    world = World(config)
    restored = World.restore(world.snapshot())
    if restored.fingerprint() != world.fingerprint():
        raise RuntimeError("v2 内存快照恢复不一致")
    disk = shutil.disk_usage(root)
    if disk.free < 2 * 1024**3:
        raise RuntimeError("项目磁盘可用空间不足 2 GiB")
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_logical": psutil.cpu_count(),
        "memory_gib": round(psutil.virtual_memory().total / 1024**3, 2),
        "disk_free_gib": round(disk.free / 1024**3, 2),
        "uid": os.getuid() if hasattr(os, "getuid") else None,
        "seed_fingerprint": world.fingerprint(),
        "v1_path_present": (root.parent / "ovis-electronic-v1").exists(),
        "result": "pass",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if sys.version_info < (3, 10):
        raise SystemExit("需要 Python 3.10+")
    main()
