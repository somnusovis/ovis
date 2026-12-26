"""Run on the actual VM before starting an experiment. No installation or mutation."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys

import psutil


def _public_hostname():
    node = platform.node() or ""
    if not node:
        return "<host>"
    return "host-" + hashlib.sha256(node.encode("utf-8")).hexdigest()[:12]


def main():
    root = Path(__file__).resolve().parents[1]
    process = psutil.Process()
    report = {
        "hostname": _public_hostname(), "platform": platform.platform(),
        "python": sys.version, "executable": Path(sys.executable).name,
        "cpus": os.cpu_count(), "ram_gib": round(psutil.virtual_memory().total / 2**30, 2),
        "available_ram_gib": round(psutil.virtual_memory().available / 2**30, 2),
        "disk_free_gib": round(shutil.disk_usage(root).free / 2**30, 2),
        "probe_rss_mb": round(process.memory_info().rss / 2**20, 2),
        "psutil": psutil.__version__, "stdin_tty": sys.stdin.isatty(),
        "expected_vm_record": "Ubuntu 22.04.5 / 2 vCPU / 7.7 GiB / Python 3.10.12",
        "checks": {
            "python_ge_310": sys.version_info >= (3,10),
            "free_ram_ge_512mb": psutil.virtual_memory().available >= 512 * 2**20,
            "free_disk_ge_2gb": shutil.disk_usage(root).free >= 2 * 2**30,
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if all(report["checks"].values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
