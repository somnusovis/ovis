"""Hardware Collector:使用 psutil 获取 CPU 核数、内存、磁盘分区。"""

from __future__ import annotations

import os
import shutil
from typing import Any

from ldm.core.protocols.collector import Collector


class HardwareCollector(Collector):
    name = "hardware"

    def collect(self) -> dict[str, Any]:
        import psutil

        vm = psutil.virtual_memory()
        data: dict[str, Any] = {
            "cpu_count": psutil.cpu_count(logical=True) or 0,
            "total_memory_gb": round(vm.total / 1024**3, 2),
        }
        if vm.total:
            data["free_memory_gb"] = round(vm.available / 1024**3, 2)
        try:
            usage = shutil.disk_usage(os.getcwd())
            data["disk_total_gb"] = round(usage.total / 1024**3, 2)
        except Exception:
            pass
        return {"hardware": data}
