"""Process Collector:使用 psutil.process_iter() 获取运行进程 PID 列表。"""

from __future__ import annotations

from typing import Any

from ldm.core.protocols.collector import Collector


class ProcessCollector(Collector):
    name = "process"

    def __init__(self, max_pids: int = 200):
        self.max_pids = max_pids

    def collect(self) -> dict[str, Any]:
        import psutil

        pids: list[int] = []
        try:
            for proc in psutil.process_iter(attrs=["pid"]):
                pids.append(proc.info["pid"])
                if len(pids) >= self.max_pids:
                    break
        except psutil.Error:
            pass
        return {"processes": sorted(pids)}
