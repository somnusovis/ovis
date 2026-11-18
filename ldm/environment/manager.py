"""Environment Manager:汇总各采集器,输出标准化 WorldState / EnvironmentEvent(方案 3.1 节)。"""

from __future__ import annotations

import logging
from typing import Any

from ldm.core.logging_utils import get_json_logger, log_json
from ldm.core.protocols.collector import Collector
from ldm.core.schemas.world_state import EnvironmentEvent, WorldState
from ldm.environment.filesystem import FilesystemCollector
from ldm.environment.hardware import HardwareCollector
from ldm.environment.network import NetworkCollector
from ldm.environment.process import ProcessCollector
from ldm.environment.runtime import RuntimeCollector
from ldm.environment.system import SystemCollector

logger = get_json_logger("ldm.environment")


class EnvironmentManager:
    """环境采集入口:可注入/替换 Collector 列表(跨平台差异化实现即插件)。"""

    def __init__(
        self,
        collectors: list[Collector] | None = None,
        cwd: str | None = None,
        fs_depth: int = 1,
        fs_max_entries: int = 500,
    ):
        if collectors is None:
            collectors = [
                SystemCollector(),
                HardwareCollector(),
                NetworkCollector(),
                ProcessCollector(),
                RuntimeCollector(),
            ]
        self.collectors = collectors
        self.fs_collector = FilesystemCollector(cwd=cwd, depth=fs_depth, max_entries=fs_max_entries)
        self.collectors.append(self.fs_collector)

    def collect(self) -> WorldState:
        """采集完整 WorldState;单个采集器异常只记录日志,不影响其余字段。"""
        merged: dict[str, Any] = {}
        for collector in self.collectors:
            try:
                fragment = collector.collect()
                merged.update(fragment)
            except Exception as exc:  # 采集器必须可降级
                log_json(
                    logger,
                    {"event": "collector_failed", "collector": collector.name, "error": str(exc)},
                    level=logging.WARNING,
                )
        missing = [k for k in ("system", "hardware", "network") if k not in merged]
        for key in missing:
            if key == "system":
                merged[key] = {"os": "unknown", "version": "unknown", "arch": "unknown"}
            elif key == "hardware":
                merged[key] = {"cpu_count": 0, "total_memory_gb": 0.0}
            else:
                merged[key] = {"interfaces": [], "ip_addresses": []}
        merged.setdefault("cwd", self.fs_collector.cwd or "")
        merged.setdefault("files", [])
        merged.setdefault("processes", [])
        return WorldState(**merged)

    def collect_event(self, event_type: str = "periodic") -> EnvironmentEvent:
        """采集并包装为 EnvironmentEvent(startup / post_tool / periodic)。"""
        return EnvironmentEvent(event_type=event_type, state=self.collect())
