"""System Collector:使用 platform/os 模块获取 OS、版本、架构、主机名、用户。"""

from __future__ import annotations

import getpass
import os
import platform
from typing import Any

from ldm.core.protocols.collector import Collector


class SystemCollector(Collector):
    name = "system"

    def collect(self) -> dict[str, Any]:
        try:
            return {
                "system": {
                    "os": platform.system().lower() or "unknown",
                    "version": platform.version() or platform.release() or "unknown",
                    "arch": platform.machine() or "unknown",
                    "hostname": platform.node() or None,
                    "user": getpass.getuser() if os.name != "java" else None,
                }
            }
        except Exception:
            return {"system": {"os": "unknown", "version": "unknown", "arch": "unknown"}}
