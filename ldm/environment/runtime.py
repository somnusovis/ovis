"""Runtime Collector:检测本机运行时环境(Python 版本、环境变量名等)。"""

from __future__ import annotations

import os
import platform
import sys
from typing import Any

from ldm.core.protocols.collector import Collector


class RuntimeCollector(Collector):
    name = "runtime"

    def collect(self) -> dict[str, Any]:
        return {
            "runtime": {
                "python_version": platform.python_version(),
                "python_executable": sys.executable,
                "platform": platform.platform(),
                # 只保留变量名,不采集值,避免敏感信息进入状态
                "env_keys": sorted(os.environ.keys()),
            }
        }
