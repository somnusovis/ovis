"""EnvironmentEvent / WorldState 协议(方案 2.1 节)。

表示本机环境快照与环境变化事件。字段与方案中的示例保持一致;
`runtime` 与 `system.hostname/user` 为向后兼容的可选扩展字段
(协议版本号字段用于后续演进)。
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from pydantic import BaseModel, Field

from ldm import PROTOCOL_VERSION


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class SystemState(BaseModel):
    """操作系统信息。"""

    os: str
    version: str
    arch: str
    hostname: Optional[str] = None
    user: Optional[str] = None


class HardwareState(BaseModel):
    """硬件信息(psutil 采集)。"""

    cpu_count: int
    total_memory_gb: float
    free_memory_gb: Optional[float] = None
    disk_total_gb: Optional[float] = None


class NetworkState(BaseModel):
    """网络配置。"""

    interfaces: List[str] = Field(default_factory=list)
    ip_addresses: List[str] = Field(default_factory=list)


class RuntimeState(BaseModel):
    """运行时环境(Python 版本、环境变量名等)。"""

    python_version: str = ""
    python_executable: str = ""
    platform: str = ""
    env_keys: List[str] = Field(default_factory=list)


class WorldState(BaseModel):
    """本机世界状态快照。"""

    system: SystemState
    hardware: HardwareState
    network: NetworkState
    cwd: str
    files: List[str] = Field(default_factory=list)
    processes: List[int] = Field(default_factory=list)
    runtime: Optional[RuntimeState] = None
    timestamp: datetime = Field(default_factory=utc_now)
    version: str = PROTOCOL_VERSION


class EnvironmentEvent(BaseModel):
    """一次环境采集结果(启动时、工具调用后、周期采集)。"""

    event_type: str  # "startup" | "post_tool" | "periodic"
    state: WorldState
    timestamp: datetime = Field(default_factory=utc_now)
    version: str = PROTOCOL_VERSION
