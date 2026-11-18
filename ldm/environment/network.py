"""Network Collector:采集网络接口、IP 地址(psutil,跨平台,失败时降级为空)。"""

from __future__ import annotations

import socket
from typing import Any

from ldm.core.protocols.collector import Collector


class NetworkCollector(Collector):
    name = "network"

    def collect(self) -> dict[str, Any]:
        interfaces: list[str] = []
        ips: list[str] = []
        try:
            import psutil

            addrs = psutil.net_if_addrs()
            for iface, iface_addrs in addrs.items():
                interfaces.append(iface)
                for addr in iface_addrs:
                    if addr.family == socket.AF_INET and addr.address not in ips:
                        ips.append(addr.address)
        except Exception:
            pass
        return {"network": {"interfaces": interfaces, "ip_addresses": ips}}
