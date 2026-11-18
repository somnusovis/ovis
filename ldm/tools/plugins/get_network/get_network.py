"""get_network 插件:获取网络连接状态(监听/已建立套接字),低风险,需 query 权限。"""

from __future__ import annotations

from typing import Any

_MAX_CONNS = 100


def run() -> dict[str, Any]:
    import psutil

    connections: list[dict[str, Any]] = []

    def _as_dict(conn: Any) -> dict[str, Any]:
        laddr = conn.laddr
        return {
            "laddr_addr": laddr.ip if laddr else None,
            "laddr_port": laddr.port if laddr else None,
            "raddr_addr": conn.raddr.ip if conn.raddr else None,
            "raddr_port": conn.raddr.port if conn.raddr else None,
            "status": conn.status,
            # 非提权时其他进程的 pid 可能不可见(Windows AccessDenied)
            "pid": conn.pid,
        }

    try:
        # LISTEN 条目数量有限且是端口归属问题的关键,优先完整收集(不占 _MAX_CONNS 截断额度);
        # ESTABLISHED 条目可能极多,按上限截断。psutil 返回顺序不定,截断会漏掉目标端口。
        for conn in psutil.net_connections(kind="inet"):
            if conn.status == "LISTEN":
                connections.append(_as_dict(conn))
        listen_count = len(connections)
        for conn in psutil.net_connections(kind="inet"):
            if conn.status == "ESTABLISHED" and len(connections) < max(_MAX_CONNS, listen_count):
                connections.append(_as_dict(conn))
    except psutil.Error:
        pass  # 网络连接信息不可用时降级为空列表

    interfaces: list[dict[str, Any]] = []
    try:
        stats = psutil.net_if_stats()
        for name, stat in stats.items():
            interfaces.append({"name": name, "up": bool(stat.isup), "speed_mbps": stat.speed})
    except psutil.Error:
        pass

    return {"connections": connections, "interfaces": interfaces, "count": len(connections)}
