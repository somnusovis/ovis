"""network.* 模拟工具:sockets / interfaces。"""

from __future__ import annotations

from dataset_generator.schema import SimObservation
from dataset_generator.world.state import KnownView, SyntheticWorld


def tool_sockets(world: SyntheticWorld, view: KnownView, decision: dict[str, Any], agent_user: str) -> SimObservation:
    rows = []
    for sock in sorted(world.by_type("socket"), key=lambda e: e.id):
        a = sock.attributes
        port_entity = world.port_by_number(int(a.get("local_port", 0)))
        owner = world.socket_owner(sock.id)
        remote_ip_entity = None
        remote_addr = a.get("remote_addr")
        if remote_addr:
            for ip in world.by_type("ip_address"):
                if ip.attributes.get("address") == remote_addr:
                    remote_ip_entity = ip.id
                    break
        rows.append(
            {
                "entity_id": sock.id,
                "protocol": a.get("protocol"),
                "local_addr": a.get("local_addr"),
                "local_port": a.get("local_port"),
                "port_entity_id": port_entity.id if port_entity else None,
                "remote_addr": remote_addr,
                "remote_port": a.get("remote_port"),
                "remote_ip_entity_id": remote_ip_entity,
                "state": a.get("state"),
                "process_entity_id": owner.id if owner else None,
            }
        )
    return SimObservation.ok("network.sockets", {"count": len(rows), "sockets": rows})


def tool_interfaces(world: SyntheticWorld, view: KnownView, decision: dict[str, Any], agent_user: str) -> SimObservation:
    rows = []
    for iface in sorted(world.by_type("network_interface"), key=lambda e: e.id):
        ips = []
        for (_s, _r, t) in world.from_entity(iface.id, "has_ip"):
            ip = world.get(t)
            if ip is not None:
                ips.append({"entity_id": ip.id, "address": ip.attributes.get("address"),
                            "family": ip.attributes.get("family")})
        a = iface.attributes
        rows.append(
            {
                "entity_id": iface.id,
                "name": a.get("name"),
                "mac": a.get("mac"),
                "state": a.get("state"),
                "ip_addresses": ips,
            }
        )
    return SimObservation.ok("network.interfaces", {"count": len(rows), "interfaces": rows})
