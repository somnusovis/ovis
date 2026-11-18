"""runtime.list / service.list / finish 模拟工具。"""

from __future__ import annotations

from dataset_generator.schema import SimObservation
from dataset_generator.world.state import KnownView, SyntheticWorld


def tool_runtime_list(world: SyntheticWorld, view: KnownView, decision: dict[str, Any], agent_user: str) -> SimObservation:
    rows = [
        {
            "entity_id": r.id,
            "name": r.attributes.get("name"),
            "version": r.attributes.get("version"),
            "path": r.attributes.get("path"),
        }
        for r in sorted(world.by_type("runtime"), key=lambda e: e.id)
    ]
    return SimObservation.ok("runtime.list", {"count": len(rows), "runtimes": rows})


def tool_service_list(world: SyntheticWorld, view: KnownView, decision: dict[str, Any], agent_user: str) -> SimObservation:
    rows = []
    for svc in sorted(world.by_type("service"), key=lambda e: e.id):
        a = svc.attributes
        proc_id = None
        for (s, r, t) in world.from_entity(svc.id, "runs"):
            proc_id = t
        rows.append(
            {
                "entity_id": svc.id,
                "name": a.get("name"),
                "status": a.get("status"),
                "description": a.get("description"),
                "process_entity_id": proc_id,
            }
        )
    return SimObservation.ok("service.list", {"count": len(rows), "services": rows})


def tool_finish(world: SyntheticWorld, view: KnownView, decision: dict[str, Any], agent_user: str) -> SimObservation:
    return SimObservation.ok("finish", {})
