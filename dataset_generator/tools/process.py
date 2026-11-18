"""process.* 模拟工具:list / inspect。"""

from __future__ import annotations

from dataset_generator.schema import SimObservation
from dataset_generator.world.state import KnownView, SyntheticWorld


def tool_list(world: SyntheticWorld, view: KnownView, decision: dict[str, Any], agent_user: str) -> SimObservation:
    procs = sorted(world.by_type("process"), key=lambda e: int(e.attributes.get("pid", 0)))
    rows = [
        {
            "entity_id": p.id,
            "pid": p.attributes.get("pid"),
            "name": p.attributes.get("name"),
            "user": p.attributes.get("user"),
            "state": p.attributes.get("state"),
        }
        for p in procs
    ]
    return SimObservation.ok("process.list", {"count": len(rows), "processes": rows})


def tool_inspect(world: SyntheticWorld, view: KnownView, decision: dict[str, Any], agent_user: str) -> SimObservation:
    proc_id = decision["target_id"]
    p = world.get(proc_id)
    if p is None or p.type != "process":
        return SimObservation.fail("process.inspect", "process_not_found", proc_id, "no such process")
    a = p.attributes
    open_files = [
        {"entity_id": fid, "path": world.get(fid).attributes.get("path") if world.get(fid) else None}
        for fid in a.get("open_files", [])
        if world.get(fid) is not None
    ]
    return SimObservation.ok(
        "process.inspect",
        {
            "entity_id": p.id,
            "pid": a.get("pid"),
            "name": a.get("name"),
            "user": a.get("user"),
            "state": a.get("state"),
            "ppid": a.get("ppid"),
            "cmdline": a.get("cmdline"),
            "exe": a.get("exe"),
            "cwd": a.get("cwd"),
            "open_files": open_files,
        },
    )
