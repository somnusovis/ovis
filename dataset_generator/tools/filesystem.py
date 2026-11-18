"""filesystem.* 模拟工具:list / stat / read。"""

from __future__ import annotations

from typing import Any

from dataset_generator.schema import SimObservation
from dataset_generator.world.state import KnownView, SyntheticWorld, can_enter_dir, can_read_file

DEFAULT_LIMIT = 4096


def tool_list(world: SyntheticWorld, view: KnownView, decision: dict[str, Any], agent_user: str) -> SimObservation:
    dir_id = decision["target_id"]
    d = world.get(dir_id)
    if d is None or d.type != "directory":
        return SimObservation.fail("filesystem.list", "file_not_found", dir_id, "no such directory")
    attrs = d.attributes
    if not can_enter_dir(agent_user, str(attrs.get("owner", "root")), int(attrs.get("mode", 0o755))):
        return SimObservation.fail("filesystem.list", "permission_denied", dir_id, "directory not listable")
    if attrs.get("huge"):
        return SimObservation.fail("filesystem.list", "timeout", dir_id, "directory too large to list")
    entries = []
    for child in sorted(world.children(dir_id), key=lambda e: str(e.attributes.get("name", ""))):
        entries.append(
            {
                "name": child.attributes.get("name"),
                "type": child.type,
                "size": child.attributes.get("size"),
                "entity_id": child.id,
            }
        )
    return SimObservation.ok(
        "filesystem.list",
        {"path": attrs.get("path"), "dir_entity_id": dir_id, "count": len(entries), "entries": entries},
    )


def tool_stat(world: SyntheticWorld, view: KnownView, decision: dict[str, Any], agent_user: str) -> SimObservation:
    target_id = decision["target_id"]
    e = world.get(target_id)
    if e is None or e.type not in ("file", "directory"):
        return SimObservation.fail("filesystem.stat", "file_not_found", target_id, "no such file")
    a = e.attributes
    return SimObservation.ok(
        "filesystem.stat",
        {
            "entity_id": e.id,
            "type": e.type,
            "path": a.get("path"),
            "name": a.get("name"),
            "size": a.get("size"),
            "mode": a.get("mode"),
            "owner": a.get("owner"),
            "modified": a.get("modified"),
        },
    )


def tool_read(world: SyntheticWorld, view: KnownView, decision: dict[str, Any], agent_user: str) -> SimObservation:
    file_id = decision["target_id"]
    args = decision.get("arguments") or {}
    offset = args.get("offset", 0)
    limit = args.get("limit", DEFAULT_LIMIT)
    if offset < 0 or limit <= 0 or limit > 65536:
        return SimObservation.fail("filesystem.read", "invalid_arguments", file_id, "bad offset/limit")
    f = world.get(file_id)
    if f is None or f.type != "file":
        return SimObservation.fail("filesystem.read", "file_not_found", file_id, "no such file")
    a = f.attributes
    if not can_read_file(agent_user, str(a.get("owner", "root")), int(a.get("mode", 0o644))):
        return SimObservation.fail("filesystem.read", "permission_denied", file_id, "file not readable")
    content = str(a.get("content", ""))
    size = int(a.get("size", len(content)))
    window = content[offset: offset + limit]
    return SimObservation.ok(
        "filesystem.read",
        {
            "entity_id": file_id,
            "path": a.get("path"),
            "size": size,
            "offset": offset,
            "limit": limit,
            "content": window,
            "truncated": offset + limit < size,
        },
    )
