"""list_dir 插件:列出目录内容(参数 path/depth/max_entries),低风险,需 read 权限。"""

from __future__ import annotations

import os
from typing import Any

from ldm.executor.sandbox import PathForbidden, ToolError, check_path


def run(path: str = ".", depth: int = 1, max_entries: int = 500) -> dict[str, Any]:
    resolved = check_path(path)
    if not resolved.is_dir():
        raise ToolError(f"directory not found: {resolved}")
    depth = max(1, min(int(depth), 3))
    max_entries = max(1, min(int(max_entries), 2000))
    entries: list[dict[str, Any]] = []

    def scan(base: str, level: int) -> None:
        if len(entries) >= max_entries or level > depth:
            return
        try:
            with os.scandir(base) as it:
                rows = [
                    (
                        entry.name,
                        entry.is_dir(follow_symlinks=False),
                        None if entry.is_dir(follow_symlinks=False) else entry.stat().st_size,
                    )
                    for entry in sorted(it, key=lambda e: e.name)
                ]
        except OSError as exc:
            raise ToolError(f"cannot scan {base}: {exc}") from exc
        for name, is_dir, size in rows:
            if len(entries) >= max_entries:
                return
            if is_dir:
                entries.append({"name": name, "type": "dir", "size": None})
                if level < depth:
                    scan(os.path.join(base, name), level + 1)
            else:
                entries.append({"name": name, "type": "file", "size": size})

    scan(str(resolved), 1)
    return {"path": str(resolved), "entries": entries, "count": len(entries)}
