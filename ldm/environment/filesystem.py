"""Filesystem Collector:扫描当前工作目录结构(限制深度与条目数)。"""

from __future__ import annotations

import os
from typing import Any

from ldm.core.protocols.collector import Collector


class FilesystemCollector(Collector):
    name = "filesystem"

    def __init__(self, cwd: str | None = None, depth: int = 1, max_entries: int = 500):
        self.cwd = cwd
        self.depth = max(1, depth)
        self.max_entries = max_entries

    def collect(self) -> dict[str, Any]:
        cwd = os.path.abspath(self.cwd or os.getcwd())
        files: list[str] = []
        try:
            self._scan(cwd, cwd, files, depth_left=self.depth)
        except OSError:
            pass
        return {"cwd": cwd, "files": files}

    def _scan(self, root: str, base: str, out: list[str], depth_left: int) -> None:
        if len(out) >= self.max_entries or depth_left <= 0:
            return
        try:
            entries = sorted(os.scandir(base), key=lambda e: e.name)
        except OSError:
            return
        for entry in entries:
            if len(out) >= self.max_entries:
                out.append("...(truncated)")
                return
            rel = os.path.relpath(entry.path, root).replace(os.sep, "/")
            if entry.is_dir(follow_symlinks=False):
                out.append(rel + "/")
                if depth_left > 1:
                    self._scan(root, entry.path, out, depth_left - 1)
            else:
                out.append(rel)
