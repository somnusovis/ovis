"""read_file 插件:读取文本文件内容(参数 path),低风险,需 read 权限。"""

from __future__ import annotations

import os
from typing import Any

from ldm.executor.sandbox import PathForbidden, ToolError, check_path


def run(path: str, offset: int = 0, limit: int = 65536) -> dict[str, Any]:
    resolved = check_path(path)  # 沙箱内路径校验,拒绝非法路径
    if not resolved.is_file():
        raise ToolError(f"file not found: {resolved}")
    size = resolved.stat().st_size
    with open(resolved, "rb") as fh:
        fh.seek(max(0, int(offset)))
        raw = fh.read(max(1, int(limit)))
    return {
        "path": str(resolved),
        "content": raw.decode("utf-8", errors="replace"),
        "size": size,
        "offset": int(offset),
    }
