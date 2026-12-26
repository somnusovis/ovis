"""Privacy helpers for anything that leaves the machine (LLM prompts, exports).

Same contract as ``simulation/host_privacy.py`` but kept local to ``ldm`` so
the historical line does not depend on the simulation package.
"""
from __future__ import annotations

import hashlib
import platform
from typing import Any


def public_hostname(node: str | None = None) -> str:
    raw = platform.node() if node is None else node
    if not raw:
        return "<host>"
    return "host-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def redact_sensitive(value: Any) -> Any:
    """Return a copy with hostname/user identifiers and home paths masked."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if lowered in ("hostname", "host", "node"):
                out[key] = public_hostname(str(item)) if item else "<host>"
            elif lowered in ("user", "username", "owner", "login"):
                out[key] = "<user>" if item else None
            else:
                out[key] = redact_sensitive(item)
        return out
    if isinstance(value, list):
        return [redact_sensitive(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_sensitive(item) for item in value)
    if isinstance(value, str):
        if (value.startswith("/home/") or value.startswith("C:\\Users\\")
                or value.startswith("C:/Users/")):
            return "<path>"
        return value
    return value
