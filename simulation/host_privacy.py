"""Sanitised host identity for persistent records.

Public artefacts must never carry the real hostname or user name.  A stable
pseudonym keeps cross-session records comparable without revealing the
machine: ``host-<12 hex>`` is a truncated SHA-256 of the node name.
"""
from __future__ import annotations

import platform
from typing import Any

import hashlib


def public_hostname(node: str | None = None) -> str:
    """Return the pseudonymous host label (never the raw hostname)."""
    raw = platform.node() if node is None else node
    if not raw:
        return "<host>"
    return "host-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def redact_sensitive(value: Any) -> Any:
    """Deep-copy ``value`` with host/user identifiers replaced.

    Keys named hostname/user/username are replaced by pseudonyms; strings
    that look like home-directory paths lose the user segment.  Dictionary
    contents that are not identifiers are returned unchanged in shape.
    """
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
        if value.startswith("/home/") or value.startswith("C:\\Users\\") or value.startswith("C:/Users/"):
            return "<path>"
        return value
    return value
