"""OVIS electronic substrate v2.

This package is intentionally isolated from :mod:`simulation.electronic`.
There is no in-place checkpoint upgrade between rule versions.
"""

RULE_VERSION = "electronic-substrate-2.4"
SCHEMA_VERSION = 3
STORE_FORMAT = "ovis-electronic-v24"

__all__ = ["RULE_VERSION", "SCHEMA_VERSION", "STORE_FORMAT"]
