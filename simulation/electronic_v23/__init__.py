"""OVIS electronic substrate v2.

This package is intentionally isolated from :mod:`simulation.electronic`.
There is no in-place checkpoint upgrade between rule versions.
"""

RULE_VERSION = "electronic-substrate-2.3"
SCHEMA_VERSION = 2
STORE_FORMAT = "ovis-electronic-v23"

__all__ = ["RULE_VERSION", "SCHEMA_VERSION", "STORE_FORMAT"]
