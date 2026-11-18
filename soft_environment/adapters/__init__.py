"""软环境的适配器层。

- `entity_adapter` —— SoftWorldState → `ldm.world.Entity`（**单向**，Phase 2a）
- `host_monitor`     —— 真实机器读数接入（Phase 2b）

方向纪律：适配器只做**表示转换**，不驱动环境逻辑。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from soft_environment.adapters.entity_adapter import (
        FOOD_TYPE,
        ORGANISM_TYPE,
        PROCESS_TYPE,
        entity_id,
        sync,
        world_entities,
    )

_EXPORTS = frozenset({
    "FOOD_TYPE", "ORGANISM_TYPE", "PROCESS_TYPE",
    "entity_id", "sync", "world_entities",
})

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:  # PEP 562：避免导入包时拉起 ldm
    if name in _EXPORTS:
        from soft_environment.adapters import entity_adapter

        return getattr(entity_adapter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
