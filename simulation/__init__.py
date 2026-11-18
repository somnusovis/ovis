"""simulation —— 仿真层（Digital Organism）。

Phase 2a 只有：时钟 / 快照存储 / 引擎 / CLI。

**命名纪律**：本层的 tick 调度器叫 `dispatcher.py`（Phase 5 新增），
**不叫 `scheduler.py`** —— 那是 `ldm/agent/scheduler.py` 的名字，
而它是**任务队列**调度器，语义完全不同。别混。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from simulation.clock import TickClock
    from simulation.engine import EngineConfig, SimulationEngine, verify_restore
    from simulation.snapshot import SnapshotStore

_EXPORTS = frozenset({
    "EngineConfig", "SimulationEngine", "SnapshotStore", "TickClock", "verify_restore",
})

__all__ = sorted(_EXPORTS)

_SUBMODULES = {
    "EngineConfig": "simulation.engine",
    "SimulationEngine": "simulation.engine",
    "verify_restore": "simulation.engine",
    "SnapshotStore": "simulation.snapshot",
    "TickClock": "simulation.clock",
}


def __getattr__(name: str) -> Any:  # PEP 562
    if name in _EXPORTS:
        import importlib

        return getattr(importlib.import_module(_SUBMODULES[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(globals()))
