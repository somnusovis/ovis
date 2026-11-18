"""世界状态存储模块(方案 3.2 / 7 节):实体/关系建模 + SQLite 持久化 + 快照 Diff。"""

from ldm.world.manager import StateManager
from ldm.world.store import SqliteStateStore

__all__ = ["SqliteStateStore", "StateManager"]
