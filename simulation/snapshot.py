"""快照存储 —— 落盘、恢复、配额控制。

配额来自计划 §4.2：`max_snapshots = 20 / 实验`，超出后删最旧的。
Phase 0 实测 `pickle(LifeEnv)` = 5.8 KB，所以快照本身**不是**磁盘压力来源；
但配额仍然要硬性存在 —— 否则一次长跑就能堆出上千个文件。
"""

from __future__ import annotations

import pickle
from pathlib import Path

from soft_environment.config import SoftEnvConfig
from soft_environment.environment import SoftEnvironment


class SnapshotStore:
    """把快照写到 `<root>/snapshot/` 下，文件名带 tick 便于二分查找。"""

    def __init__(self, root: str | Path, max_snapshots: int = 20):
        self.root = Path(root)
        self.dir = self.root / "snapshot"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_snapshots = max_snapshots

    def path_for(self, tick: int) -> Path:
        return self.dir / f"tick_{tick:08d}.pkl"

    def save(self, env: SoftEnvironment, tick: int | None = None) -> Path:
        t = env.state.tick if tick is None else tick
        p = self.path_for(t)
        p.write_bytes(env.snapshot())
        self.prune()
        return p

    def load(self, path: str | Path,
             cfg: SoftEnvConfig | None = None) -> SoftEnvironment:
        return SoftEnvironment.restore(Path(path).read_bytes(), cfg=cfg)

    def list(self) -> list[Path]:
        """按 tick 升序。"""
        return sorted(self.dir.glob("tick_*.pkl"))

    def latest(self) -> Path | None:
        items = self.list()
        return items[-1] if items else None

    def prune(self) -> list[Path]:
        """保留最新 `max_snapshots` 个，返回被删除的路径。"""
        items = self.list()
        removed: list[Path] = []
        while len(items) > self.max_snapshots:
            victim = items.pop(0)
            victim.unlink(missing_ok=True)
            removed.append(victim)
        return removed

    def total_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.list())

    def stats(self) -> dict[str, float]:
        items = self.list()
        sizes = [p.stat().st_size for p in items]
        return {
            "count": len(items),
            "total_bytes": sum(sizes),
            "avg_bytes": round(sum(sizes) / len(sizes), 1) if sizes else 0.0,
            "max_bytes": max(sizes) if sizes else 0,
        }


def snapshot_bytes(env: SoftEnvironment) -> int:
    """只测量、不落盘。基线实验用。"""
    return len(env.snapshot())


__all__ = ["SnapshotStore", "snapshot_bytes"]
