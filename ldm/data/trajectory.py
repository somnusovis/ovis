"""轨迹记录器(方案 2.5 / 9 节):逐步记录 TrajectoryStep,支持 JSONL 落盘。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ldm.core.schemas.trajectory import TrajectoryStep


class TrajectoryRecorder:
    """内存记录 + 可选 JSONL 追加写(每行一个 TrajectoryStep,方案 9 节格式)。"""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.records: list[TrajectoryStep] = []
        self._fh: Any = None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "a", encoding="utf-8")

    def add(self, step: TrajectoryStep) -> None:
        self.records.append(step)
        if self._fh:
            self._fh.write(json.dumps(step.to_json(), ensure_ascii=True, default=str) + "\n")
            self._fh.flush()

    def all(self) -> list[TrajectoryStep]:
        return list(self.records)

    def to_jsonl(self, path: str | Path) -> int:
        """把当前记录整体导出为 JSONL 文件,返回条数。"""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            for step in self.records:
                fh.write(json.dumps(step.to_json(), ensure_ascii=True, default=str) + "\n")
        return len(self.records)

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None
