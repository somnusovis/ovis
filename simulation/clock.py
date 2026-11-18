"""仿真时钟。

Phase 2a 只需要两件事：
  - 单调递增的 tick 计数（**权威时间**，快照里存的就是它）；
  - 墙上时间与速率，用于"这次实验跑了多久 / 每秒多少 tick"。

刻意不引入逻辑时钟 / 事件时间 / 多速率调度 —— 那是 Phase 5（dispatcher）的事。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class TickClock:
    """极简 tick 时钟。"""

    start_tick: int = 0
    _t0: float = field(default_factory=time.perf_counter, init=False)
    _ticks_done: int = field(default=0, init=False)

    def advance(self, n: int = 1) -> int:
        self._ticks_done += n
        return self.start_tick + self._ticks_done

    @property
    def ticks_done(self) -> int:
        return self._ticks_done

    @property
    def elapsed_s(self) -> float:
        return time.perf_counter() - self._t0

    @property
    def ticks_per_s(self) -> float:
        e = self.elapsed_s
        return self._ticks_done / e if e > 0 else 0.0

    def stats(self) -> dict[str, float]:
        return {
            "ticks": self._ticks_done,
            "elapsed_s": round(self.elapsed_s, 3),
            "ticks_per_s": round(self.ticks_per_s, 1),
        }


__all__ = ["TickClock"]
