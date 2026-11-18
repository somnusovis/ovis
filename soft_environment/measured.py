"""外生输入层（Phase 4-A）：真实世界的观测 —— **记录 / 回放**。

## 为什么需要这一层

法则二要"资源是真的"：

```
真实 CPU / RAM / 磁盘 / 进程  →  Soft Environment  →  World State
```

但真实读数**天然不可复现**，而 Phase 2a 立下的硬不变量是：

```
snapshot → restore → 逐位一致
```

两者直接对撞。`pressure.py` 里那句注释就是这个冲突的历史证据：

> "`governor` 模式现在只影响压力读数，**不驱动任何生成/回收决策** ——
> 否则环境行为会随开发机的负载波动，实验无法复现。"

（补充：后来查明这句话的**前提是错的** —— `resources.pressure_multiplier`
确实拿 `pressure.cpu` 闸住生成率，所以压力从来就不只是遥测。
这正是 `governor` 至今未接线的原因，也是本模块存在的理由：
真读数只有**录进快照**才允许驱动世界。）

## 解法：把真实读数当**外生输入流**，并录进快照

```
真实 VM ──▶ 分层采样 ──▶ 本 tick 的读数 ──▶ 写进 SoftWorldState
                                              ├──▶ 世界规则吃它（法则二满足）
                                              └──▶ **进快照**
                                    restore 时**重放当时记下的读数**，
                                    而不是重新采样
```

于是同时拿到三样东西：

1. **法则二满足** —— 世界规则吃的确实是真实读数；
2. **Phase 2a 不变量保住** —— restore 重放录下的值，逐位一致；
3. **多一个能力** —— 录下来的读数可以在**任何机器上离线重放**。
   "在 8 GB VM 上录一段真实轨迹 → 搬到开发机反复分析"因此成为可能，
   这对学习 / 进化实验是必需的（否则每次对照都要重跑真机）。

## 快照的定义（用户 2026-09-21 定案）

```
Snapshot = 世界状态 + RNG + 外生输入游标
```

**不是** `Snapshot = 试图冻结整个 Linux`。
所以本模块的日志是**外部对象**，快照里只有 `measured`（本 tick 的读数）
与 `measured_cursor`（已消费数量）。

## 两个时钟必须分开（用户裁定 6）

```
墙钟：sampler 每 1s 刷一次读数（CPU/RAM）；磁盘 5s；进程 2~5s
tick：逻辑时间，**尽可能快**推进，1s 内可能跑几百个 tick
```

所以日志必须**按 tick 索引**，不是按墙钟索引：

```
很多 tick 共享同一次采样
→ 日志记的是「**每个 tick 生效的读数**」，不是「每次采样的时刻」
→ 回放才逐位精确：log[cursor] 就是那一 tick 世界吃到的值
```

## 刻意不记的东西（用户裁定 5）

```
❌ PID / inode / mtime / 真实进程时序
```

这些不可复现，一旦进世界状态就无法回放。本模块只记**聚合量与计数**
（CPU%、内存占用、磁盘占用、进程数），不记身份。
真实进程以后要成为"世界对象"，它的**观测**也必须走同一条外生输入通道。

## 方向纪律

| 禁止 | 原因 |
|---|---|
| import `bridge` / `life` | 依赖铁律（子进程测试锁着） |
| 顶层 import `psutil` | 导入包不该拉起 psutil；采样器里惰性 import |
| 用 `time.time()` 做节流判据 | 墙钟会跳变；节流用 `time.monotonic()` |
| 越界时静默返回 None | 回放取不到数据是**错误**，必须响亮地抛 |
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

# --------------------------------------------------------------------------
# 模式
# --------------------------------------------------------------------------
MEASURED_NONE = "none"          # 默认：不产生外生输入，行为与 Phase 2a 逐位一致
MEASURED_RECORD = "record"      # 采样真实机器 → 追加进日志 → 喂给世界
MEASURED_REPLAY = "replay"      # 从日志按游标读 → 喂给世界（不采样）

MEASURED_SOURCES: tuple[str, ...] = (MEASURED_NONE, MEASURED_RECORD, MEASURED_REPLAY)


# --------------------------------------------------------------------------
# 一条读数
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class MeasuredInput:
    """**一个 tick 生效的**真实世界读数。不可变。

    字段口径全部是**聚合量**，刻意不含 PID / inode / mtime / 真实时序 —— 见模块 docstring。

    `sampled_at` 是采样时的墙钟时间戳，**只作审计**，不参与任何世界规则，
    也不进指纹（见 `to_state_dict()`）。
    """

    tick: int
    cpu_pct: float              # 整机 CPU 使用率 ∈ [0,1]
    mem_used_frac: float        # ∈ [0,1]
    mem_used_mb: float
    mem_total_mb: float
    disk_used_frac: float       # ∈ [0,1]
    disk_used_gb: float
    disk_total_gb: float
    proc_count: int
    sampled_at: float = 0.0     # 墙钟；审计用

    def to_dict(self) -> dict[str, Any]:
        """**日志格式**（含 `sampled_at`）。落盘用这个。"""
        return {
            "tick": self.tick,
            "cpu_pct": round(self.cpu_pct, 6),
            "mem_used_frac": round(self.mem_used_frac, 6),
            "mem_used_mb": round(self.mem_used_mb, 3),
            "mem_total_mb": round(self.mem_total_mb, 3),
            "disk_used_frac": round(self.disk_used_frac, 6),
            "disk_used_gb": round(self.disk_used_gb, 3),
            "disk_total_gb": round(self.disk_total_gb, 3),
            "proc_count": int(self.proc_count),
            "sampled_at": round(self.sampled_at, 6),
        }

    def to_state_dict(self) -> dict[str, Any]:
        """**进指纹的格式**：不含 `sampled_at`。

        理由（裁定 6）：墙钟只负责"运行速度 / 采样节奏"，**不是世界真相**。
        把它算进指纹会让"同一段日志在两台机器上重放"产生不同指纹。
        """
        d = self.to_dict()
        d.pop("sampled_at", None)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MeasuredInput":
        return cls(
            tick=int(d["tick"]),
            cpu_pct=float(d["cpu_pct"]),
            mem_used_frac=float(d["mem_used_frac"]),
            mem_used_mb=float(d["mem_used_mb"]),
            mem_total_mb=float(d["mem_total_mb"]),
            disk_used_frac=float(d["disk_used_frac"]),
            disk_used_gb=float(d["disk_used_gb"]),
            disk_total_gb=float(d["disk_total_gb"]),
            proc_count=int(d["proc_count"]),
            sampled_at=float(d.get("sampled_at", 0.0)),
        )


# --------------------------------------------------------------------------
# 日志：按 tick 索引的外生输入流
# --------------------------------------------------------------------------
class MeasuredInputLog:
    """append-only 的外生输入流。**索引即消费位置。**

    ```
    entries[0]  ← 第 1 个被消费的读数（世界 tick=1 时吃的）
    entries[i]  ← 第 i+1 个
    cursor = n  ← 已消费 n 个；下一 tick 要吃的就是 entries[n]
    ```

    **这是外部对象，不在快照里** —— 快照只存 `cursor`。
    所以 `restore` 必须由调用方把同一份日志传回来（见 `SoftEnvironment.restore`）。

    为什么不做成"日志进快照"：百万 tick × 10 个浮点会让快照膨胀几个数量级，
    而 Phase 2a 已经证明快照体积是个真问题（Q10 就是为它做的）。
    """

    __slots__ = ("_entries",)

    def __init__(self, entries: Iterable[MeasuredInput] | None = None) -> None:
        self._entries: list[MeasuredInput] = list(entries or ())

    # ---------------- 读写 ----------------
    def append(self, m: MeasuredInput) -> MeasuredInput:
        self._entries.append(m)
        return m

    def at(self, cursor: int) -> MeasuredInput:
        """取第 `cursor` 个读数。**越界响亮地抛，不静默返回 None。**

        静默返回 None 会让"日志不够长"变成"世界悄悄退回模拟压力"——
        一个不会报错的错，正是本层要消灭的东西。
        """
        if cursor < 0:
            raise IndexError(f"measured cursor 不能为负：{cursor}")
        try:
            return self._entries[cursor]
        except IndexError:
            raise IndexError(
                f"外生输入日志不够长：需要 cursor={cursor}，只有 {len(self._entries)} 条。"
                f" replay 模式下必须提供覆盖整个运行的日志。"
            ) from None

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)

    @property
    def entries(self) -> tuple[MeasuredInput, ...]:
        return tuple(self._entries)

    # ---------------- 一致性 ----------------
    def digest(self, upto: int | None = None) -> str:
        """已消费前缀的 sha256（默认整个日志）。

        用途：`restore` 时确认"传回来的日志"确实是当初录的那一份。
        拿错日志文件会得到不同的世界轨迹，而且是**静默**的 —— 所以要能查。
        """
        n = len(self._entries) if upto is None else int(upto)
        h = hashlib.sha256()
        for m in self._entries[:n]:
            h.update(json.dumps(m.to_state_dict(), sort_keys=True,
                                separators=(",", ":")).encode("utf-8"))
            h.update(b"\n")
        return h.hexdigest()

    # ---------------- 落盘 ----------------
    def to_dicts(self) -> list[dict[str, Any]]:
        return [m.to_dict() for m in self._entries]

    @classmethod
    def from_dicts(cls, rows: Sequence[dict[str, Any]]) -> "MeasuredInputLog":
        return cls(MeasuredInput.from_dict(r) for r in rows)

    def to_jsonl(self, path: str | Path) -> Path:
        """一行一条。**不含 RNG / 世界状态**，所以它和快照是两个独立文件。"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            for m in self._entries:
                fh.write(json.dumps(m.to_dict(), sort_keys=True) + "\n")
        return p

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "MeasuredInputLog":
        rows: list[dict[str, Any]] = []
        with Path(path).open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return cls.from_dicts(rows)


# --------------------------------------------------------------------------
# 采样器（真实机器）—— 只在 record 模式用
# --------------------------------------------------------------------------
class MeasuredInputSampler:
    """真实机器读数。**分层节流**（法则十 / 裁定 6）。

    ```
    CPU / RAM   每 cpu_interval_s
    磁盘        每 disk_interval_s
    进程数      每 proc_interval_s
    ```

    节流用 `time.monotonic()`（墙钟会跳变，单调钟不会）。
    节流命中时**复用上一次的值**，只换 `tick` —— 这正是"很多 tick 共享一次采样"。

    ⚠️ 本类**只在 record 模式用**。replay 模式一个采样都不做。
    """

    def __init__(self, *, disk_path: str | Path = ".",
                 cpu_interval_s: float = 1.0,
                 disk_interval_s: float = 5.0,
                 proc_interval_s: float = 2.0) -> None:
        self.disk_path = str(disk_path)
        self.cpu_interval_s = max(0.0, float(cpu_interval_s))
        self.disk_interval_s = max(0.0, float(disk_interval_s))
        self.proc_interval_s = max(0.0, float(proc_interval_s))

        self._t_cpu = -1e18
        self._t_disk = -1e18
        self._t_proc = -1e18
        self._cpu = 0.0
        self._mem_used_mb = 0.0
        self._mem_total_mb = 0.0
        self._disk_used_gb = 0.0
        self._disk_total_gb = 0.0
        self._proc_count = 0

    # ---------------- 分层刷新 ----------------
    def _refresh_cpu_mem(self, now: float) -> None:
        import psutil

        self._cpu = min(1.0, max(0.0, psutil.cpu_percent(interval=None) / 100.0))
        vm = psutil.virtual_memory()
        self._mem_used_mb = (vm.total - vm.available) / (1024.0 * 1024.0)
        self._mem_total_mb = vm.total / (1024.0 * 1024.0)
        self._t_cpu = now

    def _refresh_disk(self, now: float) -> None:
        import psutil

        du = psutil.disk_usage(self.disk_path)
        self._disk_used_gb = du.used / (1024.0 ** 3)
        self._disk_total_gb = du.total / (1024.0 ** 3)
        self._t_disk = now

    def _refresh_proc(self, now: float) -> None:
        import psutil

        self._proc_count = len(psutil.pids())
        self._t_proc = now

    def sample(self, tick: int) -> MeasuredInput:
        """产出**本 tick 生效**的读数（必要时先按节流刷新）。"""
        now = time.monotonic()
        if now - self._t_cpu >= self.cpu_interval_s:
            self._refresh_cpu_mem(now)
        if now - self._t_disk >= self.disk_interval_s:
            self._refresh_disk(now)
        if now - self._t_proc >= self.proc_interval_s:
            self._refresh_proc(now)

        total = self._mem_total_mb or 1.0
        return MeasuredInput(
            tick=tick,
            cpu_pct=round(self._cpu, 6),
            mem_used_frac=round(min(1.0, max(0.0, self._mem_used_mb / total)), 6),
            mem_used_mb=round(self._mem_used_mb, 3),
            mem_total_mb=round(self._mem_total_mb, 3),
            disk_used_frac=round(
                min(1.0, max(0.0, self._disk_used_gb / (self._disk_total_gb or 1.0))), 6),
            disk_used_gb=round(self._disk_used_gb, 3),
            disk_total_gb=round(self._disk_total_gb, 3),
            proc_count=int(self._proc_count),
            sampled_at=time.time(),
        )


# --------------------------------------------------------------------------
# 两个源：record / replay —— 同一个接口 `next(tick, cursor)`
# --------------------------------------------------------------------------
class MeasuredInputRecorder:
    """record 模式：采样 → 追加进日志 → 返回该读数。

    `log` 由调用方持有 —— 运行结束后它就是可以搬走的"外生输入台账"。
    """

    __slots__ = ("log", "sampler")

    def __init__(self, log: MeasuredInputLog | None = None,
                 sampler: MeasuredInputSampler | None = None) -> None:
        self.log = log if log is not None else MeasuredInputLog()
        self.sampler = sampler if sampler is not None else MeasuredInputSampler()

    def next(self, tick: int, cursor: int) -> MeasuredInput:
        if cursor != len(self.log):
            # record 必须严格顺序追加，否则日志会错位
            raise ValueError(
                f"record 模式要求顺序追加：cursor={cursor}，日志长度={len(self.log)}")
        return self.log.append(self.sampler.sample(tick))


class MeasuredInputReplay:
    """replay 模式：从日志按游标读。**不采样、不写日志。**"""

    __slots__ = ("log",)

    def __init__(self, log: MeasuredInputLog) -> None:
        self.log = log

    def next(self, tick: int, cursor: int) -> MeasuredInput:
        return self.log.at(cursor)


def make_measured_source(cfg: Any, *, log: MeasuredInputLog | None = None,
                         sampler: MeasuredInputSampler | None = None):
    """按 `cfg.measured_source` 造源。返回 `None`（none 模式）/ Recorder / Replay。

    - `none`   → `None`：世界完全不做外生输入，行为与 Phase 2a 逐位一致；
    - `record` → `MeasuredInputRecorder`（日志由调用方通过 `env.measured_log` 取走）；
    - `replay` → `MeasuredInputReplay`，**必须**传 `log`，否则报 `ValueError`。

    刻意**不做**"replay 缺日志时静默退回 none"—— 那会让一次回放实验悄悄变成
    一次模拟实验，而且不报错。
    """
    mode = getattr(cfg, "measured_source", MEASURED_NONE)
    if mode == MEASURED_NONE:
        return None
    if mode == MEASURED_RECORD:
        if sampler is None:
            sampler = MeasuredInputSampler(
                disk_path=getattr(cfg, "measured_disk_path", "."),
                cpu_interval_s=getattr(cfg, "measured_cpu_interval_s", 1.0),
                disk_interval_s=getattr(cfg, "measured_disk_interval_s", 5.0),
                proc_interval_s=getattr(cfg, "measured_proc_interval_s", 2.0),
            )
        return MeasuredInputRecorder(log=log, sampler=sampler)
    if mode == MEASURED_REPLAY:
        if log is None:
            raise ValueError(
                "measured_source='replay' 必须提供 measured_log —— "
                "回放不能凭空产生外生输入")
        return MeasuredInputReplay(log)
    raise ValueError(f"未知 measured_source: {mode!r}；合法取值 {MEASURED_SOURCES}")


__all__ = [
    "MEASURED_NONE",
    "MEASURED_RECORD",
    "MEASURED_REPLAY",
    "MEASURED_SOURCES",
    "MeasuredInput",
    "MeasuredInputLog",
    "MeasuredInputRecorder",
    "MeasuredInputReplay",
    "MeasuredInputSampler",
    "make_measured_source",
]
