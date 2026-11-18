"""Resource Governor —— 硬预算的守门人（Phase 1）。

## 定位

按裁定：**Governor 优先级高于生态行为**，8 GB / 80–100 GB 是硬预算。
它不属于生物，也不属于 Brain —— 它是实验的**基础设施**。

## 第一阶段为什么只"观察 + 告警"

自动 kill 会让 Governor 自己变成一个新的不确定变量：实验里出现的行为差异，
分不清是"生物适应了环境"还是"Governor 顺手杀了一批"。

所以本阶段只做三件事：**采样 / 分级 / 记录**。
`enforce=False` 时 `step()` **不产生任何副作用**（除写日志），这一点有单测守着。

## 策略阶梯（声明完整，执行留到基线确定之后）

```
监测 → 压力状态 → 策略选择
├─ NORMAL      继续
├─ WARNING     限制新资源（food spawn / process spawn / 限繁殖）
├─ CRITICAL    暂停繁殖 + 降低 tick rate
├─ EMERGENCY   清理 sandbox 进程
└─ HARD_LIMIT  暂停实验（存 snapshot）
```

**kill 是倒数第二级，不是 CPU 超阈值后的第一反应。**
这样 8 GB 才真正是"资源生态"，而不是一个简单的 watchdog。

## 硬边界（不可越过的红线）

Governor 只能处理**软环境自己创建、自己标记的 sandbox process**。

```
Soft Environment → 自己的 Process Pool → 阈值 → kill → EnvironmentEvent
```

**绝不**能碰 `sshd` / `systemd` / 数据库 / VM 服务这类真实基础设施。
因此本模块**不提供**任何"按名字/按 pid 杀任意进程"的接口 —— 结构性保证，不是靠自觉。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------
# 压力等级
# --------------------------------------------------------------------------
class Level(IntEnum):
    """压力等级。数值可比较，取各维度最大值即为总体等级。"""

    NORMAL = 0
    WARNING = 1
    CRITICAL = 2
    EMERGENCY = 3
    HARD_LIMIT = 4

    @property
    def label(self) -> str:
        return self.name


#: 每个等级对应的**声明式**策略。第一阶段不执行，仅记录，供人工对照。
POLICY_LADDER: dict[Level, str] = {
    Level.NORMAL: "继续（continue）",
    Level.WARNING: "限制新资源：下调 food spawn / process spawn，限制繁殖",
    Level.CRITICAL: "暂停繁殖 + 降低 tick rate",
    Level.EMERGENCY: "清理 sandbox 进程（仅限软环境自建进程池）",
    Level.HARD_LIMIT: "暂停实验：存 snapshot，等待人工介入",
}


# --------------------------------------------------------------------------
# 阈值
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Thresholds:
    """全部阈值参数化 —— 第一版按经验值给，上机实测后收敛。

    注意：这里的比例阈值是**机器整体**的口径。8 GB VM 上，RAM 阈值应结合
    `ecosystem_budget_mb` 一起看（见 `eco_*` 三项）——因为"整机还剩 2 GB"
    和"生态自己吃了 2 GB"是两件事，后者才是我们真正要控制的。
    """

    # CPU（占整机比例）
    cpu_warn: float = 0.70
    cpu_crit: float = 0.85
    cpu_emergency: float = 0.95

    # 内存（占整机比例）
    ram_warn: float = 0.70
    ram_crit: float = 0.80
    ram_emergency: float = 0.90
    ram_hard: float = 0.95

    # swap 增长速度（MB/s）—— 比 swap 绝对量更能反映"正在崩"
    swap_growth_warn: float = 1.0
    swap_growth_crit: float = 8.0

    # 磁盘（占挂载点比例）
    disk_warn: float = 0.70
    disk_crit: float = 0.85
    disk_hard: float = 0.95

    # 进程数（整机）
    proc_warn: int = 400
    proc_crit: int = 700

    # 生态自身 RSS / ecosystem_budget_mb —— 最直接的一条
    eco_warn: float = 0.60
    eco_crit: float = 0.80
    eco_hard: float = 0.95


@dataclass
class GovernorConfig:
    thresholds: Thresholds = field(default_factory=Thresholds)
    ecosystem_budget_mb: int = 2048
    disk_path: str = str(PROJECT_ROOT)
    enforce: bool = False          # ★ 第一阶段必须为 False
    log_path: str = str(PROJECT_ROOT / "runs" / "governor.jsonl")


# --------------------------------------------------------------------------
# 采样
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Snapshot:
    """一次资源采样。字段与裁定要求逐项对应。"""

    tick: int
    ts: float
    # —— 裁定要求记录的 7 项 ——
    cpu_pct: float                 # 0~1
    rss_mb: float                  # 本进程（生态）RSS
    mem_available_mb: float        # 整机可用内存
    swap_used_mb: float
    process_count: int
    disk_used_gb: float
    disk_free_gb: float
    # —— 派生量 ——
    ram_used_mb: float
    ram_total_mb: float
    ram_used_frac: float
    disk_used_frac: float
    swap_growth_mb_s: float        # 相对上次采样的增长速率
    eco_budget_used_frac: float    # rss_mb / ecosystem_budget_mb

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _own_rss_mb() -> float:
    """本进程 RSS。优先用 OS 计数器（不引第三方），失败才退到 psutil。"""
    try:
        if os.name == "nt":
            import ctypes
            import ctypes.wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.wintypes.DWORD),
                    ("PageFaultCount", ctypes.wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            f = ctypes.windll.kernel32.K32GetProcessMemoryInfo
            f.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(_PMC),
                          ctypes.wintypes.DWORD]
            f.restype = ctypes.wintypes.BOOL
            c = _PMC()
            c.cb = ctypes.sizeof(c)
            if f(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return c.WorkingSetSize / 1048576
        else:
            with open("/proc/self/status", encoding="ascii") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return float(line.split()[1]) / 1024
    except Exception:  # noqa: BLE001
        pass
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / 1048576
    except Exception:  # noqa: BLE001
        return 0.0


# --------------------------------------------------------------------------
# Governor
# --------------------------------------------------------------------------
class Governor:
    """采样 → 分级 → 记录。第一阶段**不做任何动作**。"""

    def __init__(self, cfg: GovernorConfig | None = None):
        self.cfg = cfg or GovernorConfig()
        self.tick = 0
        self._prev_swap_mb: float | None = None
        self._prev_ts: float | None = None
        self._history: list[dict[str, Any]] = []
        try:
            import psutil

            self._psutil = psutil
            psutil.cpu_percent(interval=None)      # 首次调用是 0.0，先预热
        except ImportError:                         # pragma: no cover
            self._psutil = None

    # ---------------- 采样 ----------------
    def sample(self) -> Snapshot:
        if self._psutil is None:                    # pragma: no cover
            raise RuntimeError("Governor 需要 psutil；请 pip install psutil")
        p = self._psutil

        now = time.time()
        vm = p.virtual_memory()
        sw = p.swap_memory()
        du = p.disk_usage(self.cfg.disk_path)
        cpu = p.cpu_percent(interval=None) / 100.0
        rss = _own_rss_mb()

        swap_used_mb = sw.used / 1048576
        if self._prev_swap_mb is not None and self._prev_ts is not None:
            dt = max(1e-6, now - self._prev_ts)
            growth = (swap_used_mb - self._prev_swap_mb) / dt
        else:
            growth = 0.0
        self._prev_swap_mb, self._prev_ts = swap_used_mb, now

        return Snapshot(
            tick=self.tick,
            ts=round(now, 3),
            cpu_pct=round(cpu, 4),
            rss_mb=round(rss, 1),
            mem_available_mb=round(vm.available / 1048576, 1),
            swap_used_mb=round(swap_used_mb, 1),
            process_count=len(p.pids()),
            disk_used_gb=round(du.used / 1024**3, 2),
            disk_free_gb=round(du.free / 1024**3, 2),
            ram_used_mb=round((vm.total - vm.available) / 1048576, 1),
            ram_total_mb=round(vm.total / 1048576, 1),
            ram_used_frac=round((vm.total - vm.available) / vm.total, 4) if vm.total else 0.0,
            disk_used_frac=round(du.used / du.total, 4) if du.total else 0.0,
            swap_growth_mb_s=round(growth, 3),
            eco_budget_used_frac=round(rss / self.cfg.ecosystem_budget_mb, 4),
        )

    # ---------------- 分级 ----------------
    def classify(self, s: Snapshot) -> tuple[Level, list[str]]:
        """返回 (总体等级, 触发原因列表)。总体等级 = 各维度最大值。"""
        t = self.cfg.thresholds
        reasons: list[str] = []
        lvl = Level.NORMAL

        def bump(level: Level, reason: str) -> None:
            nonlocal lvl
            if level > lvl:
                lvl = level
            reasons.append(f"{level.label}: {reason}")

        # CPU
        if s.cpu_pct >= t.cpu_emergency:
            bump(Level.EMERGENCY, f"cpu {s.cpu_pct:.0%} ≥ {t.cpu_emergency:.0%}")
        elif s.cpu_pct >= t.cpu_crit:
            bump(Level.CRITICAL, f"cpu {s.cpu_pct:.0%} ≥ {t.cpu_crit:.0%}")
        elif s.cpu_pct >= t.cpu_warn:
            bump(Level.WARNING, f"cpu {s.cpu_pct:.0%} ≥ {t.cpu_warn:.0%}")

        # 内存（整机）
        if s.ram_used_frac >= t.ram_hard:
            bump(Level.HARD_LIMIT, f"ram {s.ram_used_frac:.0%} ≥ {t.ram_hard:.0%}")
        elif s.ram_used_frac >= t.ram_emergency:
            bump(Level.EMERGENCY, f"ram {s.ram_used_frac:.0%} ≥ {t.ram_emergency:.0%}")
        elif s.ram_used_frac >= t.ram_crit:
            bump(Level.CRITICAL, f"ram {s.ram_used_frac:.0%} ≥ {t.ram_crit:.0%}")
        elif s.ram_used_frac >= t.ram_warn:
            bump(Level.WARNING, f"ram {s.ram_used_frac:.0%} ≥ {t.ram_warn:.0%}")

        # 生态自身预算（最直接的一条）
        if s.eco_budget_used_frac >= t.eco_hard:
            bump(Level.HARD_LIMIT,
                 f"生态 RSS {s.rss_mb} MB 达预算 {t.eco_hard:.0%}")
        elif s.eco_budget_used_frac >= t.eco_crit:
            bump(Level.CRITICAL,
                 f"生态 RSS {s.rss_mb} MB 达预算 {t.eco_crit:.0%}")
        elif s.eco_budget_used_frac >= t.eco_warn:
            bump(Level.WARNING,
                 f"生态 RSS {s.rss_mb} MB 达预算 {t.eco_warn:.0%}")

        # swap 增长
        if s.swap_growth_mb_s >= t.swap_growth_crit:
            bump(Level.CRITICAL,
                 f"swap 增长 {s.swap_growth_mb_s:.1f} MB/s ≥ {t.swap_growth_crit}")
        elif s.swap_growth_mb_s >= t.swap_growth_warn:
            bump(Level.WARNING,
                 f"swap 增长 {s.swap_growth_mb_s:.1f} MB/s ≥ {t.swap_growth_warn}")

        # 磁盘
        if s.disk_used_frac >= t.disk_hard:
            bump(Level.HARD_LIMIT, f"disk {s.disk_used_frac:.0%} ≥ {t.disk_hard:.0%}")
        elif s.disk_used_frac >= t.disk_crit:
            bump(Level.CRITICAL, f"disk {s.disk_used_frac:.0%} ≥ {t.disk_crit:.0%}")
        elif s.disk_used_frac >= t.disk_warn:
            bump(Level.WARNING, f"disk {s.disk_used_frac:.0%} ≥ {t.disk_warn:.0%}")

        # 进程数
        if s.process_count >= t.proc_crit:
            bump(Level.CRITICAL, f"processes {s.process_count} ≥ {t.proc_crit}")
        elif s.process_count >= t.proc_warn:
            bump(Level.WARNING, f"processes {s.process_count} ≥ {t.proc_warn}")

        return lvl, reasons

    # ---------------- 单步 ----------------
    def step(self) -> dict[str, Any]:
        """采样 + 分级 + 记录。`enforce=False` 时**无任何副作用**（除写日志）。"""
        s = self.sample()
        level, reasons = self.classify(s)
        reading: dict[str, Any] = {
            "tick": s.tick,
            "level": level.label,
            "level_value": int(level),
            "reasons": reasons,
            "policy": POLICY_LADDER[level],
            "enforced": False,          # 第一阶段恒为 False
            **s.to_dict(),
        }
        self._history.append(reading)
        self._append_log(reading)
        self.tick += 1
        return reading

    def _append_log(self, reading: dict[str, Any]) -> None:
        path = Path(self.cfg.log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(reading, ensure_ascii=False) + "\n")

    # ---------------- 查询 ----------------
    @property
    def history(self) -> list[dict[str, Any]]:
        return list(self._history)

    def summary(self) -> dict[str, Any]:
        if not self._history:
            return {"samples": 0}
        levels = [r["level_value"] for r in self._history]
        rss = [r["rss_mb"] for r in self._history]
        return {
            "samples": len(self._history),
            "peak_level": Level(max(levels)).label,
            "peak_rss_mb": max(rss),
            "avg_rss_mb": round(sum(rss) / len(rss), 1),
            "peak_ram_used_frac": max(r["ram_used_frac"] for r in self._history),
            "peak_cpu_pct": max(r["cpu_pct"] for r in self._history),
            "peak_process_count": max(r["process_count"] for r in self._history),
            "enforce": self.cfg.enforce,
            "ecosystem_budget_mb": self.cfg.ecosystem_budget_mb,
        }


# --------------------------------------------------------------------------
# CLI —— 观察模式
# --------------------------------------------------------------------------
def _main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Resource Governor（观察模式）")
    ap.add_argument("--duration", type=float, default=15.0, help="观察时长（秒）")
    ap.add_argument("--interval", type=float, default=1.0, help="采样间隔（秒）")
    ap.add_argument("--budget-mb", type=int, default=2048, help="生态内存预算（MB）")
    ap.add_argument("--disk-path", default=str(PROJECT_ROOT))
    ap.add_argument("--log", default=str(PROJECT_ROOT / "runs" / "governor.jsonl"))
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--enforce", action="store_true",
                    help="启用策略执行（**第一阶段不要开**）")
    args = ap.parse_args(argv[1:])

    cfg = GovernorConfig(
        ecosystem_budget_mb=args.budget_mb,
        disk_path=args.disk_path,
        log_path=args.log,
        enforce=args.enforce,
    )
    gov = Governor(cfg)

    print(f"Governor 观察模式　预算 {cfg.ecosystem_budget_mb} MB　"
          f"enforce={cfg.enforce}　时长 {args.duration}s　间隔 {args.interval}s")
    if cfg.enforce:
        print("  ⚠️ enforce=True —— 第一阶段不应开启，策略会真的生效")
    print()
    print(f"{'t':>3} {'level':<11} {'cpu':>6} {'ram':>6} {'avail':>8} "
          f"{'swap':>7} {'proc':>5} {'disk':>6} {'ecoRSS':>7}  原因")
    print("-" * 110)

    t_end = time.time() + args.duration
    try:
        while time.time() < t_end:
            r = gov.step()
            print(f"{r['tick']:>3} {r['level']:<11} {r['cpu_pct']:>5.0%} "
                  f"{r['ram_used_frac']:>5.0%} {r['mem_available_mb']:>7.0f}M "
                  f"{r['swap_used_mb']:>6.0f}M {r['process_count']:>5} "
                  f"{r['disk_used_frac']:>5.0%} {r['rss_mb']:>6.0f}M  "
                  f"{'; '.join(r['reasons']) if r['reasons'] else '-'}")
            time.sleep(max(0.0, args.interval - (time.time() % args.interval)))
    except KeyboardInterrupt:
        print("\n(中断)")

    print()
    print(json.dumps(gov.summary(), ensure_ascii=False, indent=1))
    if not args.no_log:
        print(f"\n日志: {cfg.log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(__import__("sys").argv))
