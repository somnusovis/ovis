"""Runtime 原语：PID 管理、状态心跳、资源预算闸门（Phase 2c）。

**这里没有任何 shell。** 全部逻辑在 Python 里，可单测。
`scripts/run.sh` 只做转发（`exec python -m simulation.launcher "$@"`）。

## 为什么 PID 管理要这么小心

计划 §14 Phase 2c 的硬约束：

> launcher **只能管理自己启动的进程**。不能根据"CPU 高"或者"Python 进程"
> 这种模糊条件乱杀进程。

所以停止一个环境之前必须过**三道核对**：

```
① pid 文件里记的 pid 还活着吗
② 这个 pid 的 cmdline 里同时有 `simulation` 和 这个 env_id 吗
③ 这个 pid 的进程创建时间与 pid 文件里记的一致吗
```

三道全过才允许发信号。任何一道不过 → **拒绝**并报原因，绝不"猜着杀"。

第③道是关键：pid 会被操作系统复用。只看 cmdline 的话，
一个恰好也叫 `simulation` 的无关进程会被误杀。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUNTIME_DIR = PROJECT_ROOT / "runs" / "runtime"
ENVS_DIR = PROJECT_ROOT / "runs" / "environments"
CONFIGS_DIR = PROJECT_ROOT / "configs" / "environments"

# 单环境 RSS 的保守估算（MB）。用于启动前的预算闸门。
# 实测依据：Phase 0 RSS 基线 —— bare python 23.2 MB，+numpy 34.1，+psutil ~40。
# 软环境本体（population 1~32）额外 +0.2 MB，可忽略；
# 真正的开销是解释器 + 常驻依赖，所以按 90 MB 估。
DEFAULT_PER_ENV_MB = 90.0

# 留给系统 + Governor 的保留量（MB）。
DEFAULT_RESERVE_MB = 700.0


# --------------------------------------------------------------------------
# 路径
# --------------------------------------------------------------------------
def pid_path(env_id: str, runtime_dir: Path | None = None) -> Path:
    return (runtime_dir or RUNTIME_DIR) / f"{env_id}.pid"


def status_path(env_id: str, runtime_dir: Path | None = None) -> Path:
    return (runtime_dir or RUNTIME_DIR) / f"{env_id}.status.json"


def env_dir(env_id: str, envs_dir: Path | None = None) -> Path:
    return (envs_dir or ENVS_DIR) / env_id


def env_log_path(env_id: str, envs_dir: Path | None = None) -> Path:
    return env_dir(env_id, envs_dir) / "process.log"


# --------------------------------------------------------------------------
# 启动计划（预算闸门）
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class StartupPlan:
    """启动前的资源核算结果。

    `ok=False` 时 launcher **必须拒绝**，并打印 `safe_limit` 与估算依据 ——
    这是计划 §14 Phase 2c 的硬约束（`requested > safe_limit` 必须拒绝）。
    """

    requested: int
    available_mb: float
    reserve_mb: float
    per_env_mb: float
    safe_limit: int
    ok: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_startup(
    requested: int,
    available_mb: float,
    per_env_mb: float = DEFAULT_PER_ENV_MB,
    reserve_mb: float = DEFAULT_RESERVE_MB,
) -> StartupPlan:
    """算出最多能安全启动几个环境。

    口径：

    ```
    usable     = max(0, available_mb - reserve_mb)
    safe_limit = floor(usable / per_env_mb)
    ok         = requested <= safe_limit
    ```

    刻意**保守**：宁可少起，不要起爆。8 GB 的机器上
    `available ≈ 7000`、`reserve = 700`、`per_env = 90` → `safe_limit ≈ 70`，
    但真正的限制会是磁盘（trajectory 日志），见 §20.3。
    """
    if per_env_mb <= 0:
        raise ValueError("per_env_mb 必须为正")
    usable = max(0.0, available_mb - reserve_mb)
    safe_limit = int(usable // per_env_mb)
    if requested <= safe_limit:
        return StartupPlan(requested, available_mb, reserve_mb, per_env_mb,
                           safe_limit, True, "")
    return StartupPlan(
        requested, available_mb, reserve_mb, per_env_mb, safe_limit, False,
        f"requested={requested} > safe_limit={safe_limit}"
        f"（可用 {available_mb:.0f} MB − 保留 {reserve_mb:.0f} MB"
        f" = {usable:.0f} MB，单环境估 {per_env_mb:.0f} MB）",
    )


def available_memory_mb() -> float:
    """当前可用内存（MB）。psutil 不可用时回退到 os.sysconf / 返回 0。"""
    try:
        import psutil

        return psutil.virtual_memory().available / (1024 * 1024)
    except Exception:  # pragma: no cover - 只在极端环境下走到
        try:
            pages = os.sysconf("SC_AVPHYS_PAGES")
            size = os.sysconf("SC_PAGE_SIZE")
            return pages * size / (1024 * 1024)
        except Exception:
            return 0.0


# --------------------------------------------------------------------------
# PID 文件
# --------------------------------------------------------------------------
@dataclass
class PidRecord:
    """pid 文件内容。`create_time` 用于防止 pid 复用误杀。"""

    env_id: str
    pid: int
    create_time: float
    started_at: float
    config: str = ""
    argv: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PidRecord":
        return cls(
            env_id=d["env_id"], pid=int(d["pid"]),
            create_time=float(d.get("create_time", 0.0)),
            started_at=float(d.get("started_at", 0.0)),
            config=d.get("config", ""),
            argv=list(d.get("argv", [])),
        )


def write_pid(env_id: str, pid: int, create_time: float,
              config: str = "", argv: list[str] | None = None,
              runtime_dir: Path | None = None) -> PidRecord:
    """写 pid 文件。**返回写进去的 PidRecord**（调用方通常需要它）。"""
    p = pid_path(env_id, runtime_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = PidRecord(env_id=env_id, pid=pid, create_time=create_time,
                    started_at=time.time(), config=config, argv=argv or [])
    p.write_text(json.dumps(rec.to_dict(), ensure_ascii=False, indent=1),
                 encoding="utf-8")
    return rec


def read_pid(env_id: str, runtime_dir: Path | None = None) -> PidRecord | None:
    p = pid_path(env_id, runtime_dir)
    if not p.exists():
        return None
    try:
        return PidRecord.from_dict(json.loads(p.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, KeyError, ValueError):
        return None


def remove_pid(env_id: str, runtime_dir: Path | None = None) -> bool:
    p = pid_path(env_id, runtime_dir)
    if p.exists():
        p.unlink()
        return True
    return False


# --------------------------------------------------------------------------
# 进程身份核对（**三道核对**，见模块 docstring）
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ProcessCheck:
    alive: bool
    ours: bool
    reason: str
    cmdline: str = ""
    create_time: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_process(rec: PidRecord) -> ProcessCheck:
    """核对一个 pid 是不是**我们自己启动的那个环境进程**。"""
    try:
        import psutil
    except Exception:  # pragma: no cover
        return ProcessCheck(False, False, "psutil 不可用，拒绝操作")

    try:
        proc = psutil.Process(rec.pid)
    except Exception:
        return ProcessCheck(False, False, "进程不存在")

    try:
        if not proc.is_running():
            return ProcessCheck(False, False, "进程已退出")
    except Exception:
        return ProcessCheck(False, False, "进程状态不可读")

    try:
        cmdline_parts = proc.cmdline()
    except Exception:
        cmdline_parts = []
    cmdline = " ".join(cmdline_parts)

    # ① cmdline 必须同时含 simulation 与 env_id
    if "simulation" not in cmdline:
        return ProcessCheck(True, False, f"cmdline 不含 simulation：{cmdline!r}", cmdline)
    if rec.env_id not in cmdline:
        return ProcessCheck(True, False, f"cmdline 不含 env_id={rec.env_id}：{cmdline!r}", cmdline)

    # ② 创建时间必须与记录一致（防 pid 复用）
    try:
        ct = float(proc.create_time())
    except Exception:
        return ProcessCheck(True, False, "创建时间不可读", cmdline)

    if rec.create_time and abs(ct - rec.create_time) > 1.0:
        return ProcessCheck(
            True, False,
            f"创建时间不匹配（记录 {rec.create_time:.3f} vs 实际 {ct:.3f}）"
            " —— pid 可能已被复用，拒绝操作",
            cmdline, ct,
        )

    return ProcessCheck(True, True, "核对通过", cmdline, ct)


def terminate(rec: PidRecord, timeout_s: float = 10.0) -> tuple[bool, str]:
    """优雅停止一个**已核对通过**的进程。

    只发 `terminate()`（SIGTERM 语义），超时后才 `kill()`。
    调用方**必须**先过 `check_process()`。
    """
    chk = check_process(rec)
    if not chk.ours:
        return False, chk.reason

    import psutil

    try:
        proc = psutil.Process(rec.pid)
        proc.terminate()
        try:
            proc.wait(timeout=timeout_s)
        except psutil.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
        return True, "已停止"
    except Exception as exc:  # pragma: no cover
        return False, f"停止失败：{exc}"


# --------------------------------------------------------------------------
# 状态心跳文件
# --------------------------------------------------------------------------
def atomic_write_text(path: Path, text: str, retries: int = 8) -> None:
    """原子写文本：先写 `.tmp` 再 rename。

    ## 为什么必须带重试（Windows 实测踩过）

    Windows 上 `os.replace()` 在目标文件**正被另一个进程打开**时会直接抛
    `PermissionError: [WinError 5] 拒绝访问`。而这里的读写双方天然并发：

    ```
    子进程  每 heartbeat tick 写 status 文件
    launcher `status` 命令随时读它
    ```

    实测后果很严重 —— `status` 一读，子进程的 status 写就崩，
    **整个环境进程直接退出**（异常在 tick 循环里，没有兜底）。
    所以重试不是"保险起见"，是必须的。

    最后一次仍失败就**直接覆盖写**（放弃原子性）：
    写一个可能被读到一半的 JSON，也远好过让环境进程死掉 ——
    读侧有 `read_status()` 的 JSONDecodeError 兜底。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    for attempt in range(retries):
        try:
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(0.02 * (attempt + 1))
        except OSError:
            time.sleep(0.02 * (attempt + 1))
    # 兜底：放弃原子性，直接写
    path.write_text(text, encoding="utf-8")


def write_status(env_id: str, payload: dict[str, Any],
                 runtime_dir: Path | None = None) -> Path:
    """**原子写**：先写临时文件再 rename，避免 status 读到半个 JSON。"""
    p = status_path(env_id, runtime_dir)
    atomic_write_text(p, json.dumps(payload, ensure_ascii=False, indent=1))
    return p


def read_status(env_id: str, runtime_dir: Path | None = None) -> dict[str, Any] | None:
    p = status_path(env_id, runtime_dir)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def remove_status(env_id: str, runtime_dir: Path | None = None) -> bool:
    p = status_path(env_id, runtime_dir)
    if p.exists():
        p.unlink()
        return True
    return False


def process_rss_mb(pid: int | None = None) -> float:
    """读某个进程的 RSS（MB）。pid=None → 当前进程。"""
    try:
        import psutil

        proc = psutil.Process(pid) if pid is not None else psutil.Process()
        return proc.memory_info().rss / (1024 * 1024)
    except Exception:
        return 0.0


# --------------------------------------------------------------------------
# 环境发现
# --------------------------------------------------------------------------
def discover_configs(configs_dir: Path | None = None) -> list[Path]:
    """扫描 `configs/environments/*.yaml`（自动发现，不写死环境清单）。"""
    d = configs_dir or CONFIGS_DIR
    if not d.exists():
        return []
    return sorted(p for p in d.glob("*.yaml") if p.is_file())


def known_env_ids(runtime_dir: Path | None = None) -> list[str]:
    """runtime 目录里出现过的环境 id（按 pid 文件）。"""
    d = runtime_dir or RUNTIME_DIR
    if not d.exists():
        return []
    return sorted(p.stem for p in d.glob("*.pid"))


__all__ = [
    "CONFIGS_DIR",
    "DEFAULT_PER_ENV_MB",
    "DEFAULT_RESERVE_MB",
    "ENVS_DIR",
    "PROJECT_ROOT",
    "RUNTIME_DIR",
    "PidRecord",
    "ProcessCheck",
    "StartupPlan",
    "atomic_write_text",
    "available_memory_mb",
    "check_process",
    "discover_configs",
    "env_dir",
    "env_log_path",
    "known_env_ids",
    "pid_path",
    "plan_startup",
    "process_rss_mb",
    "read_pid",
    "read_status",
    "remove_pid",
    "remove_status",
    "status_path",
    "terminate",
    "write_pid",
    "write_status",
]
