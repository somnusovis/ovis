"""Persistent, resource-bounded owner process for electronic substrate v2."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import threading
import time
import zipfile

import psutil

from . import RULE_VERSION, SCHEMA_VERSION, STORE_FORMAT
from .core import Config
from ..host_privacy import public_hostname
from .storage import StoreV2


def host_boot_id() -> str:
    try:
        path = Path("/proc/sys/kernel/random/boot_id")
        if path.exists():
            return path.read_text(encoding="ascii").strip()
    except OSError:
        pass
    return f"boot-{int(psutil.boot_time())}"


class WorldLockV2:
    """One OS-level owner; the lock is released automatically on process death."""

    def __init__(self, directory: Path):
        self._closed = False
        directory.mkdir(parents=True, exist_ok=True)
        self.file = (directory / "run-v23.lock").open("a+b")
        self.file.seek(0, 2)
        if self.file.tell() == 0:
            self.file.write(b"0")
            self.file.flush()
        self.file.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.file.close()
            raise RuntimeError("this v2.3 world is already open by another process") from exc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.file.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_UN)
        finally:
            self.file.close()


class RuntimeV2:
    def __init__(
        self,
        directory: str | Path,
        *,
        config: Config | None = None,
        rate: float = 4,
        paused: bool = False,
        disk_limit_mb: int = 4096,
        rss_limit_mb: int = 768,
    ):
        if (not isinstance(rate, (int, float)) or isinstance(rate, bool)
                or not math.isfinite(float(rate)) or not 0.25 <= float(rate) <= 32):
            raise ValueError("rate must be between 0.25 and 32 ticks/s")
        for name, value in (("disk_limit_mb", disk_limit_mb), ("rss_limit_mb", rss_limit_mb)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.directory = Path(directory).resolve()
        self.ownership = WorldLockV2(self.directory)
        self.store: StoreV2 | None = None
        try:
            self.store = StoreV2(self.directory)
            self.world, self.resumed = self.store.load_or_create(config)
            if self.resumed:
                # The loaded fingerprint has already been checked.  Repair
                # only accepted float drift in memory; the prior checkpoint
                # stays immutable and the next save records the adjustment.
                self.world.reconcile_credit_rounding()
            desired_status = self.store.desired_status()
            with self.store.db:
                self.store.db.execute(
                    "UPDATE requests SET status='cancelled',result='owner restarted' "
                    "WHERE status='pending'"
                )
        except BaseException:
            if self.store is not None:
                self.store.close()
            self.ownership.close()
            raise
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.rate = float(rate)
        self.disk_limit_mb = disk_limit_mb
        self.rss_limit_mb = rss_limit_mb
        self.status = ("paused" if paused else
                       desired_status if desired_status is not None else "running")
        if not self.world.programs:
            self.status = "extinct"
        elif self.status in ("paused", "guarded"):
            self.store.set_desired_status(self.status)
        elif desired_status is None:
            self.store.set_desired_status("running")
        self.error = ""
        self.started_at = time.time()
        self.started_tick = self.world.tick
        self.boot_id = host_boot_id()
        self.committed_tick = self.world.tick
        self.save_interval = max(1, int(getattr(self.world.config, "checkpoint_interval", 8)))
        self.samples = self.store.history()
        self.process = psutil.Process()
        self.process.cpu_percent()
        self.host: dict = {}
        self.measure()
        self.publish()
        self.store.control(self.world, "resume_process" if self.resumed else "start_process")
        self.thread = threading.Thread(target=self._run, name="electronic-v23-world", daemon=True)
        self._started = False
        self._closed = False

    def start(self) -> None:
        if self._closed:
            raise RuntimeError("v2.3 runtime is closed")
        if self._started:
            raise RuntimeError("v2.3 runtime has already been started")
        self._started = True
        self.thread.start()

    def measure(self) -> dict:
        cpu_times = self.process.cpu_times()
        self.host = {
            "rss_mb": round(self.process.memory_info().rss / 1048576, 2),
            "cpu_percent": self.process.cpu_percent(),
            "cpu_seconds": round(cpu_times.user + cpu_times.system, 3),
            "disk_mb": round(self.store.disk_bytes() / 1048576, 2),
            "free_mb": round(shutil.disk_usage(self.directory).free / 1048576),
            "rss_limit_mb": self.rss_limit_mb,
            "disk_limit_mb": self.disk_limit_mb,
            "platform": os.name,
            "hostname": public_hostname(),
            "python": platform.python_version(),
            "sampled_at": time.time(),
        }
        return self.host

    def publish(self) -> None:
        self.store.publish_runtime({
            "pid": os.getpid(),
            "status": self.status,
            "error": self.error,
            "rate": self.rate,
            "heartbeat": time.time(),
            "started_at": self.started_at,
            "committed_tick": self.committed_tick,
            "started_tick": self.started_tick,
            "boot_id": self.boot_id,
            "host": self.host,
            "resumed": self.resumed,
            "rules": RULE_VERSION,
            "schema": SCHEMA_VERSION,
        })

    def guard(self) -> bool:
        host = self.measure()
        reasons = []
        if host["rss_mb"] >= self.rss_limit_mb:
            reasons.append("进程内存达到预算")
        if host["disk_mb"] >= self.disk_limit_mb:
            reasons.append("实验数据达到磁盘配额")
        if host["free_mb"] < 512:
            reasons.append("宿主可用磁盘不足 512 MB")
        if reasons:
            if self.status != "guarded":
                self.store.set_desired_status("guarded")
            self.status = "guarded"
            self.error = "；".join(reasons)
            return False
        return True

    def save(self) -> None:
        self.world.reconcile_credit_rounding()
        self.store.save(self.world)
        self.committed_tick = self.world.tick
        row = self.world.metrics()
        if self.samples and self.samples[-1].get("tick") == row.get("tick"):
            self.samples[-1] = row
        else:
            self.samples.append(row)
        self.samples = self.samples[-180:]

    def _run(self) -> None:
        measured = 0.0
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                with self.lock:
                    for request_id, action, value in self.store.requests():
                        try:
                            result = self.control(action, json.loads(value))
                            self.store.finish_request(request_id, "done", json.dumps(result))
                        except (ValueError, TypeError) as exc:
                            self.store.finish_request(request_id, "rejected", str(exc))
                    if started - measured >= 2:
                        previous = self.status
                        ok = self.guard()
                        measured = started
                        if not ok and previous != "guarded":
                            self.save()
                            self.store.control(self.world, "resource_guard", self.error)
                        self.publish()
                    if self.status == "running":
                        self.world.step()
                        if self.world.tick % self.save_interval == 0:
                            self.save()
                        if not self.world.programs:
                            self.status = "extinct"
                            self.save()
                            self.store.control(self.world, "extinction", "No automatic reseeding")
            except Exception as exc:
                with self.lock:
                    self.status = "error"
                    self.error = f"{type(exc).__name__}: {exc}"
                    try:
                        self.publish()
                    except Exception:
                        pass
            self.stop_event.wait(max(0.005, 1 / self.rate - (time.monotonic() - started)))

    def control(self, action: str, value=None) -> dict:
        with self.lock:
            if self._closed:
                raise RuntimeError("v2.3 runtime is closed")
            if self.status == "error":
                raise ValueError("v2.3 服务发生错误；不能跳过失败提交")
            if action == "pause":
                self.status = "paused" if self.world.programs else "extinct"
                self.save()
                if self.world.programs:
                    self.store.set_desired_status("paused")
            elif action == "resume":
                if not self.world.programs:
                    raise ValueError("种群已灭绝；请在新目录启动独立实验")
                if not self.guard():
                    raise ValueError(self.error)
                self.error = ""
                self.status = "running"
                self.store.set_desired_status("running")
            elif action == "speed":
                try:
                    rate = float(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError("速度需要数值，范围为 0.25–32 tick/s") from exc
                if not math.isfinite(rate) or not 0.25 <= rate <= 32:
                    raise ValueError("速度范围为 0.25–32 tick/s")
                self.rate = rate
            elif action == "snapshot":
                self.save()
            elif action == "export":
                self.export()
            elif action == "stop":
                self.status = "stopped"
                self.save()
                self.store.set_desired_status("paused")
                self.stop_event.set()
            else:
                raise ValueError("unknown control")
            self.store.control(self.world, action, str(value) if value is not None else "")
            self.publish()
            return {
                "status": self.status,
                "tick": self.world.tick,
                "committed_tick": self.committed_tick,
            }

    def state(self) -> dict:
        with self.lock:
            return {
                "rules": RULE_VERSION,
                "schema": SCHEMA_VERSION,
                "status": self.status,
                "error": self.error,
                "rate": self.rate,
                "resumed": self.resumed,
                "uptime": int(time.time() - self.started_at),
                "committed_tick": self.committed_tick,
                "world_path": str(self.directory),
                "config": asdict(self.world.config),
                "metrics": self.world.metrics(),
                "host": self.host,
                "snapshot": self.world.snapshot(),
                "history": self.samples,
                "lineage": self.store.lineage(),
            }

    def export(self) -> Path:
        with self.lock:
            self.save()
            page_count = self.store.db.execute("PRAGMA page_count").fetchone()[0]
            page_size = self.store.db.execute("PRAGMA page_size").fetchone()[0]
            database_bytes = page_count * page_size
            reserve = database_bytes * 2 + 1048576
            if self.store.disk_bytes() + reserve > self.disk_limit_mb * 1048576:
                raise ValueError("导出暂存空间超过 v2.3 实验磁盘配额")
            if shutil.disk_usage(self.directory).free < reserve + 512 * 1048576:
                raise ValueError("宿主磁盘不足以安全导出 v2.3 世界")
            folder = self.directory / "export"
            folder.mkdir(exist_ok=True)
            backup = self.store.export(folder / StoreV2.filename)
            sha = hashlib.sha256()
            with backup.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    sha.update(chunk)
            manifest = {
                "format": STORE_FORMAT,
                "schema": SCHEMA_VERSION,
                "rules": RULE_VERSION,
                "tick": self.world.tick,
                "fingerprint": self.world.fingerprint(),
                "config": asdict(self.world.config),
                "metrics": self.world.metrics(),
                "host": self.host,
                "database_sha256": sha.hexdigest(),
                "scope": "Engineered v2.3 electronic substrate; not proof of open-ended evolution.",
            }
            path = self.directory / "experiment-v23-export.zip"
            temp = path.with_suffix(".tmp")
            try:
                if temp.exists():
                    temp.unlink()
                with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
                    archive.write(backup, StoreV2.filename)
                    archive.writestr(
                        "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False)
                    )
                    archive.writestr(
                        "README.txt",
                        "Restore only with python -m simulation.electronic_v23 in a new v2.3 directory.\n",
                    )
                os.replace(temp, path)
                return path
            finally:
                if temp.exists():
                    temp.unlink()
                if backup.exists():
                    backup.unlink()

    def close(self) -> None:
        if self._closed:
            return
        self.stop_event.set()
        if self._started and self.thread.is_alive():
            self.thread.join(timeout=30)
        if self.thread.is_alive():
            raise RuntimeError("v2.3 world thread did not stop; storage remains open")
        with self.lock:
            if self._closed:
                return
            self._closed = True
            try:
                if self.status != "error":
                    self.save()
                    self.store.control(self.world, "stop_process")
                    self.status = "stopped"
                    self.publish()
            finally:
                try:
                    self.store.close()
                finally:
                    self.ownership.close()


Runtime = RuntimeV2
WorldLock = WorldLockV2
