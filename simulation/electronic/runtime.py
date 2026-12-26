"""Paced, persistent experiment service; wall time never enters world dynamics."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import threading
import time
import zipfile

import psutil

from .core import Config, Op, RULE_VERSION
from ..host_privacy import public_hostname
from .storage import Store


def host_boot_id() -> str:
    """Stable for one host boot; used only for observation, never world dynamics."""
    try:
        path = Path('/proc/sys/kernel/random/boot_id')
        if path.exists():
            return path.read_text(encoding='ascii').strip()
    except OSError:
        pass
    return f"boot-{int(psutil.boot_time())}"


class WorldLock:
    """OS lock, released even on process death. Never infer ownership from a PID file."""
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.file = (directory / "run.lock").open("a+b")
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
            raise RuntimeError("this world is already open by another process") from exc

    def close(self):
        self.file.close()


class Runtime:
    def __init__(self, directory: str | Path, *, config: Config | None = None,
                 rate: float = 8, paused: bool = False, disk_limit_mb: int = 512,
                 rss_limit_mb: int = 256):
        if not 0.5 <= rate <= 32:
            raise ValueError("rate must be between 0.5 and 32 ticks/s")
        self.directory = Path(directory).resolve()
        self.ownership = WorldLock(self.directory)
        self.store = None
        try:
            self.store = Store(self.directory)
            self.world, self.resumed = self.store.load_or_create(config)
            # An exported/crashed process may contain unacknowledged controls.
            # They are operator intent for that process, not heritable world state.
            with self.store.db:
                self.store.db.execute("UPDATE requests SET status='cancelled',result='owner restarted' WHERE status='pending'")
        except BaseException:
            if self.store is not None:
                self.store.close()
            self.ownership.close()
            raise
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.rate = rate
        self.disk_limit_mb = disk_limit_mb
        self.rss_limit_mb = rss_limit_mb
        self.status = "paused" if paused else "running"
        if not self.world.programs:
            self.status = "extinct"
        self.error = ""
        self.started_at = time.time()
        self.started_tick = self.world.tick
        self.boot_id = host_boot_id()
        self.committed_tick = self.world.tick
        self.save_interval = 8
        self.samples = self.store.history()
        self.process = psutil.Process()
        self.process.cpu_percent()
        self.host = {}
        self.measure()
        self.publish()
        self.store.control(self.world, "resume_process" if self.resumed else "start_process")
        self.thread = threading.Thread(target=self._run, name="electronic-world", daemon=True)

    def start(self):
        self.thread.start()

    def publish(self):
        self.store.publish_runtime({"pid": os.getpid(), "status": self.status,
            "error": self.error, "rate": self.rate, "heartbeat": time.time(),
            "started_at": self.started_at, "committed_tick": self.committed_tick,
            "started_tick": self.started_tick, "boot_id": self.boot_id,
            "host": self.host, "resumed": self.resumed})

    def measure(self):
        cpu_times = self.process.cpu_times()
        self.host = {"rss_mb": round(self.process.memory_info().rss / 1048576, 2),
                     "cpu_percent": self.process.cpu_percent(),
                     "cpu_seconds": round(cpu_times.user + cpu_times.system, 3),
                     "disk_mb": round(self.store.disk_bytes() / 1048576, 2),
                     "free_mb": round(shutil.disk_usage(self.directory).free / 1048576),
                     "rss_limit_mb": self.rss_limit_mb,
                     "disk_limit_mb": self.disk_limit_mb,
                     "platform": os.name,
                     "hostname": public_hostname(),
                     "python": platform.python_version(),
                     "sampled_at": time.time()}
        return self.host

    def guard(self) -> bool:
        h = self.measure()
        reasons = []
        if h["rss_mb"] >= self.rss_limit_mb:
            reasons.append("进程内存达到预算")
        if h["disk_mb"] >= self.disk_limit_mb:
            reasons.append("实验数据达到磁盘配额")
        if h["free_mb"] < 256:
            reasons.append("宿主可用磁盘不足 256 MB")
        if reasons:
            self.status, self.error = "guarded", "；".join(reasons)
            return False
        return True

    def save(self):
        self.store.save(self.world)
        self.committed_tick = self.world.tick
        row = self.world.metrics()
        if self.samples and self.samples[-1]["tick"] == row["tick"]:
            self.samples[-1] = row
        else:
            self.samples.append(row)
        self.samples = self.samples[-180:]

    def _run(self):
        measured = 0.0
        while not self.stop_event.is_set():
            start = time.monotonic()
            try:
                with self.lock:
                    for rid, action, value in self.store.requests():
                        try:
                            result = self.control(action, json.loads(value))
                            self.store.finish_request(rid, "done", json.dumps(result))
                        except (ValueError, TypeError) as exc:
                            self.store.finish_request(rid, "rejected", str(exc))
                    if start - measured >= 2:
                        previous = self.status
                        ok = self.guard()
                        measured = start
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
            self.stop_event.wait(max(0.005, 1 / self.rate - (time.monotonic() - start)))

    def control(self, action: str, value=None) -> dict:
        with self.lock:
            if self.status == "error":
                raise ValueError("服务发生错误；请检查日志并重启，不能跳过失败的提交")
            if action == "pause":
                self.status = "paused" if self.world.programs else "extinct"
                self.save()
            elif action == "resume":
                if not self.world.programs:
                    raise ValueError("种群已灭绝；保留本实验，使用新目录开始独立实验")
                if not self.guard():
                    raise ValueError(self.error)
                self.error = ""
                self.status = "running"
            elif action == "speed":
                rate = float(value)
                if not 0.5 <= rate <= 32:
                    raise ValueError("速度范围为 0.5–32 tick/s")
                self.rate = rate
            elif action == "snapshot":
                self.save()
            elif action == "export":
                self.export()
            elif action == "stop":
                self.status = "stopped"
                self.save()
                self.stop_event.set()
            else:
                raise ValueError("unknown control")
            self.store.control(self.world, action, str(value) if value is not None else "")
            self.publish()
            return {"status": self.status, "tick": self.world.tick, "committed_tick": self.committed_tick}

    def state(self) -> dict:
        with self.lock:
            w = self.world
            return {"rule_version": RULE_VERSION, "status": self.status, "error": self.error,
                    "rate": self.rate, "resumed": self.resumed, "uptime": int(time.time()-self.started_at),
                    "committed_tick": self.committed_tick, "world_path": str(self.directory),
                    "config": asdict(w.config), "metrics": w.metrics(), "host": self.host,
                    "programs": [dict(asdict(p), genotype=p.genotype) for p in w.programs.values()],
                    "zones": [{"id": z, "bank": round(w.banks[z], 2), "weights": w.task_weights(z)} for z in range(w.config.zones)],
                    "events": [asdict(e) for e in reversed(w.recent)],
                    "history": self.samples, "lineage": self.store.lineage(),
                    "opcodes": {int(op): op.name for op in Op}}

    def individual(self, oid: int) -> dict | None:
        with self.lock:
            # Include newborns not yet in the committed ancestry table.
            if any(e.kind == "BIRTH" and e.organism == oid for e in self.world.pending):
                self.save()
            result = self.store.individual(oid)
            if result is not None and oid in self.world.programs:
                result["live"] = asdict(self.world.programs[oid])
            return result

    def export(self) -> Path:
        with self.lock:
            self.save()
            # Reserve space for the SQLite backup plus a worst-case ZIP, while
            # the previous ZIP may still exist. Never materialize a whole DB
            # in RAM: a near-quota world must still respect the 256 MB process cap.
            database_bytes = (self.store.db.execute('PRAGMA page_count').fetchone()[0]
                              * self.store.db.execute('PRAGMA page_size').fetchone()[0])
            reserve = database_bytes * 2 + 1048576
            if self.store.disk_bytes() + reserve > self.disk_limit_mb * 1048576:
                raise ValueError('导出暂存空间超过实验磁盘配额；检查点已保存，请先离线备份或调整配额')
            if shutil.disk_usage(self.directory).free < reserve + 256 * 1048576:
                raise ValueError('宿主磁盘不足以安全导出；检查点已保存')
            folder = self.directory / "export"
            folder.mkdir(exist_ok=True)
            backup = self.store.export(folder / "world.sqlite3")
            digest = hashlib.sha256()
            with backup.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            manifest = {"rules": RULE_VERSION, "tick": self.world.tick,
                        "fingerprint": self.world.fingerprint(), "config": asdict(self.world.config),
                        "metrics": self.world.metrics(), "host": self.host,
                        "scope": "Instruction ecology checkpoint; host is recorded in telemetry. Export does not assert adaptation or open-ended evolution.",
                        "database_sha256": digest.hexdigest()}
            path = self.directory / "experiment-export.zip"
            temp = path.with_suffix(".tmp")
            with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.write(backup, "world.sqlite3")
                archive.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
                archive.writestr("README.txt", "Copy world.sqlite3 into a NEW world directory. Start python -m simulation.electronic serve --world <directory>. The seed/config/RNG/program state are restored from the database.\n")
            os.replace(temp, path)
            backup.unlink()
            return path

    def close(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=10)
        with self.lock:
            try:
                # If a tick or transaction failed, keep the last known-good checkpoint.
                if self.status != "error":
                    self.save()
                    self.store.control(self.world, "stop_process")
                    self.status = "stopped"
                    self.publish()
            finally:
                self.store.close()
                self.ownership.close()
