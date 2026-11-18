"""Terminal-first entry points; run has no duration limit and opens no network port."""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import signal
import sqlite3
import sys

from .core import Config, World
from .runtime import Runtime
from .tui import Reader, request, watch


def execute(args):
    if args.command == 'tui' and (not sys.stdin.isatty() or not sys.stdout.isatty()):
        raise RuntimeError('tui requires an interactive terminal; use run or watch --once')
    config = Config(**json.loads(Path(args.config).read_text(encoding="utf-8"))) if args.config else None
    runtime = Runtime(args.world, config=config, rate=args.rate, paused=args.paused,
                      disk_limit_mb=args.disk_limit_mb, rss_limit_mb=args.rss_limit_mb)
    def stop(*_):
        runtime.stop_event.set()
    signal.signal(signal.SIGINT, stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, stop)
    runtime.start()
    try:
        if args.command == "tui":
            watch(Path(args.world), owner=runtime)
        else:
            print(f"OVIS 常驻电子生命世界：{runtime.directory}", flush=True)
            print(f"恢复运行={runtime.resumed}；tick={runtime.world.tick}；无结束时刻；无网络监听", flush=True)
            while not runtime.stop_event.wait(30):
                with runtime.lock:
                    m = runtime.world.metrics()
                    print(f"tick={m['tick']} 存活={m['alive']} 世代={m['max_generation']} 类型={m['genotypes']} 状态={runtime.status}", flush=True)
                    if runtime.status == "error":
                        raise RuntimeError(runtime.error)
    finally:
        runtime.close()


def inspect(args):
    uri = Path(args.database).resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        row = db.execute("SELECT fingerprint,payload FROM checkpoints ORDER BY tick DESC LIMIT 1").fetchone()
    if row is None:
        raise ValueError("database has no checkpoint")
    world = World.restore(json.loads(row[1]))
    if world.fingerprint() != row[0]:
        raise ValueError("checkpoint checksum mismatch")
    print(json.dumps({"fingerprint": row[0], "metrics": world.metrics(), "config": asdict(world.config)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description="OVIS 电子生命／常驻终端观测站")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ('run', 'tui'):
        p = sub.add_parser(name, help="持续运行" if name=='run' else "运行并打开终端控制")
        p.add_argument("--world", default="runs/electronic/first-world")
        p.add_argument("--rate", type=float, default=8)
        p.add_argument("--disk-limit-mb", type=int, default=512, help="实验目录配额（MB）")
        p.add_argument("--rss-limit-mb", type=int, default=256, help="进程内存保护线（MB）")
        p.add_argument("--paused", action="store_true")
        p.add_argument("--config", help="JSON configuration; must match an existing world")
        p.set_defaults(func=execute)
    p = sub.add_parser("watch", help="连接运行中的世界（q 只退出观察器）")
    p.add_argument("--world", default="runs/electronic/first-world")
    p.add_argument("--once", action="store_true", help="print one plain-text frame")
    p.add_argument("--page", type=int, choices=range(1,10), default=1)
    p.set_defaults(func=lambda a: watch(Path(a.world), once=a.once, page=a.page))
    p = sub.add_parser("control", help="向本地世界进程发送控制请求")
    p.add_argument("action", choices=('pause','resume','snapshot','export','stop','speed'))
    p.add_argument("value", nargs="?", type=float)
    p.add_argument("--world", default="runs/electronic/first-world")
    p.set_defaults(func=lambda a: print(f"Queued request #{request(Path(a.world), a.action, a.value)}"))
    p = sub.add_parser("inspect", help="校验保存或导出的数据库，不推进世界")
    p.add_argument("database")
    p.set_defaults(func=inspect)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
