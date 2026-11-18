"""Command line entry points for the isolated electronic-life v2.4 world."""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import signal
import sqlite3
import sys

from . import RULE_VERSION, SCHEMA_VERSION, STORE_FORMAT
from .core import Config, World
from .phenotype import morphology_id
from .runtime import RuntimeV2
from .tui import request, watch


def _config(path: str | None) -> Config | None:
    if path is None:
        return None
    return Config(**json.loads(Path(path).read_text(encoding="utf-8")))


def execute(args: argparse.Namespace) -> None:
    if args.command == "tui" and (not sys.stdin.isatty() or not sys.stdout.isatty()):
        raise RuntimeError("tui 需要交互终端；非交互检查请用 watch --once")
    runtime = RuntimeV2(
        args.world,
        config=_config(args.config),
        rate=args.rate,
        paused=args.paused,
        disk_limit_mb=args.disk_limit_mb,
        rss_limit_mb=args.rss_limit_mb,
    )

    def stop(*_) -> None:
        runtime.stop_event.set()

    signal.signal(signal.SIGINT, stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, stop)
    runtime.start()
    try:
        if args.command == "tui":
            watch(Path(args.world), owner=runtime)
        else:
            print(f"OVIS v2.4 常驻电子生命世界：{runtime.directory}", flush=True)
            print(
                f"恢复运行={runtime.resumed}；tick={runtime.world.tick}；"
                "无预设结束时刻；无网络监听",
                flush=True,
            )
            while not runtime.stop_event.wait(30):
                with runtime.lock:
                    metrics = runtime.world.metrics()
                    print(
                        f"tick={metrics['tick']} 存活={metrics['alive']} "
                        f"世代={metrics['max_generation']} 代码型={metrics['genotypes']} "
                        f"包={metrics['queued_packets']} 状态={runtime.status}",
                        flush=True,
                    )
                    if runtime.status == "error":
                        raise RuntimeError(runtime.error)
    finally:
        runtime.close()


def inspect(args: argparse.Namespace) -> None:
    path = Path(args.database).resolve()
    uri = path.as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        metadata = dict(db.execute("SELECT key,value FROM metadata"))
        row = db.execute(
            "SELECT tick,fingerprint,payload FROM checkpoints ORDER BY tick DESC LIMIT 1"
        ).fetchone()
    if row is None:
        raise ValueError("数据库没有 v2.4 检查点")
    if metadata.get("format") != STORE_FORMAT:
        raise ValueError("数据库不是 OVIS v2.4 格式")
    world = World.restore(json.loads(row[2]))
    if world.fingerprint() != row[1]:
        raise ValueError("v2.4 检查点 SHA256 不匹配")
    metrics = world.metrics()
    forms = {morphology_id(program.code) for program in world.programs.values()}
    accounted = (
        metrics["credits"] + metrics["packet_credits"]
        + metrics["credits_spent"] + metrics["credits_lost"]
    )
    result = {
        "format": STORE_FORMAT,
        "schema": SCHEMA_VERSION,
        "rules": RULE_VERSION,
        "tick": row[0],
        "fingerprint": row[1],
        "alive": metrics["alive"],
        "genotypes": metrics["genotypes"],
        "heredity_types": metrics["heredity_types"],
        "morphologies": len(forms),
        "max_generation": metrics["max_generation"],
        "queued_packets": metrics["queued_packets"],
        "credit_ledger_error": round(
            world.initial_credits + world.credits_issued - accounted, 9
        ),
        "config": asdict(world.config),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="OVIS v2.4 电子生命／中文终端观测站")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "tui"):
        item = sub.add_parser(name, help="持续运行" if name == "run" else "运行并打开终端")
        item.add_argument("--world", default="runs/electronic-v24/dev")
        item.add_argument("--config", help="JSON 配置；恢复时必须与原配置相同")
        item.add_argument("--rate", type=float, default=8)
        item.add_argument("--disk-limit-mb", type=int, default=1024)
        item.add_argument("--rss-limit-mb", type=int, default=512)
        item.add_argument("--paused", action="store_true")
        item.set_defaults(func=execute)

    item = sub.add_parser("watch", help="连接运行中的 v2.4 世界；q 只退出观察器")
    item.add_argument("--world", default="runs/electronic-v24/dev")
    item.add_argument("--once", action="store_true", help="输出一帧纯文本")
    item.add_argument("--page", type=int, choices=range(1, 10), default=1)
    item.set_defaults(func=lambda a: watch(Path(a.world), once=a.once, page=a.page))

    item = sub.add_parser("control", help="通过 SQLite 向本机 v2.4 世界发送控制请求")
    item.add_argument("action", choices=("pause", "resume", "snapshot", "export", "stop", "speed"))
    item.add_argument("value", nargs="?", type=float)
    item.add_argument("--world", default="runs/electronic-v24/dev")
    item.set_defaults(
        func=lambda a: print(f"请求 #{request(Path(a.world), a.action, a.value)} 已排队")
    )

    item = sub.add_parser("inspect", help="只读校验 v2.4 数据库，不推进世界")
    item.add_argument("database")
    item.set_defaults(func=inspect)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
