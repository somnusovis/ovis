"""Environment Manager / Launcher（Phase 2c）。

```
VM
├── 1 个 Resource Governor        ← VM 级，唯一（计划 §17.5）
├── 1 个 Environment Manager      ← 本模块
└── N 个独立 Soft Environment     ← 独立 Python 进程
```

## 使用

```bash
./scripts/run.sh up                      # 自动发现 configs/environments/*.yaml 全部启动
./scripts/run.sh up --count 2            # 只起前 2 个；超过 safe_limit 则拒绝
./scripts/run.sh up --profile debug      # 覆盖成 Debug Mode
./scripts/run.sh status                  # ENV / PID / STATUS / TICK / RSS 表
./scripts/run.sh logs baseline           # 看某个环境的 process.log
./scripts/run.sh restart baseline        # 只重启它，不牵动其他环境
./scripts/run.sh down                    # 全部停止
./scripts/run.sh clean                   # 清 runtime 目录（不动实验数据）
./scripts/run.sh batch --count 8         # 8 个独立 seed 的批量实验
```

## 三条硬约束（计划 §14 Phase 2c）

1. **只管理自己启动的进程** —— 停止前过 `runtime.check_process()` 三道核对；
   任何一道不过就**拒绝**，绝不按"CPU 高 / 是 Python"这类模糊条件杀。
2. **启动前过预算闸门** —— `requested > safe_limit` 必须拒绝并打印估算依据。
3. **逻辑在 Python 里，不在 shell 里** —— `run.sh` 只做转发，可单测。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from simulation import runtime as rt
from simulation.config_loader import (
    EnvSpec,
    batch_specs,
    dump_spec,
    load_all,
    load_spec,
)
from simulation.engine import EngineConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SPECS_DIR = rt.RUNTIME_DIR / "specs"

# 两种运行模式（计划 §14 Phase 2c）。
# 语义：**只覆盖"怎么跑"，不覆盖"世界是什么"** —— 世界参数永远来自 YAML。
PROFILES: dict[str, dict[str, Any]] = {
    "fast": {
        "tick_interval": 0.0,
        "trajectory_every": 10,
        "snapshot_every": 0,
        "write_events": False,
        "write_trajectory": False,
    },
    "debug": {
        "tick_interval": 0.2,
        "trajectory_every": 1,
        "snapshot_every": 200,
        "write_events": True,
        "write_trajectory": True,
    },
}


def apply_profile(spec: EnvSpec, profile: str) -> EnvSpec:
    """把运行模式覆盖到规格上。**只动运行参数，不动世界参数。**"""
    if profile not in PROFILES:
        raise ValueError(f"未知 profile：{profile}（可选 {sorted(PROFILES)}）")
    p = PROFILES[profile]
    spec.tick_interval = float(p["tick_interval"])
    spec.engine = EngineConfig(
        out_dir=spec.engine.out_dir,
        snapshot_every=int(p["snapshot_every"]),
        max_snapshots=spec.engine.max_snapshots,
        write_events=bool(p["write_events"]),
        write_population=spec.engine.write_population,
        write_metrics=spec.engine.write_metrics,
        write_trajectory=bool(p["write_trajectory"]),
        trajectory_every=int(p["trajectory_every"]),
    )
    return spec


# --------------------------------------------------------------------------
# 启动
# --------------------------------------------------------------------------
def _child_argv(spec: EnvSpec, spec_path: Path, status_path: Path) -> list[str]:
    """子进程命令行。

    `-u` 是必须的：子进程的 stdout 被重定向到文件，Python 会切成**块缓冲**，
    于是 `process.log` 在进程结束前一直是空的 —— 那样 `logs` 命令就没意义了。
    """
    return [
        sys.executable, "-u", "-m", "simulation.cli", "run",
        "--config", str(spec_path),
        "--env-id", spec.env_id,
        "--status-file", str(status_path),
        "--heartbeat-every", str(spec.heartbeat_every),
        "--tick-interval", str(spec.tick_interval),
    ]


def start_one(spec: EnvSpec, runtime_dir: Path, envs_dir: Path,
              specs_dir: Path, verbose: bool = True) -> rt.PidRecord | None:
    """启动一个环境进程，记录 PID。返回 PidRecord（失败返回 None）。"""
    # 已经在跑就不重复起
    existing = rt.read_pid(spec.env_id, runtime_dir)
    if existing is not None:
        chk = rt.check_process(existing)
        if chk.ours:
            if verbose:
                print(f"[manager] {spec.env_id} 已在运行（pid={existing.pid}），跳过")
            return existing
        # 核对不过 → 清掉陈旧 pid 文件（**不杀进程**）
        if verbose:
            print(f"[manager] {spec.env_id} 的 pid 文件陈旧（{chk.reason}），清理")
        rt.remove_pid(spec.env_id, runtime_dir)

    spec_path = dump_spec(spec, specs_dir / f"{spec.env_id}.yaml")
    status_path = rt.status_path(spec.env_id, runtime_dir)
    log_path = rt.env_log_path(spec.env_id, envs_dir)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    argv = _child_argv(spec, spec_path, status_path)
    logfh = log_path.open("a", encoding="utf-8", buffering=1)
    child_env = dict(os.environ)
    child_env["PYTHONUNBUFFERED"] = "1"      # 双保险：即使 -u 被改掉也不会静默块缓冲
    try:
        proc = subprocess.Popen(
            argv,
            cwd=str(PROJECT_ROOT),
            stdout=logfh,
            stderr=subprocess.STDOUT,
            env=child_env,
            start_new_session=(os.name != "nt"),
            creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP
                           if os.name == "nt" else 0),
        )
    except Exception as exc:
        logfh.close()
        print(f"[manager] {spec.env_id} 启动失败：{exc}", file=sys.stderr)
        return None

    logfh.close()          # 子进程已持有自己的句柄
    try:
        create_time = _create_time(proc.pid)
    except Exception:
        create_time = 0.0

    rec = rt.write_pid(spec.env_id, proc.pid, create_time,
                       config=str(spec_path), argv=argv,
                       runtime_dir=runtime_dir)
    if verbose:
        print(f"[manager] starting {spec.env_id}  pid={proc.pid}  "
              f"log={_display(log_path)}")
    return rec


def _display(path: Path) -> str:
    """尽量显示相对路径；不在项目内就显示绝对路径（**不许抛异常**）。

    踩过坑：`Path.relative_to()` 在路径不属于该前缀时抛 ValueError，
    而测试/自定义 `--envs-dir` 完全可能把日志放到项目外。
    """
    try:
        return str(Path(path).relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _create_time(pid: int) -> float:
    try:
        import psutil

        return float(psutil.Process(pid).create_time())
    except Exception:
        return 0.0


# --------------------------------------------------------------------------
# 停止
# --------------------------------------------------------------------------
def stop_one(env_id: str, runtime_dir: Path, verbose: bool = True) -> bool:
    rec = rt.read_pid(env_id, runtime_dir)
    if rec is None:
        if verbose:
            print(f"[manager] {env_id} 没有 pid 文件，跳过")
        return False

    chk = rt.check_process(rec)
    if not chk.ours:
        # **拒绝**：核对不过绝不杀
        print(f"[manager] 拒绝停止 {env_id}：{chk.reason}", file=sys.stderr)
        rt.remove_pid(env_id, runtime_dir)
        return False

    ok, msg = rt.terminate(rec)
    if verbose:
        print(f"[manager] {'stopped' if ok else 'FAILED'} {env_id} "
              f"(pid={rec.pid}) {msg}")
    if ok:
        rt.remove_pid(env_id, runtime_dir)
        rt.remove_status(env_id, runtime_dir)
    return ok


# --------------------------------------------------------------------------
# 状态
# --------------------------------------------------------------------------
def collect_status(runtime_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for env_id in rt.known_env_ids(runtime_dir):
        rec = rt.read_pid(env_id, runtime_dir)
        status = rt.read_status(env_id, runtime_dir) or {}
        if rec is None:
            rows.append({"env_id": env_id, "pid": 0, "state": "NO_PID",
                         "tick": 0, "rss_mb": 0.0, "level": "-", "note": ""})
            continue
        chk = rt.check_process(rec)
        if chk.ours:
            state = "RUNNING"
        elif chk.alive:
            state = "MISMATCH"
        else:
            state = "STOPPED"
        rss = rt.process_rss_mb(rec.pid) if chk.alive else 0.0
        rows.append({
            "env_id": env_id,
            "pid": rec.pid,
            "state": state,
            "tick": int(status.get("tick", 0)),
            "rss_mb": round(rss or float(status.get("rss_mb", 0.0)), 1),
            "level": status.get("pressure_level", "-"),
            "note": "" if chk.ours else chk.reason,
        })
    return rows


def format_status(rows: list[dict[str, Any]]) -> str:
    lines = [
        f"{'ENV':<12}{'PID':>8}  {'STATUS':<10}{'TICK':>10}{'RSS':>10}  {'LEVEL':<10}NOTE",
        "-" * 78,
    ]
    total = 0.0
    for r in rows:
        lines.append(
            f"{r['env_id']:<12}{r['pid']:>8}  {r['state']:<10}"
            f"{r['tick']:>10}{r['rss_mb']:>9.1f}M  {r['level']:<10}{r['note']}"
        )
        total += float(r["rss_mb"])
    lines.append("")
    lines.append(f"TOTAL RSS: {total:.0f} MB")
    avail = rt.available_memory_mb()
    if avail > 0:
        lines.append(f"VM MEMORY: {avail:.0f} MB available "
                     f"（单环境估 {rt.DEFAULT_PER_ENV_MB:.0f} MB，"
                     f"保留 {rt.DEFAULT_RESERVE_MB:.0f} MB）")
        plan = rt.plan_startup(len(rows), avail)
        lines.append(f"SAFE LIMIT: {plan.safe_limit} 个环境")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 子命令
# --------------------------------------------------------------------------
def _specs_for_up(args: argparse.Namespace) -> list[EnvSpec]:
    configs_dir = Path(args.configs)
    if args.config:
        specs = [load_spec(Path(args.config))]
    else:
        specs = load_all(configs_dir)
    if not specs:
        return []
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        specs = [s for s in specs if s.env_id in wanted]
    if args.count is not None:
        specs = specs[: args.count]
    if args.profile:
        specs = [apply_profile(s, args.profile) for s in specs]
    return specs


def cmd_up(args: argparse.Namespace) -> int:
    runtime_dir = Path(args.runtime_dir)
    envs_dir = Path(args.envs_dir)
    specs_dir = runtime_dir / "specs"

    specs = _specs_for_up(args)
    if not specs:
        print(f"[manager] 没发现任何环境配置（{args.configs}）", file=sys.stderr)
        return 2

    print("[manager] checking VM resources...")
    avail = rt.available_memory_mb()
    per_env = args.per_env_mb
    reserve = args.reserve_mb
    plan = rt.plan_startup(len(specs), avail, per_env_mb=per_env,
                           reserve_mb=reserve)
    print(f"[manager] RAM available: {avail:.0f} MB  "
          f"reserve: {reserve:.0f} MB  per-env: {per_env:.0f} MB")
    print(f"[manager] safe limit: {plan.safe_limit}")

    if not plan.ok:
        print(f"[manager] refusing to start {len(specs)} environments",
              file=sys.stderr)
        print(f"[manager] estimated safe limit: {plan.safe_limit}",
              file=sys.stderr)
        print(f"[manager] {plan.reason}", file=sys.stderr)
        return 3

    if args.dry_run:
        for s in specs:
            print(f"[manager] would start {s.env_id}  "
                  f"seed={s.soft.seed}  pop={s.soft.population}  "
                  f"proc<={s.soft.max_processes}")
        return 0

    started = 0
    for s in specs:
        if start_one(s, runtime_dir, envs_dir, specs_dir) is not None:
            started += 1
    print(f"[manager] {started}/{len(specs)} environments started")
    return 0 if started else 1


def cmd_down(args: argparse.Namespace) -> int:
    runtime_dir = Path(args.runtime_dir)
    ids = ([s.strip() for s in args.envs.split(",") if s.strip()]
           if args.envs else rt.known_env_ids(runtime_dir))
    if not ids:
        print("[manager] 没有在跑的环境")
        return 0
    ok = 0
    for env_id in ids:
        if stop_one(env_id, runtime_dir):
            ok += 1
    print(f"[manager] {ok}/{len(ids)} environments stopped")
    return 0 if ok == len(ids) else 1


def cmd_restart(args: argparse.Namespace) -> int:
    runtime_dir = Path(args.runtime_dir)
    envs_dir = Path(args.envs_dir)
    env_id = args.env
    rec = rt.read_pid(env_id, runtime_dir)
    if rec is None:
        print(f"[manager] {env_id} 没有 pid 文件 —— 从未启动过？", file=sys.stderr)
        return 2

    spec_path = Path(rec.config) if rec.config else None
    if spec_path is None or not spec_path.exists():
        print(f"[manager] {env_id} 的规格文件已丢失：{rec.config}", file=sys.stderr)
        return 2

    stop_one(env_id, runtime_dir)
    spec = load_spec(spec_path)
    if args.profile:
        spec = apply_profile(spec, args.profile)
    rec2 = start_one(spec, runtime_dir, envs_dir, runtime_dir / "specs")
    return 0 if rec2 is not None else 1


def cmd_status(args: argparse.Namespace) -> int:
    rows = collect_status(Path(args.runtime_dir))
    if not rows:
        print("没有已知环境（runtime 目录为空）")
        return 0
    print(format_status(rows))
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    path = rt.env_log_path(args.env, Path(args.envs_dir))
    if not path.exists():
        print(f"没有日志：{path}", file=sys.stderr)
        return 2
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    tail = lines[-args.lines:] if args.lines > 0 else lines
    print("\n".join(tail))
    if args.follow:
        print("---- 跟踪中（Ctrl-C 退出）----")
        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                fh.seek(0, os.SEEK_END)
                while True:
                    line = fh.readline()
                    if line:
                        sys.stdout.write(line)
                        sys.stdout.flush()
                    else:
                        time.sleep(0.3)
        except KeyboardInterrupt:
            pass
    return 0


def cmd_clean(args: argparse.Namespace) -> int:
    runtime_dir = Path(args.runtime_dir)
    if not runtime_dir.exists():
        print(f"[manager] {runtime_dir} 不存在，无需清理")
        return 0

    # 安全闸门：还有环境在跑就拒绝清理
    running = [r for r in collect_status(runtime_dir) if r["state"] == "RUNNING"]
    if running and not args.force:
        names = ", ".join(r["env_id"] for r in running)
        print(f"[manager] 拒绝清理：仍有环境在运行（{names}）—— 先 `down` 或加 --force",
              file=sys.stderr)
        return 3

    removed = 0
    for pattern in ("*.pid", "*.status.json", "specs/*.yaml"):
        for p in runtime_dir.glob(pattern):
            p.unlink()
            removed += 1
    print(f"[manager] 清理了 {removed} 个 runtime 文件（实验数据未动）")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    specs = load_all(Path(args.configs))
    if not specs:
        print(f"没发现配置：{args.configs}")
        return 0
    print(f"{'ENV':<12}{'SEED':>11}  {'POP':>4}{'FOOD':>10}{'PROC':>10}"
          f"{'BUDGET':>8}{'TICK':>7}{'TRAJ':>6}  BRAIN")
    for s in specs:
        b = s.brain
        brain = f"{b.get('type', '-')}"
        flags = [k for k in ("learning", "evolution") if b.get(k)]
        if flags:
            brain += "+" + "+".join(flags)
        print(f"{s.env_id:<12}{s.soft.seed:>11}  {s.soft.population:>4}"
              f"{s.soft.initial_food:>4}/{s.soft.max_food:<5}"
              f"{s.soft.initial_processes:>4}/{s.soft.max_processes:<5}"
              f"{'ON' if s.soft.enforce_budget else 'off':>8}"
              f"{s.tick_interval:>7}{s.engine.trajectory_every:>6}  {brain}")
        if s.unmapped:
            print(f"{'':<12}⚠️ 未生效的配置键：{s.unmapped}")
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    """批量实验：N 个独立 seed / 独立 world / 独立日志。"""
    base = load_spec(Path(args.config))
    specs = batch_specs(base, args.count, prefix=args.prefix,
                        out_root=Path(args.envs_dir))
    if args.profile:
        specs = [apply_profile(s, args.profile) for s in specs]

    avail = rt.available_memory_mb()
    plan = rt.plan_startup(len(specs), avail, per_env_mb=args.per_env_mb,
                           reserve_mb=args.reserve_mb)
    if not plan.ok:
        print(f"[manager] refusing to start {len(specs)} environments",
              file=sys.stderr)
        print(f"[manager] estimated safe limit: {plan.safe_limit}", file=sys.stderr)
        print(f"[manager] {plan.reason}", file=sys.stderr)
        return 3

    runtime_dir = Path(args.runtime_dir)
    envs_dir = Path(args.envs_dir)
    specs_dir = runtime_dir / "specs"
    print(f"[manager] batch of {len(specs)} from {args.config}")
    started = 0
    for s in specs:
        if start_one(s, runtime_dir, envs_dir, specs_dir) is not None:
            started += 1
    print(f"[manager] {started}/{len(specs)} environments started")
    return 0 if started else 1


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _add_runtime_paths(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--runtime-dir", default=str(rt.RUNTIME_DIR))
    ap.add_argument("--envs-dir", default=str(rt.ENVS_DIR))
    ap.add_argument("--configs", default=str(rt.CONFIGS_DIR))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="simulation.launcher",
        description="Digital Organism Environment Manager（Phase 2c）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_up = sub.add_parser("up", help="启动环境（自动发现配置）")
    _add_runtime_paths(p_up)
    p_up.add_argument("--count", type=int, default=None)
    p_up.add_argument("--only", default=None, help="逗号分隔的 env_id 白名单")
    p_up.add_argument("--config", default=None, help="只起这一个配置文件")
    p_up.add_argument("--profile", choices=sorted(PROFILES), default=None)
    p_up.add_argument("--per-env-mb", type=float, default=rt.DEFAULT_PER_ENV_MB)
    p_up.add_argument("--reserve-mb", type=float, default=rt.DEFAULT_RESERVE_MB)
    p_up.add_argument("--dry-run", action="store_true")
    p_up.set_defaults(func=cmd_up)

    p_dn = sub.add_parser("down", help="停止环境")
    _add_runtime_paths(p_dn)
    p_dn.add_argument("--envs", default=None, help="逗号分隔；缺省 = 全部")
    p_dn.set_defaults(func=cmd_down)

    p_rs = sub.add_parser("restart", help="重启单个环境")
    _add_runtime_paths(p_rs)
    p_rs.add_argument("env")
    p_rs.add_argument("--profile", choices=sorted(PROFILES), default=None)
    p_rs.set_defaults(func=cmd_restart)

    p_st = sub.add_parser("status", help="查看所有环境状态")
    _add_runtime_paths(p_st)
    p_st.set_defaults(func=cmd_status)

    p_lg = sub.add_parser("logs", help="查看某个环境的日志")
    _add_runtime_paths(p_lg)
    p_lg.add_argument("env")
    p_lg.add_argument("-n", "--lines", type=int, default=40)
    p_lg.add_argument("-f", "--follow", action="store_true")
    p_lg.set_defaults(func=cmd_logs)

    p_cl = sub.add_parser("clean", help="清理 runtime 目录（不动实验数据）")
    _add_runtime_paths(p_cl)
    p_cl.add_argument("--force", action="store_true")
    p_cl.set_defaults(func=cmd_clean)

    p_ls = sub.add_parser("list", help="列出发现的配置")
    _add_runtime_paths(p_ls)
    p_ls.set_defaults(func=cmd_list)

    p_bt = sub.add_parser("batch", help="批量实验（独立 seed / 独立日志）")
    _add_runtime_paths(p_bt)
    p_bt.add_argument("--config", required=True)
    p_bt.add_argument("--count", type=int, required=True)
    p_bt.add_argument("--prefix", default="experiment")
    p_bt.add_argument("--profile", choices=sorted(PROFILES), default=None)
    p_bt.add_argument("--per-env-mb", type=float, default=rt.DEFAULT_PER_ENV_MB)
    p_bt.add_argument("--reserve-mb", type=float, default=rt.DEFAULT_RESERVE_MB)
    p_bt.set_defaults(func=cmd_batch)

    return ap


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
