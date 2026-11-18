"""simulation CLI。

Phase 2a 验收命令：

```bash
python -m simulation.cli run --population 1 --ticks 1000
```

它会：启动 Soft Environment → 生成 Food / SandboxProcess → tick 推进 →
压力更新 → 事件记录 → 周期 snapshot → 收尾输出台账。

确定性验证：

```bash
python -m simulation.cli verify --ticks 1000
```
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from dataclasses import replace
from pathlib import Path

from simulation.config_loader import load_spec
from simulation.engine import EngineConfig, SimulationEngine, verify_restore
from simulation.runtime import atomic_write_text, process_rss_mb
from simulation.snapshot import SnapshotStore
from soft_environment.config import (
    PRESS_GOVERNOR,
    PRESS_MEASURED,
    PRESS_MODES,
    PRESS_SIMULATED,
    PressureConfig,
    SoftEnvConfig,
    SpawnConfig,
)
from soft_environment.environment import SoftEnvironment
from soft_environment.measured import (
    MEASURED_NONE,
    MEASURED_RECORD,
    MEASURED_REPLAY,
    MEASURED_SOURCES,
    MeasuredInputLog,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _StopFlag:
    """停止标志。

    **信号处理器里只设一个 bool**，不在里面做任何 IO / 收尾 ——
    信号处理器里做复杂操作会重入，是排查起来最痛苦的一类 bug。
    真正的收尾在主循环退出后做。
    """

    def __init__(self) -> None:
        self.requested = False

    def request(self, *_a: object) -> None:
        self.requested = True


def _install_stop_handlers(flag: _StopFlag) -> None:
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, flag.request)
        except (ValueError, OSError):  # pragma: no cover - 非主线程/平台不支持
            pass


def _write_status_file(path: Path, env_id: str, eng: SimulationEngine,
                       tick_interval: float, stopped: bool = False) -> None:
    """写状态心跳。launcher 的 `status` 读的就是这个文件。

    **直接写到 `path`**（原子 rename），不走 `runtime.write_status` ——
    后者按 `<env_id>.status.json` 约定拼路径，会忽略调用方给的文件名，
    造成"我指定了路径但它写到别处去了"的沉默失败。
    """
    st = eng.env.state
    p = st.pressure
    payload = {
        "env_id": env_id,
        "pid": os.getpid(),
        "tick": st.tick,
        "rss_mb": round(process_rss_mb(), 1),
        "ticks_per_s": eng.clock.stats().get("ticks_per_s", 0.0),
        "tick_interval": tick_interval,
        "food_alive": len(st.alive_food()),
        "process_alive": len(st.alive_processes()),
        "organisms_alive": len(st.alive_organisms()),
        "pressure_level": p.level,
        "fingerprint": eng.env.fingerprint()[:16],
        "updated_at": time.time(),
        "stopped": stopped,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=1))


def _build_cfg(args: argparse.Namespace) -> SoftEnvConfig:
    # ⚠️ 全部字段**在构造时**给，不要事后 `cfg.pressure = ...` 覆写 ——
    # 那会绕过 `SoftEnvConfig.__post_init__` 的交叉校验
    # （"pressure=measured 但没有外生输入源"正是靠它拦住的）。
    cfg = SoftEnvConfig(
        seed=args.seed,
        population=args.population,
        initial_food=args.initial_food,
        initial_processes=args.initial_processes,
        max_food=args.max_food,
        max_processes=args.max_processes,
        max_events=args.max_events,
        # Stage 3：寿命上限。`None` = 不限（默认，与 Stage 1/2 逐位一致）。
        # 传 0 / 负数会被 `SoftEnvConfig.__post_init__` 响亮拒绝 ——
        # 不在这里兜底，因为"0 被当成 None"就是一次静默的法则失效。
        organism_lifespan=args.organism_lifespan,
        # Stage 3.5：繁殖参数。**默认空 dict = 繁殖关闭**，与 Stage 1/2 逐位一致。
        #
        # ⚠️ 只把**显式给了**的参数放进去 —— 不放 `None` 占位，
        # 因为 `energy_threshold=None` 与"没给"在语义上是同一件事（关闭），
        # 但显式传 None 会让 `_fmt_reproduction()` 显示"开了繁殖但阈值是 None"。
        reproduction=_reproduction_dict(args),
        pressure=PressureConfig(mode=args.pressure),
        measured_source=args.measured,
        measured_disk_path=args.measured_disk_path,
        measured_cpu_interval_s=args.measured_cpu_interval,
        measured_disk_interval_s=args.measured_disk_interval,
        measured_proc_interval_s=args.measured_proc_interval,
    )
    cfg.spawn = SpawnConfig(
        food_spawn_interval=args.food_spawn_interval,
        proc_spawn_interval=args.proc_spawn_interval,
    )
    return cfg


def _reproduction_dict(args: argparse.Namespace) -> dict[str, Any]:
    """从 CLI 参数拼出 `SoftEnvConfig.reproduction`。**没给就返回空 dict**（关闭）。

    ## 为什么只放"显式非默认"的参数

    `min_age=0` / `cooldown=0` / `energy_cost=0.0` 是 dataclass 默认值 ——
    把它们也放进 dict 会让"开了繁殖但其他参数没调"与"调了参数"在
    `config/resolved.yaml` 里看起来一样。resolved 配置要能回答
    "这次实验**到底**用了什么"，所以只记**实验者显式设置**的量。

    `energy_threshold` 是**唯一**的开关（`None` = 关闭），所以它必须显式给。
    """
    if args.reproduction_energy is None:
        return {}
    out: dict[str, Any] = {"energy_threshold": args.reproduction_energy}
    if args.reproduction_min_age:
        out["min_age"] = args.reproduction_min_age
    if args.reproduction_cooldown:
        out["cooldown"] = args.reproduction_cooldown
    if args.reproduction_max_population is not None:
        out["max_population"] = args.reproduction_max_population
    if args.reproduction_energy_cost:
        out["energy_cost"] = args.reproduction_energy_cost
    return out


def fmt_reproduction(cfg: SoftEnvConfig) -> str:
    """一行摘要，给启动横幅 / 收尾摘要用。**关闭时明确说"关"**。"""
    r = cfg.reproduction or {}
    thr = r.get("energy_threshold")
    if thr is None:
        return "关"
    bits = [f"阈值 {thr}"]
    if r.get("min_age"):
        bits.append(f"最小年龄 {r['min_age']}")
    if r.get("cooldown"):
        bits.append(f"冷却 {r['cooldown']}")
    if r.get("max_population") is not None:
        bits.append(f"容量上限 {r['max_population']}")
    if r.get("energy_cost"):
        bits.append(f"产后扣 {r['energy_cost']}")
    return "，".join(bits)


def _add_common(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--population", type=int, default=1,
                    help="个体数量。Stage 2 起每个个体都有独立状态 + 独立 "
                         "observation + 独立 runtime，共享同一个世界与食物资源"
                         "（默认 1 = 保持 Stage 1 单生物语义）")
    ap.add_argument("--initial-food", type=int, default=16)
    ap.add_argument("--initial-processes", type=int, default=8)
    ap.add_argument("--max-food", type=int, default=128)
    ap.add_argument("--max-processes", type=int, default=64)
    ap.add_argument("--max-events", type=int, default=10000)
    # Stage 3：寿命上限（个体世界法则十三的第三条）。
    # 缺省 `None` = 不限寿命 —— 这正是 Stage 1/2 世界的语义，所以**默认零影响**。
    ap.add_argument("--organism-lifespan", type=int, default=None,
                    help="个体寿命上限（tick）。缺省不限 —— `age >= lifespan` "
                         "触发 AGE_LIMIT 死亡（判定点 bridge.actions."
                         "check_and_apply_death）。`life/` 里没有 lifespan，"
                         "这是 Digital Organism 新增的世界法则")
    ap.add_argument("--food-spawn-interval", type=int, default=5)
    ap.add_argument("--proc-spawn-interval", type=int, default=10)
    # ---- Stage 3.5：繁殖（**默认关闭**）----
    #
    # `--reproduction-energy` 是**唯一的开关**：不给 = 繁殖关闭
    # （与 Stage 1/2 逐位一致）。给了它，其余参数才有意义。
    ap.add_argument("--reproduction-energy", type=float, default=None,
                    help="繁殖能量阈值。**不给 = 繁殖关闭**（默认零影响）。"
                         "个体 energy >= 阈值才具备繁殖资格")
    ap.add_argument("--reproduction-min-age", type=int, default=0,
                    help="最小繁殖年龄（tick）。0 = 不限")
    ap.add_argument("--reproduction-cooldown", type=int, default=0,
                    help="同一个体两次繁殖之间的最短间隔（tick）。0 = 不限"
                         "。⚠️ 冷却状态不进快照 → restore 后首个 tick 可能多生一次")
    ap.add_argument("--reproduction-max-population", type=int, default=None,
                    help="世界**活**个体数上限。缺省不限")
    ap.add_argument("--reproduction-energy-cost", type=float, default=0.0,
                    help="每次繁殖后母亲扣多少能量。0.0 = 不扣（默认）")
    ap.add_argument("--pressure", choices=PRESS_MODES, default=PRESS_SIMULATED,
                    help="simulated = 世界状态算出（默认）；"
                         "measured = 吃外生输入读数（真机、可回放）；"
                         "governor = 历史遗留，未接线，会被拒绝")
    # ---- 外生输入（Phase 4-A）----
    ap.add_argument("--measured", choices=MEASURED_SOURCES, default=MEASURED_NONE,
                    help="none 不吃真实读数（默认）；record 采样真机并记录；"
                         "replay 从 --measured-log 回放（不采样）")
    ap.add_argument("--measured-log", default=None,
                    help="外生输入日志路径。record 跑完写到这里；"
                         "replay 必须从这里读")
    ap.add_argument("--measured-disk-path", default=".",
                    help="采样磁盘占用的路径（VM 上给 /）")
    ap.add_argument("--measured-cpu-interval", type=float, default=1.0,
                    help="CPU/内存采样间隔（**墙钟秒**，不是 tick）")
    ap.add_argument("--measured-disk-interval", type=float, default=5.0)
    ap.add_argument("--measured-proc-interval", type=float, default=2.0)


def cmd_run(args: argparse.Namespace) -> int:
    """跑一段仿真。

    两种模式：

    ```
    ① 参数模式（Phase 2a 起就有）
       python -m simulation.cli run --population 1 --ticks 1000

    ② 配置文件模式（Phase 2c，Runtime 用）
       python -m simulation.cli run --config configs/environments/baseline.yaml
       世界参数全部来自 YAML；只有"怎么跑"（tick 间隔 / 心跳 / 总时长）来自命令行。
    ```
    """
    if args.config:
        spec = load_spec(Path(args.config))
        if args.env_id:
            spec.env_id = args.env_id
        cfg = spec.soft
        if args.measured != MEASURED_NONE:
            # 命令行显式给的 measured 覆盖 YAML。
            # 用 `replace` 而不是属性赋值：`replace` 会重跑 `__post_init__`，
            # 于是"pressure=measured 但没有外生输入源"这类错配仍然会被拦住。
            cfg = replace(cfg, measured_source=args.measured)
        out_dir = Path(args.out) if args.out else spec.engine.out_dir
        ticks = args.ticks if args.ticks is not None else spec.ticks
        tick_interval = (args.tick_interval if args.tick_interval is not None
                         else spec.tick_interval)
        heartbeat = (args.heartbeat_every if args.heartbeat_every is not None
                     else spec.heartbeat_every)
        eng_cfg = EngineConfig(
            out_dir=out_dir,
            snapshot_every=spec.engine.snapshot_every,
            max_snapshots=spec.engine.max_snapshots,
            write_events=spec.engine.write_events,
            write_population=spec.engine.write_population,
            write_metrics=spec.engine.write_metrics,
            write_trajectory=spec.engine.write_trajectory,
            trajectory_every=spec.engine.trajectory_every,
        )
        if spec.unmapped:
            print(f"  ⚠️ 配置里有未生效的键（不会静默忽略）：{spec.unmapped}",
                  file=sys.stderr)
    else:
        spec = None
        cfg = _build_cfg(args)
        out_dir = (Path(args.out) if args.out
                   else PROJECT_ROOT / "runs" / "experiments" / "e000")
        ticks = 1000 if args.ticks is None else args.ticks
        tick_interval = args.tick_interval or 0.0
        heartbeat = args.heartbeat_every or 50
        eng_cfg = EngineConfig(
            out_dir=out_dir,
            snapshot_every=args.snapshot_every,
            max_snapshots=args.max_snapshots,
            write_events=not args.no_logs,
            write_population=not args.no_logs,
            write_metrics=not args.no_logs,
            write_trajectory=not args.no_logs,
        )

    if cfg.pressure.mode == PRESS_GOVERNOR:
        # 未接线的历史遗留。宁可在这里干净地拒绝，也不要跑出一个
        # "看起来读了真机、其实等于 simulated"的结果。
        print("--pressure governor 未接线（历史遗留），会被拒绝。\n"
              "  要读真实机器请用：--measured record --pressure measured\n"
              "  它是同一件事的可复现版本（读数录进快照，可 --measured replay）。",
              file=sys.stderr)
        return 2

    # ---- 外生输入（Phase 4-A）----
    measured_log: MeasuredInputLog | None = None
    measured_log_path = (Path(args.measured_log) if args.measured_log
                         else out_dir / "measured.jsonl")
    if cfg.measured_source == MEASURED_REPLAY:
        if not measured_log_path.exists():
            print(f"replay 模式需要外生输入日志，但文件不存在：{measured_log_path}",
                  file=sys.stderr)
            return 2
        measured_log = MeasuredInputLog.from_jsonl(measured_log_path)

    env = SoftEnvironment.start(cfg, measured_log=measured_log)
    eng = SimulationEngine(env, eng_cfg)

    env_id = args.env_id or (spec.env_id if spec else "e000")
    status_file = Path(args.status_file) if args.status_file else None

    print(f"Soft Environment 启动  env={env_id}  seed={cfg.seed}  "
          f"population={cfg.population}")
    print(f"  food  初始 {cfg.initial_food} / 上限 {cfg.max_food}")
    print(f"  进程  初始 {cfg.initial_processes} / 上限 {cfg.max_processes}"
          f"{'  [预算闸门 ON]' if cfg.enforce_budget else ''}")
    print(f"  压力  模式 {cfg.pressure.mode}")
    print(f"  寿命  {'不限' if cfg.organism_lifespan is None else cfg.organism_lifespan}")
    print(f"  繁殖  {fmt_reproduction(cfg)}")
    print(f"  外生输入  {cfg.measured_source}"
          + (f"  ({len(measured_log)} 条来自 {measured_log_path})"
             if measured_log is not None else ""))
    print(f"  输出  {out_dir}")
    if tick_interval > 0:
        print(f"  节流  每 tick {tick_interval} s（≈{1 / tick_interval:.1f} tick/s）")
    print(f"  时长  {'一直跑（收到停止信号才退出）' if ticks == 0 else f'{ticks} tick'}")
    if cfg.measured_source == MEASURED_RECORD:
        print(f"  ⚠️ record 模式读**真机**读数 —— 世界行为不可复现，"
              f"但读数会录进 {measured_log_path}，之后可用 replay 逐位复现")
    print()

    # ---- 停止信号：只设标志，不在信号处理器里做事（避免重入）----
    stop = _StopFlag()
    _install_stop_handlers(stop)

    done = 0
    while True:
        if stop.requested:
            print(f"\n收到停止信号，在第 {env.state.tick} tick 收尾")
            break
        if ticks and done >= ticks:
            break
        eng.step()
        done += 1
        if status_file and (env.state.tick % heartbeat == 0):
            # 心跳是**遥测**，写失败绝不能打死环境进程。
            # 实测踩过：Windows 上 status 文件被 launcher 读取时 os.replace 抛
            # PermissionError，异常一路冒到顶层，整个环境直接退出。
            try:
                _write_status_file(status_file, env_id, eng, tick_interval)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] 状态心跳写失败（不影响仿真继续）：{exc}",
                      file=sys.stderr, flush=True)
        if tick_interval > 0:
            time.sleep(tick_interval)

    eng.close()
    # ---- record 模式：把外生输入台账落盘 ----
    # **不受 --no-logs 影响**：它不是遥测，是"世界吃了什么"的唯一记录。
    # 丢了它，这一段运行就永远无法回放。
    if cfg.measured_source == MEASURED_RECORD and env.measured_log is not None:
        try:
            p = env.measured_log.to_jsonl(measured_log_path)
            print(f"\n外生输入台账  {p}  （{len(env.measured_log)} 条）")
        except OSError as exc:  # pragma: no cover - 磁盘满 / 权限
            print(f"[warn] 外生输入台账落盘失败：{exc}", file=sys.stderr, flush=True)
    if status_file:
        try:
            _write_status_file(status_file, env_id, eng, tick_interval,
                               stopped=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 收尾状态写失败：{exc}", file=sys.stderr, flush=True)

    s = eng.summary()
    print(f"完成 {s['tick']} tick   "
          f"{s['clock']['ticks_per_s']} tick/s   {s['clock']['elapsed_s']} s")
    print(f"  tick          {s['tick']}")
    print(f"  food  存活 {s['food_alive']:>4}   累计创建 {s['food_created']:>6}   "
          f"回收 {s['food_reclaimed']:>6}")
    print(f"  进程  存活 {s['process_alive']:>4}   累计创建 {s['process_created']:>6}   "
          f"回收 {s['process_reclaimed']:>6}")
    print(f"  个体           {s['organisms_alive']} / {s['organisms_total']}"
          + (f"（死亡档案 {s['organisms_dead']}）"
             if s.get("organisms_dead") else ""))
    print(f"  事件队列       {s['events']}")
    p = s["pressure"]
    print(f"  压力           {p['level']}  cpu={p['cpu']} mem={p['memory']} "
          f"scarcity={p['resource']}")
    print(f"  fingerprint    {s['fingerprint']}")

    if not args.no_logs:
        fs = eng.file_stats()
        print()
        print("台账：")
        for name in ("events", "population", "metrics", "life_trace"):
            if name in fs:
                print(f"  {name + '.jsonl':<20} {fs[name]['bytes']:>10,} B  "
                      f"{fs[name]['lines']:>7,} 行")
        snap = fs["snapshot"]
        print(f"  snapshot/            {snap['total_bytes']:>10,.0f} B  "
              f"{snap['count']} 个（平均 {snap['avg_bytes']:,.0f} B）")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    cfg = _build_cfg(args)
    if cfg.pressure.mode == PRESS_GOVERNOR:
        # 历史遗留，**未接线**。理由不只是"不可复现" ——
        # `resources.pressure_multiplier` 会用 pressure.cpu 闸住生成率，
        # 所以任何"实时、未记录"的读数都会让世界行为随开发机负载波动。
        print("pressure.mode='governor' 未接线（历史遗留），不能做确定性验证。\n"
              "  可复现的真读数路径：--measured record / replay + --pressure measured\n"
              "  纯模拟路径：--pressure simulated",
              file=sys.stderr)
        return 2

    # replay 模式必须拿到当初那份日志 —— 没有它回放无从谈起。
    measured_log: MeasuredInputLog | None = None
    if cfg.measured_source == MEASURED_REPLAY:
        p = Path(args.measured_log) if args.measured_log else None
        if p is None or not p.exists():
            print(f"replay 模式需要 --measured-log，但文件不存在：{p}",
                  file=sys.stderr)
            return 2
        measured_log = MeasuredInputLog.from_jsonl(p)

    # 单 split 时保留原来的详细输出；多 split 时只打一行结果表。
    splits = _parse_splits(args.splits, args.ticks)

    print(f"确定性恢复验证：连续跑 {args.ticks} tick vs 中途快照后恢复")
    print(f"  seed={cfg.seed}  population={cfg.population}  "
          f"food={cfg.initial_food}  proc={cfg.initial_processes}")
    print(f"  压力={cfg.pressure.mode}  外生输入={cfg.measured_source}")
    print(f"  split 点 {splits}")
    print()

    all_match = True
    for i, split in enumerate(splits):
        r = verify_restore(cfg, args.ticks, split=split, measured_log=measured_log)
        all_match = all_match and r["match"]
        if len(splits) > 1:
            mark = "✅" if r["match"] else "❌"
            print(f"  {mark} split={split:>6}  "
                  f"fingerprint {r['fingerprint_continuous'][:16]}  "
                  f"snap={r['snapshot_bytes']:>7,} B  {r['elapsed_s']} s")
            continue
        print(f"  连续运行   fingerprint {r['fingerprint_continuous'][:32]}  "
              f"tick={r['tick_continuous']} food={r['food_alive_continuous']} "
              f"proc={r['process_alive_continuous']}")
        print(f"  快照恢复   fingerprint {r['fingerprint_restored'][:32]}  "
              f"tick={r['tick_restored']} food={r['food_alive_restored']} "
              f"proc={r['process_alive_restored']}")
        print(f"  快照大小   {r['snapshot_bytes']:,} B")
        print(f"  耗时       {r['elapsed_s']} s")

    print()
    if all_match:
        print(f"  ✅ MATCH —— {len(splits)} 个 split 点全部逐位一致")
        return 0
    print("  ❌ MISMATCH —— 确定性被破坏，必须修好才能进 Phase 2b")
    return 1


def _parse_splits(raw: str, ticks: int) -> list[int]:
    """`--splits` 解析：空串 → 单点 ticks//2；支持 `1,37,100` 或 `0,100,200,400`(0=自动)。"""
    if not raw.strip():
        return [max(1, ticks // 2)]
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        n = int(part)
        n = max(1, ticks // 2) if n == 0 else n
        if not (1 <= n < ticks):
            print(f"split 必须落在 [1, {ticks - 1}] 内：{n}", file=sys.stderr)
            raise SystemExit(2)
        out.append(n)
    if not out:
        return [max(1, ticks // 2)]
    # 去重保序
    seen: set[int] = set()
    return [n for n in out if not (n in seen or seen.add(n))]


def cmd_inspect(args: argparse.Namespace) -> int:
    """从快照恢复并打印世界状态摘要。"""
    store = SnapshotStore(args.out, max_snapshots=args.max_snapshots)
    path = Path(args.snapshot) if args.snapshot else store.latest()
    if path is None:
        print(f"没有找到快照：{store.dir}", file=sys.stderr)
        return 2
    env = store.load(path)
    print(f"快照 {path}")
    print(json.dumps(env.summary(), ensure_ascii=False, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="simulation", description="Digital Organism 模拟器（Phase 2a）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="跑一段仿真")
    _add_common(p_run)
    p_run.add_argument("--ticks", type=int, default=None,
                       help="总 tick 数；0 = 一直跑到收到停止信号；"
                            "配置文件模式下缺省取配置里的值，否则 1000")
    p_run.add_argument("--out", default=None,
                       help="输出目录；配置文件模式下缺省取配置里的值")
    p_run.add_argument("--snapshot-every", type=int, default=0,
                       help="每 N tick 存一次快照，0 = 不快照")
    p_run.add_argument("--max-snapshots", type=int, default=20)
    p_run.add_argument("--no-logs", action="store_true", help="不写台账文件")
    # ---- Phase 2c：Runtime 用 ----
    p_run.add_argument("--config", default=None,
                       help="YAML 配置文件（configs/environments/*.yaml）。"
                            "给了它则世界参数全部来自文件，命令行只控制"
                            "'怎么跑'（tick 间隔 / 心跳 / 时长）")
    p_run.add_argument("--env-id", default=None,
                       help="环境 id，用于日志分区与 PID 核对")
    p_run.add_argument("--tick-interval", type=float, default=None,
                       help="每 tick 之间的休眠秒数；0 = 全速")
    p_run.add_argument("--status-file", default=None,
                       help="状态心跳文件路径（launcher 的 status 读它）")
    p_run.add_argument("--heartbeat-every", type=int, default=None,
                       help="每 N tick 写一次状态心跳")
    p_run.set_defaults(func=cmd_run)

    p_ver = sub.add_parser("verify", help="验证确定性恢复")
    _add_common(p_ver)
    p_ver.add_argument("--ticks", type=int, default=1000)
    p_ver.add_argument("--splits", default="",
                       help="逗号分隔的 split 点，如 1,37,100,399；0 = 自动取 ticks//2；"
                            "留空 = 单点 ticks//2")
    p_ver.set_defaults(func=cmd_verify)

    p_ins = sub.add_parser("inspect", help="从快照恢复并打印状态")
    p_ins.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "experiments" / "e000"))
    p_ins.add_argument("--snapshot", default=None)
    p_ins.add_argument("--max-snapshots", type=int, default=20)
    p_ins.set_defaults(func=cmd_inspect)

    _add_experiment_parsers(sub)
    args = ap.parse_args(argv)
    return _dispatch(args)


def _dispatch(args: argparse.Namespace) -> int:
    """统一出口。`experiment` 子命令把 `func` 放在二级 parser 上，这里补齐。"""
    func = getattr(args, "func", None)
    if func is None:
        raise SystemExit("没有可执行的子命令")
    return int(func(args))


def _add_experiment_parsers(sub: Any) -> None:
    """Stage 1：持久实验入口（`runs/experiments/<experiment_id>/`）。

    ★ 这里**只做参数适配** —— 世界怎么跑、怎么写盘、怎么快照，
    全部交回 `WorldSession` → `SimulationEngine`。
    本入口不复制 World / Snapshot / Event Writer / 业务逻辑。
    """
    p_exp = sub.add_parser(
        "experiment", help="持久实验（Stage 1）：跑 / 续跑 / 查看")
    exp = p_exp.add_subparsers(dest="exp_cmd", required=True)

    # ---- experiment start ----
    p_start = exp.add_parser("start", help="登记并跑一个新实验")
    _add_common(p_start)
    p_start.add_argument("--experiment-id", default=None,
                         help="实验 id（如 e001）；缺省取下一个可用 id")
    p_start.add_argument("--ticks", type=int, default=1000)
    p_start.add_argument("--snapshot-every", type=int, default=0,
                         help="每 N tick 落一个快照；0 = 不落（默认，保持全局语义）")
    p_start.add_argument("--experiments-root",
                         default=str(PROJECT_ROOT / "runs" / "experiments"),
                         help="实验根目录")
    p_start.add_argument("--scenario", default=None)
    p_start.add_argument("--durable", action=argparse.BooleanOptionalAction,
                         default=True,
                         help="每条事件 write→flush→fsync（默认开）。"
                              "--no-durable 退回批量缓冲，仅用于性能对照")
    p_start.add_argument("--no-organism", action="store_true",
                         help="不挂 organism（纯世界场景，用于机制对照）")
    p_start.set_defaults(func=cmd_experiment_start)

    # ---- experiment resume ----
    p_res = exp.add_parser("resume", help="从快照恢复已有实验并继续跑")
    _add_common(p_res)
    p_res.add_argument("--experiment-id", required=True)
    p_res.add_argument("--ticks", type=int, default=1000)
    p_res.add_argument("--snapshot-every", type=int, default=None,
                       help="续跑时每 N tick 落快照；缺省沿用 manifest 里登记的值")
    p_res.add_argument("--snapshot", default=None,
                       help="指定快照文件；缺省用 snapshot/ 下 tick 最大的")
    p_res.add_argument("--experiments-root",
                       default=str(PROJECT_ROOT / "runs" / "experiments"))
    p_res.set_defaults(func=cmd_experiment_resume)

    # ---- experiment info ----
    p_info = exp.add_parser("info", help="打印实验登记信息（不跑世界）")
    p_info.add_argument("--experiment-id", default=None)
    p_info.add_argument("--experiments-root",
                        default=str(PROJECT_ROOT / "runs" / "experiments"))
    p_info.set_defaults(func=cmd_experiment_info)


def cmd_experiment_start(args: argparse.Namespace) -> int:
    """登记并跑一个新实验 —— **世界由 `WorldSession` 管，这里只做参数适配**。"""
    from simulation.persistence import ExperimentStore
    from simulation.world_session import WorldSession

    cfg = _build_cfg(args)
    store = ExperimentStore(args.experiments_root)

    exp_id = args.experiment_id or store.next_experiment_id()
    if args.experiment_id is None:
        print(f"[experiment] 未指定 --experiment-id，取下一个可用：{exp_id}")

    session = WorldSession.create(
        store, exp_id, cfg=cfg,
        snapshot_every=args.snapshot_every,
        brain_mode="rule",
        scenario=args.scenario,
        ticks_planned=args.ticks,
        attach_organism=not args.no_organism,
        engine_cfg=_engine_cfg_from_cli(args, store, exp_id),
    )
    session.run(args.ticks)
    snap = session.snapshot() if args.snapshot_every else None
    out = {
        "ok": True, "experiment_id": exp_id,
        "root": str(session.root_dir),
        "ticks": session.tick, "event_seq": session.event_seq,
        "fingerprint": session.fingerprint(),
        "snapshot": None if snap is None else str(snap),
    }
    session.stop()
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_experiment_resume(args: argparse.Namespace) -> int:
    """从快照恢复并继续 —— 恢复后**沿用同一个 experiment_id**。"""
    from simulation.persistence import ExperimentStore
    from simulation.world_session import WorldSession

    cfg = _build_cfg(args)
    store = ExperimentStore(args.experiments_root)

    # `--snapshot-every` 缺省（None）→ 沿用 manifest 里登记的值。
    # 用 0 覆盖会让「登记时每 10 tick 落快照」的实验在续跑时**静默停止落快照**。
    manifest = store.open(args.experiment_id)
    snap_every = (manifest.snapshot_every if args.snapshot_every is None
                  else int(args.snapshot_every))
    args.snapshot_every = snap_every

    session = WorldSession.resume(
        store, args.experiment_id, cfg=cfg,
        snapshot_path=args.snapshot,
        engine_cfg=_engine_cfg_from_cli(args, store, args.experiment_id))
    resumed_at = session.tick
    session.run(args.ticks)
    snap = None
    if snap_every:
        snap = session.snapshot()
    out = {
        "ok": True, "experiment_id": args.experiment_id,
        "resumed_from_tick": resumed_at,
        "snapshot_used": None if session.resumed_from is None
        else str(session.resumed_from),
        "ticks": session.tick, "event_seq": session.event_seq,
        "fingerprint": session.fingerprint(),
        "snapshot": None if snap is None else str(snap),
    }
    session.stop()
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_experiment_info(args: argparse.Namespace) -> int:
    from simulation.persistence import ExperimentStore

    store = ExperimentStore(args.experiments_root)
    if args.experiment_id is None:
        print(json.dumps({"experiments": store.list_experiments()},
                         ensure_ascii=False, indent=2))
        return 0
    m = store.open(args.experiment_id)
    d = store.experiment_dir(args.experiment_id)
    snaps = sorted((d / "snapshot").glob("tick_*.pkl"))
    print(json.dumps({
        "manifest": m.to_dict(),
        "root": str(d),
        "snapshots": [p.name for p in snaps],
    }, ensure_ascii=False, indent=2))
    return 0


def _engine_cfg_from_cli(args: argparse.Namespace,
                         store: Any, exp_id: str) -> Any:
    """CLI → `EngineConfig`。**只翻译参数，不写盘、不快照、不碰世界。**"""
    from simulation.engine import EngineConfig

    return EngineConfig(
        out_dir=store.experiment_dir(exp_id),
        snapshot_every=int(getattr(args, "snapshot_every", 0) or 0),
        durable=bool(getattr(args, "durable", True)),
        write_events=True, write_population=True,
        write_metrics=True, write_trajectory=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
