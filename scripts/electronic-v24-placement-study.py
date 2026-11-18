"""Matched natural-founder v2.3/v2.4 insertion-placement diagnostic.

This runs disposable in-memory worlds.  It does not open or alter any persistent
VM world.  Observation wraps ``World.execute`` but never changes a program, a
world resource, or either world's RNG state.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation.electronic_v23 import core as v23  # noqa: E402
from simulation.electronic_v23.insertion_trace import InsertionTrace as Trace23  # noqa: E402
from simulation.electronic_v24 import core as v24  # noqa: E402
from simulation.electronic_v24.insertion_trace import InsertionTrace as Trace24  # noqa: E402

try:
    import psutil  # type: ignore
except ImportError:  # A missing optional host probe must not change the world.
    psutil = None

CONFIG_PATHS = {
    "v2.3": ROOT / "configs/electronic-v23/vm-canary.json",
    "v2.4": ROOT / "configs/electronic-v24/vm-canary.json",
}
MODULES = {"v2.3": (v23, Trace23), "v2.4": (v24, Trace24)}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def event_record(event) -> dict:
    return {
        "seq": event.seq, "tick": event.tick, "kind": event.kind,
        "organism": event.organism, "detail": event.detail,
    }


def digest_event(hasher, event) -> None:
    hasher.update(json.dumps(event_record(event), sort_keys=True,
                             ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    hasher.update(b"\n")


def run_one(version: str, seed: int, ticks: int, base: dict) -> dict:
    module, trace_class = MODULES[version]
    config = module.Config(**{**base, "seed": seed})
    world = module.World(config)
    trace = trace_class()
    gates: Counter[str] = Counter()
    event_counts: Counter[str] = Counter()
    insertion_locations: Counter[str] = Counter()
    insertion_opcodes: Counter[str] = Counter()
    marker_executions: Counter[int] = Counter()
    birth_digest = hashlib.sha256()
    structural_births: list[dict] = []
    births_seen = 0
    population_tick_integral = 0
    memory_word_tick_integral = 0
    peak_population = len(world.programs)
    peak_memory_words = world.used_memory
    process = psutil.Process() if psutil is not None else None
    peak_rss = process.memory_info().rss if process is not None else None
    milestones: list[dict] = []

    def consume_events() -> None:
        nonlocal births_seen
        for event in world.drain_events():
            event_counts[event.kind] += 1
            if event.kind in ("PACKET_SENT", "PACKET_RECEIVED"):
                gates[f"{event.kind.lower()}_{event.detail['kind']}"] += 1
            if event.kind != "BIRTH":
                continue
            births_seen += 1
            digest_event(birth_digest, event)
            detail = event.detail
            inserted_words = detail.get("inserted_words", 0)
            if version == "v2.4":
                # Use the complete event, never a TUI recent-event window.
                inserted_at = detail["inserted_at"]
                trace.birth(event.organism, detail["parent"],
                            detail["birth_mode"], detail["code"],
                            inserted_words, event.tick, inserted_at)
            else:
                parent_code = trace.codes.get(detail["parent"])
                inserted_at = (len(parent_code) - 1
                               if inserted_words == 1 and parent_code is not None else None)
                trace.birth(event.organism, detail["parent"],
                            detail["birth_mode"], detail["code"],
                            inserted_words, event.tick)
            if inserted_words != 1 or detail["birth_mode"] != "basal":
                continue
            if inserted_at is None:
                raise AssertionError("structural birth lacks a basal insertion locus")
            parent_code = trace.codes[detail["parent"]]
            child_code = detail["code"]
            if not 1 <= inserted_at < len(parent_code):
                raise AssertionError("insertion locus outside old genome interior")
            if len(child_code) != len(parent_code) + 1:
                raise AssertionError("structural birth did not add one word")
            if version == "v2.4" and trace.origins[event.organism].address != inserted_at:
                raise AssertionError("v2.4 event and trace disagree on inserted_at")
            if version == "v2.3" and inserted_at != len(parent_code) - 1:
                raise AssertionError("v2.3 old terminal locus inference failed")
            word = child_code[inserted_at]
            opcode, argument = module.decode(word)
            insertion_locations[str(inserted_at)] += 1
            insertion_opcodes[opcode.name] += 1
            structural_births.append({
                "birth_event": event_record(event),
                "locus_source": ("BIRTH.detail.inserted_at" if version == "v2.4"
                                 else "inferred as parent_length - 1 from v2.3 rule"),
                "inserted_at": inserted_at,
                "parent_length": len(parent_code),
                "word": word, "opcode": opcode.name, "argument": argument,
            })

    # Founder BIRTH records are part of the same full event stream.
    consume_events()
    original_execute = world.execute

    def observed_execute(program) -> None:
        """Read preconditions and count outcomes without touching world state."""
        if not program.code or world.programs.get(program.id) is not program:
            original_execute(program)
            return
        address = program.ip % len(program.code)
        op, _ = module.decode(program.code[address])
        funded = program.credit > world.config.instruction_cost
        markers = tuple(marker for marker in trace.carriers.get(program.id, ())
                        if marker.address == address
                        and program.code[address] == marker.word)
        key = None
        if funded and op == module.Op.SEND_DATA:
            key = "send_data_executions"
        elif funded and op == module.Op.SEND_FRAGMENT:
            key = "send_fragment_executions"
        elif funded and op == module.Op.RECV:
            key = "recv_executions"
            inbox_empty = program.inbox is None
            queue = world.packet_queues[program.zone]
            gates["recv_with_empty_inbox"] += int(inbox_empty)
            gates["recv_with_nonempty_queue"] += int(bool(queue))
            gates["recv_ready"] += int(inbox_empty and bool(queue))
            gates["recv_ready_genome"] += int(
                inbox_empty and bool(queue) and queue[0].kind == "genome")
        elif funded and op == module.Op.EXCHANGE:
            key = "exchange_executions"
            genome = program.inbox is not None and program.inbox.kind == "genome"
            buffer = program.child_buffer is not None
            writable = buffer and program.copy_written is not None
            both = genome and writable
            gates["exchange_with_genome_inbox"] += int(genome)
            gates["exchange_with_live_buffer"] += int(buffer)
            gates["exchange_with_both"] += int(both)
            gates["exchange_with_writable_target"] += int(
                both and 0 <= program.copy_target < len(program.child_buffer))
        elif funded and op == module.Op.FORWARD:
            key = "forward_executions"
        before_sent = world.total_packets_sent
        before_received = world.total_packets_received
        before_exchanged = world.total_fragments_exchanged
        original_execute(program)
        if key is not None:
            gates[key] += 1
        if op in (module.Op.SEND_DATA, module.Op.SEND_FRAGMENT):
            gates["direct_send_succeeded"] += world.total_packets_sent - before_sent
        if op == module.Op.RECV:
            gates["direct_recv_succeeded"] += world.total_packets_received - before_received
        if op == module.Op.EXCHANGE:
            gates["direct_exchange_succeeded"] += (
                world.total_fragments_exchanged - before_exchanged)
        for marker in markers if funded else ():
            marker_executions[marker.origin] += 1
            trace.executed_carriers.add((marker.origin, program.id))

    world.execute = observed_execute
    start_wall = time.perf_counter()
    start_cpu = time.process_time()
    for _ in range(ticks):
        world.step()
        consume_events()
        # The legacy v2.3 ip_counts includes charged fetches whose opcode did
        # not dispatch.  Derive the remaining lineage observations only from
        # carrier pairs verified by the funded wrapper above.
        for program in world.programs.values():
            for marker in trace.carriers.get(program.id, ()):
                carrier = (marker.origin, program.id)
                if carrier not in trace.executed_carriers:
                    continue
                if program.successes:
                    trace.service_carriers.add(carrier)
                if program.offspring:
                    trace.reproducing_carriers.add(carrier)
                age = world.tick - marker.born
                if age >= 1000:
                    trace.survived_1000.add(marker.origin)
                if age >= 2000:
                    trace.survived_2000.add(marker.origin)
        population = len(world.programs)
        memory = world.used_memory
        population_tick_integral += population
        memory_word_tick_integral += memory
        peak_population = max(peak_population, population)
        peak_memory_words = max(peak_memory_words, memory)
        if process is not None and (world.tick % 25 == 0 or world.tick == ticks):
            peak_rss = max(peak_rss, process.memory_info().rss)
        if world.tick % 500 == 0 or world.tick == ticks:
            metrics = world.metrics()
            milestones.append({
                "tick": world.tick,
                "alive": metrics["alive"], "births": metrics["births"],
                "basal_births": metrics["basal_births"],
                "structural_births": metrics["structural_births"],
                "max_generation": metrics["max_generation"],
                "services": metrics["services"],
                "instructions": metrics["instructions"],
                "memory_used": metrics["memory_used"],
                "credits_issued": metrics["credits_issued"],
                "credits_spent": metrics["credits_spent"],
                "insertion_trace": trace.summary(world.programs.values()),
            })
    cpu_seconds = time.process_time() - start_cpu
    wall_seconds = time.perf_counter() - start_wall
    world.validate()
    metrics = world.metrics()
    origin_outcomes = []
    for origin, marker in sorted(trace.origins.items()):
        living = [p.id for p in world.programs.values()
                  if any(m.origin == origin for m in trace.carriers.get(p.id, ()))]
        origin_outcomes.append({
            "origin": origin, "born_tick": marker.born,
            "word": marker.word, "initial_address": marker.address,
            "exact_executions": marker_executions[origin],
            "executed_carriers": sum(o == origin for o, _ in trace.executed_carriers),
            "retained_descendant_births": trace.verified_descendant_births.get(origin, 0),
            "maximum_verified_depth": trace.maximum_depth.get(origin, 0),
            "living_carrier_ids_at_end": living,
        })
    basal_insertions = len(structural_births)
    if basal_insertions > metrics["structural_births"]:
        raise AssertionError("basal insertion count exceeds world structural total")
    if births_seen != metrics["births"]:
        raise AssertionError("full BIRTH stream count disagrees with world total")
    if gates["direct_recv_succeeded"] != metrics["packets_received"]:
        raise AssertionError("RECV wrapper disagrees with world packet receipts")
    if gates["direct_exchange_succeeded"] != metrics["fragments_exchanged"]:
        raise AssertionError("EXCHANGE wrapper disagrees with world total")
    descendants = metrics["births"] - config.founders
    return {
        "version": version, "rules": module.RULE_VERSION,
        "seed": seed, "ticks": ticks, "config": config.__dict__,
        "birth_event_count": births_seen,
        "birth_event_stream_sha256": birth_digest.hexdigest(),
        "event_counts": dict(sorted(event_counts.items())),
        "insertion_locations": dict(sorted(insertion_locations.items(),
                                           key=lambda item: int(item[0]))),
        "insertion_opcodes": dict(sorted(insertion_opcodes.items())),
        "structural_births": structural_births,
        "basal_insertion_births": basal_insertions,
        "other_structural_births": metrics["structural_births"] - basal_insertions,
        "insertion_trace": trace.summary(world.programs.values()),
        "exact_inserted_word_executions": sum(marker_executions.values()),
        "origin_outcomes": origin_outcomes,
        "packet_gates": dict(sorted(gates.items())),
        "milestones": milestones,
        "growth_and_costs": {
            "final_alive": metrics["alive"],
            "peak_alive": peak_population,
            "net_population_growth": metrics["alive"] - config.founders,
            "founders_alive_at_end": sum(p.parent is None for p in world.programs.values()),
            "population_tick_integral": population_tick_integral,
            "memory_word_tick_integral": memory_word_tick_integral,
            "peak_logical_memory_words": peak_memory_words,
            "descendant_births": descendants,
            "programmed_births": descendants - metrics["basal_births"],
            "instructions_per_descendant_birth": round(
                metrics["instructions"] / descendants, 6) if descendants else None,
            "credits_spent_per_descendant_birth": round(
                metrics["credits_spent"] / descendants, 6) if descendants else None,
            "host_process_cpu_seconds": round(cpu_seconds, 6),
            "host_wall_seconds": round(wall_seconds, 6),
            "peak_host_process_rss_bytes_sampled": peak_rss,
        },
        "metrics": metrics, "fingerprint": world.fingerprint(),
    }


def markdown(report: dict, output: Path) -> str:
    lines = [
        "# v2.3 / v2.4 插字位置与自发功能门槛同起点对照", "",
        "复跑命令（开发机内存加速测定）：", "",
        "```powershell",
        f"$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'; python -B scripts/electronic-v24-placement-study.py --ticks {report['ticks']} --output {output.as_posix()}",
        "```", "",
        "两个规则用相同的 canary 参数、人工创始程序、突变开关和两个随机种子；",
        "各跑独立的内存世界。v2.3 的基础复制插字总在旧终止指令前，位置由旧",
        "亲代长度推断；v2.4 直接读取每条完整 BIRTH 事件的 `inserted_at`，",
        "插入位置在旧程序内部。位置、精确字和后代追踪仅依据基础复制的已知",
        "亲子路径；程序化分裂可能重排拷贝，故不把该路径中的相似字算成确证继承。", "",
        "v2.4 在第一次结构变异时会额外抽取插入地址，之后随机流与 v2.3 分叉；",
        "因此同起点种子的差值只比较完整规则结果，不能隔离为插入位置的因果效应。", "",
        "| 种子 | 规则 | 末存活/峰值 | 后代出生（基础/程序） | 插字出生 | 插字位置数 | 曾执行插字的来源 | 确证保留后代 | 指令/后代出生 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["runs"]:
        m, g, t = row["metrics"], row["growth_and_costs"], row["insertion_trace"]
        lines.append(
            f"| {row['seed']} | {row['rules']} | {m['alive']}/{g['peak_alive']} "
            f"| {g['descendant_births']}（{m['basal_births']}/{g['programmed_births']}） "
            f"| {row['basal_insertion_births']} | {len(row['insertion_locations'])} "
            f"| {t['insertions_with_executed_word']} "
            f"| {t['verified_retained_descendant_births']} "
            f"| {g['instructions_per_descendant_birth']} |"
        )
    lines += [
        "", "`插字位置数`是本次运行观察到的绝对地址种类数；逐地址频数、每次",
        "插字的完整 BIRTH 事件、精确字及来源后代结局见 JSON。执行次数由",
        "只读 `World.execute` 包装器只在扣费后仍可进入指令分派时记录，包含同 tick 死亡者；",
        "`insertion_trace` 的保留深度只认逐代基础复制和地址上的同一编码字。", "",
        "| 种子 | 规则 | 基因 SEND 执行/发送 | RECV 执行/可收基因/实收基因 | EXCHANGE 执行/双条件/成功 | 供体出生 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in report["runs"]:
        gate = row["packet_gates"]
        lines.append(
            f"| {row['seed']} | {row['rules']} "
            f"| {gate.get('send_fragment_executions', 0)}/{gate.get('packet_sent_genome', 0)} "
            f"| {gate.get('recv_executions', 0)}/{gate.get('recv_ready_genome', 0)}/{gate.get('packet_received_genome', 0)} "
            f"| {gate.get('exchange_executions', 0)}/{gate.get('exchange_with_both', 0)}/{gate.get('direct_exchange_succeeded', 0)} "
            f"| {row['metrics']['recombined_births']} |"
        )
    lines += [
        "", "SEND/RECV/EXCHANGE 是分开的关口：发送事件含 FORWARD 转发，",
        "`direct_send_succeeded` 仅计 SEND 指令本身；RECV 可收条件按执行前",
        "收件箱和队列读取；EXCHANGE 双条件需同时持基因包及可写子代缓冲区。",
        "成功片段交换仍须出现供体标记出生，才构成这条遗传路径的证据。", "",
        "| 种子 | 规则 | 指令总数 | 发放/花费额度 | 人口 tick 积分 | 峰值逻辑字 | 宿主 CPU 秒 | 宿主峰值 RSS MiB（采样） |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["runs"]:
        m, g = row["metrics"], row["growth_and_costs"]
        rss = g["peak_host_process_rss_bytes_sampled"]
        rss_text = f"{rss / 1048576:.1f}" if rss is not None else "未测"
        lines.append(
            f"| {row['seed']} | {row['rules']} | {m['instructions']} "
            f"| {m['credits_issued']:.2f}/{m['credits_spent']:.2f} "
            f"| {g['population_tick_integral']} | {g['peak_logical_memory_words']} "
            f"| {g['host_process_cpu_seconds']:.3f} | {rss_text} |"
        )
    lines += [
        "", "同起点种子 v2.4 减 v2.3（仅描述完整规则结果，不能归因于插入位置）：", "",
        "| 种子 | 末存活差 | 后代出生差 | 指令总数差 | 额度花费差 | 人口 tick 积分差 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for pair in report["paired_deltas"]:
        delta = pair["v24_minus_v23"]
        lines.append(
            f"| {pair['seed']} | {delta['final_alive']:+d} "
            f"| {delta['descendant_births']:+d} "
            f"| {delta['instructions']:+d} "
            f"| {delta['credits_spent']:+.2f} "
            f"| {delta['population_tick_integral']:+d} |"
        )
    lines += [
        "", "逻辑额度、逻辑字和执行槽不是各个个体的 OS 资源配额；",
        "宿主 CPU 与 RSS 是运行本脚本时的进程测量，受主机负载及采样频率影响。",
        "此加速测定不是 VM 上继续运行的持久世界，也不构成目标 VM 验证。", "",
        "种子与任务奖励、基础复制规则均是工程设计。自然创始组中的变异和",
        "逐代精确保留属于观察；有限种子、有限 tick 的增长或存活差异不能单独",
        "证明插字带来适应性收益，更不能证明开放式进化。程序化分裂路径在本",
        "跟踪器中未解；基因包发送或片段交换也不能代替含供体片段的出生。", "",
        "世界总 `structural_births` 还包含程序化分裂导致的扩长；本表",
        "`插字出生` 只计有确切位置的基础复制插字。", "",
        "JSON 含完整配置、所有基础插字出生事件、来源结局和 500-tick 里程碑。",
        "以下为全体 BIRTH 事件流 SHA256 及最终世界指纹：", "",
        "| 种子 | 规则 | BIRTH 事件流 SHA256 | 世界指纹 |",
        "|---:|---|---|---|",
    ]
    for row in report["runs"]:
        lines.append(f"| {row['seed']} | {row['rules']} "
                     f"| `{row['birth_event_stream_sha256']}` "
                     f"| `{row['fingerprint']}` |")
    lines += ["", "源码与配置 SHA256：", ""]
    for name, digest in report["source_sha256"].items():
        lines.append(f"- `{name}`：`{digest}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="20261007,20261019")
    parser.add_argument("--ticks", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=Path(
        "studies/electronic-v24-growth/placement-20261003.json"))
    args = parser.parse_args()
    seeds = [int(part) for part in args.seeds.split(",")]
    if len(seeds) != 2 or len(set(seeds)) != 2 or args.ticks < 1 or args.ticks > 2000:
        parser.error("use exactly two distinct seeds and 1..2000 ticks")
    bases = {version: json.loads(path.read_text(encoding="utf-8"))
             for version, path in CONFIG_PATHS.items()}
    if bases["v2.3"] != bases["v2.4"]:
        raise RuntimeError("v2.3 and v2.4 canary configurations are not identical")
    hashes = {str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
              for path in [
                  Path(__file__).resolve(), *CONFIG_PATHS.values(),
                  ROOT / "simulation/electronic_v23/core.py",
                  ROOT / "simulation/electronic_v23/insertion_trace.py",
                  ROOT / "simulation/electronic_v24/core.py",
                  ROOT / "simulation/electronic_v24/insertion_trace.py",
              ]}
    runs = [run_one(version, seed, args.ticks, bases[version])
            for seed in seeds for version in ("v2.3", "v2.4")]
    paired_deltas = []
    for old, new in zip(runs[::2], runs[1::2]):
        old_m, new_m = old["metrics"], new["metrics"]
        old_g, new_g = old["growth_and_costs"], new["growth_and_costs"]
        paired_deltas.append({
            "seed": old["seed"],
            "v24_minus_v23": {
                "final_alive": new_m["alive"] - old_m["alive"],
                "descendant_births": (new_g["descendant_births"]
                                      - old_g["descendant_births"]),
                "basal_insertion_births": (new["basal_insertion_births"]
                                           - old["basal_insertion_births"]),
                "instructions": new_m["instructions"] - old_m["instructions"],
                "credits_spent": round(new_m["credits_spent"]
                                       - old_m["credits_spent"], 6),
                "population_tick_integral": (new_g["population_tick_integral"]
                                             - old_g["population_tick_integral"]),
            },
        })
    report = {
        "design": "natural founder, same-start two-seed disposable accelerated v2.3/v2.4 comparison",
        "seeds": seeds, "ticks": args.ticks,
        "config_equal_across_versions": True,
        "base_config": bases["v2.3"],
        "source_sha256": hashes,
        "host": {"platform": platform.platform(), "python": platform.python_version(),
                 "psutil_available": psutil is not None},
        "runs": runs, "paired_deltas": paired_deltas,
        "limitations": [
            "The founders, task rewards, and basal replication rule are engineered.",
            "Only known basal-copy descendants count as exact insertion retention; programmed division is unresolved.",
            "The execute observer reads state and counts only; wall/CPU/RSS measurements include observer overhead.",
            "A two-seed 2000-tick accelerated diagnostic is neither a persistent VM experiment nor adaptation proof.",
            "v2.4 draws an insertion locus, so RNG streams diverge at the first structural mutation; same-seed deltas do not isolate placement effects.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    args.output.with_suffix(".md").write_text(markdown(report, args.output),
                                               encoding="utf-8")
    print(json.dumps({"json": str(args.output),
                      "markdown": str(args.output.with_suffix('.md'))},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
