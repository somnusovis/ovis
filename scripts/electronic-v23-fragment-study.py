"""Two-seed v2.2/v2.3 fragment inheritance comparison.

The scripted challenge is a mechanism test: founders are engineered, mutation
is off and their initial instructions are deliberately stepped.  It cannot be
reported as spontaneous exchange or adaptation in the persistent VM world.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.electronic_v2 import core as old
from simulation.electronic_v23 import core as new


def execute(world, program, address: int) -> None:
    program.ip = address
    world.execute(program)


def configured(module, seed: int, *, natural: bool):
    if natural:
        base = json.loads(Path("configs/electronic-v2/vm-canary.json").read_text(
            encoding="utf-8"))
        return module.Config(**{**base, "seed": seed})
    return module.Config(
        seed=seed, founders=2, zones=2, max_population=96,
        memory_words=4096, cpu_slots=768, quantum=8,
        mutation_enabled=False, basal_replication_enabled=False,
    )


def bootstrap(module, seed: int, *, packet: bool):
    world = module.World(configured(module, seed, natural=False))
    receiver, donor = world.programs[1], world.programs[2]
    receiver.zone, donor.zone = 1, 0
    receiver.code = [
        module.encode(module.Op.SENSE), module.encode(module.Op.XOR),
        module.encode(module.Op.EMIT), module.encode(module.Op.RESERVE),
        module.encode(module.Op.RECV), module.encode(module.Op.EXCHANGE),
        module.encode(module.Op.COPY), module.encode(module.Op.COPY_LOOP, -2),
        module.encode(module.Op.DIVIDE), module.encode(module.Op.JMP, -10),
    ]
    donor.code = [
        module.encode(module.Op.SENSE, 1), module.encode(module.Op.XOR),
        module.encode(module.Op.SET_COPY_START, 0),
        module.encode(module.Op.SET_COPY_END, 2),
        module.encode(module.Op.SEND_FRAGMENT if packet else module.Op.NOP),
        module.encode(module.Op.JMP, -6),
    ]
    for program in (receiver, donor):
        program.ip_counts = [0] * len(program.code)
    execute(world, receiver, 3)
    if packet:
        for address in (2, 3, 4):
            execute(world, donor, address)
    for address in (4, 5):
        execute(world, receiver, address)
    initial_exchange = world.total_fragments_exchanged
    for _ in range(len(receiver.child_buffer)):
        execute(world, receiver, 6)
    execute(world, receiver, 8)
    child = world.programs[3]
    world.validate()
    return world, child, donor.code[:2], initial_exchange


def run_assay(module, seed: int, ticks: int, *, packet: bool) -> dict:
    world, child, donor_words, initial_exchange = bootstrap(
        module, seed, packet=packet)
    descendants = {child.id}
    descendant_births = 0
    exact_births = 0
    recombined_births = 0
    exact_executors: set[int] = set()
    exact_reproducers: set[int] = set()
    last_exact_alive_tick = 0
    max_exact_generation = 0
    milestones = []
    world.drain_events()
    for _ in range(ticks):
        world.step()
        for event in world.drain_events():
            if event.kind != "BIRTH":
                continue
            recombined_births += bool(event.detail["donor_ids"])
            if event.detail["parent"] in descendants:
                descendants.add(event.organism)
                descendant_births += 1
                exact_births += event.detail["code"][:2] == donor_words
        exact_living = [p for p in world.programs.values()
                        if p.id in descendants and p.code[:2] == donor_words]
        if exact_living:
            last_exact_alive_tick = world.tick
            max_exact_generation = max(
                max_exact_generation, *(p.generation for p in exact_living))
        exact_executors.update(
            p.id for p in exact_living
            if p.ip_counts[0] > 0 and p.ip_counts[1] > 0)
        exact_reproducers.update(p.id for p in exact_living if p.offspring > 0)
        if world.tick % 500 == 0 or world.tick == ticks:
            living_descendants = [p for p in world.programs.values()
                                  if p.id in descendants]
            milestones.append({
                "tick": world.tick, "alive": len(world.programs),
                "descendants_alive": len(living_descendants),
                "exact_donor_prefix_alive": len(exact_living),
                "exact_donor_prefix_executed": sum(
                    p.ip_counts[0] > 0 and p.ip_counts[1] > 0
                    for p in exact_living),
                "services": world.total_services,
                "programmed_births": world.total_births -
                    world.config.founders - world.total_basal_births,
            })
    world.validate()
    return {
        "rules": module.RULE_VERSION,
        "seed": seed,
        "packet_challenge": packet,
        "bootstrap_exchange": initial_exchange,
        "bootstrap_child_id": child.id,
        "bootstrap_child_code": child.code,
        "bootstrap_child_donor_ids": child.donor_ids,
        "donor_words": donor_words,
        "descendant_births": descendant_births,
        "exact_donor_prefix_descendant_births": exact_births,
        "exact_prefix_carriers_ever_executed": len(exact_executors),
        "exact_prefix_carriers_ever_reproduced": len(exact_reproducers),
        "last_exact_alive_tick": last_exact_alive_tick,
        "max_exact_generation": max_exact_generation,
        "recombined_births_after_bootstrap": recombined_births,
        "milestones": milestones,
        "metrics": world.metrics(),
        "fingerprint": world.fingerprint(),
    }


def run_natural(module, seed: int, ticks: int) -> dict:
    world = module.World(configured(module, seed, natural=True))
    events: Counter[str] = Counter()
    for _ in range(ticks):
        world.step()
        events.update(event.kind for event in world.drain_events())
    world.validate()
    return {
        "rules": module.RULE_VERSION, "seed": seed,
        "ticks": ticks, "events": dict(sorted(events.items())),
        "metrics": world.metrics(), "fingerprint": world.fingerprint(),
    }


def report_markdown(report: dict) -> str:
    lines = [
        "# v2.3 片段交换复制游标对照", "",
        "此为独立规则 `electronic-substrate-2.3` 与冻结的 v2.2 加速对照；",
        "正式 VM 世界均未重置或原地换规则。v2.3 在成功 EXCHANGE 后将复制游标",
        "推进已写片段长度；显式 SET_COPY_* 仍可重置并覆写。", "",
        "挑战组人为设置两种可遗传代码，先执行真实 SEND_FRAGMENT、RECV、EXCHANGE、",
        "COPY、DIVIDE，关闭突变和基础复制；它只测机制可达与后代延续，",
        "不是自发产生片段交换或适应的证据。对照组不发送片段。", "",
        "| 种子 | 情景 | 规则 | 初生子代供体 | 后续子代出生 | 精确供体前缀后代出生 | 曾执行/繁殖的精确携带者 | 最后活体 tick |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for item in report["assays"]:
        lines.append(
            f"| {item['seed']} | {'有片段' if item['packet_challenge'] else '无片段'} "
            f"| {item['rules']} | {len(item['bootstrap_child_donor_ids'])} "
            f"| {item['descendant_births']} "
            f"| {item['exact_donor_prefix_descendant_births']} "
            f"| {item['exact_prefix_carriers_ever_executed']}/"
            f"{item['exact_prefix_carriers_ever_reproduced']} "
            f"| {item['last_exact_alive_tick']} |"
        )
    lines += [
        "", "无片段同码组用于排除规则分叉本身造成的动力学差异。",
        "自然创始组使用原 v2 canary 配置、开启原突变，无人为片段；",
        "若这里没有交换，不能把挑战组的后代说成自然演化。", "",
        "| 种子 | 规则 | 片段交换 | 重组出生 | 末期存活 |",
        "|---:|---|---:|---:|---:|",
    ]
    for item in report["natural"]:
        metrics = item["metrics"]
        lines.append(
            f"| {item['seed']} | {item['rules']} "
            f"| {metrics['fragments_exchanged']} "
            f"| {metrics['recombined_births']} | {metrics['alive']} |"
        )
    lines += [
        "", "供体来源以 BIRTH 的 `donor_ids`/`donor_segments` 和出生代码核对；",
        "仅 EXCHANGE 事件不算遗传。精确前缀执行及后代只证明该路径可达，",
        "不能把它等同于功能收益；若 T2000 已消失，也不算长期稳定。",
        "人工起始代码、复制与任务奖励均为基质设计。",
        "有限双种子结果不能保证开放式进化或未来出现高级生命。", "",
        "完整配置、指纹、各 500 tick 轨迹和事件计数见同名 JSON。", "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="20261007,20261019")
    parser.add_argument("--ticks", type=int, default=2000)
    parser.add_argument("--natural-ticks", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    if len(seeds) < 2 or len(seeds) != len(set(seeds)):
        parser.error("at least two distinct seeds are required")
    if args.ticks < 1 or args.natural_ticks < 1:
        parser.error("ticks must be positive")
    assays = [run_assay(module, seed, args.ticks, packet=packet)
              for seed in seeds for packet in (False, True)
              for module in (old, new)]
    natural = [run_natural(module, seed, args.natural_ticks)
               for seed in seeds for module in (old, new)]
    for index, seed in enumerate(seeds):
        old_sham, new_sham = assays[index * 4:index * 4 + 2]
        if (old_sham["metrics"] != new_sham["metrics"]
                or old_sham["milestones"] != new_sham["milestones"]
                or old_sham["descendant_births"] != new_sham["descendant_births"]):
            raise RuntimeError(f"unexchanged sham diverged for seed {seed}")
        old_natural, new_natural = natural[index * 2:index * 2 + 2]
        if old_natural["metrics"] != new_natural["metrics"]:
            raise RuntimeError(f"natural baseline diverged for seed {seed}")
    report = {
        "design": "matched seeds, challenge/sham, old/new rule; engineered challenge",
        "assay_ticks": args.ticks, "natural_ticks": args.natural_ticks,
        "sham_and_natural_metrics_equal_across_rules": True,
        "seeds": seeds, "assays": assays, "natural": natural,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    args.output.with_suffix(".md").write_text(report_markdown(report),
                                               encoding="utf-8")
    print(json.dumps({"json": str(args.output),
                      "markdown": str(args.output.with_suffix('.md'))},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
