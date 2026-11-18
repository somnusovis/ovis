"""Separate a functional imported word's selection from spontaneous reachability.

All founders and the one-shot recombination are engineered assay interventions.
The persistent v2.3 VM world is never opened or modified by this script.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.electronic_v23.core import (
    Config, Op, RULE_VERSION, SEED_PROGRAM, World, decode, encode,
)


def execute(world: World, program, address: int) -> None:
    program.ip = address
    world.execute(program)


def packet_born_code(word: int) -> dict:
    """Build one 11-word child via actual packet receipt/exchange and division."""
    world = World(Config(seed=47, founders=2, zones=2, mutation_enabled=False))
    receiver, donor = world.programs[1], world.programs[2]
    receiver.zone, donor.zone = 1, 0
    receiver.code = SEED_PROGRAM[:] + [encode(Op.RECV), encode(Op.EXCHANGE)]
    donor.code = [
        encode(Op.SENSE), word, encode(Op.SET_COPY_START, 1),
        encode(Op.SET_COPY_END, 2), encode(Op.SEND_FRAGMENT),
        encode(Op.JMP, -6),
    ]
    receiver.ip_counts = [0] * len(receiver.code)
    donor.ip_counts = [0] * len(donor.code)
    receiver.child_buffer = SEED_PROGRAM[:]
    receiver.copy_written = [True] * len(SEED_PROGRAM)
    receiver.copy_provenance = [receiver.id] * len(SEED_PROGRAM)
    receiver.copy_target = 1
    for address in (2, 3, 4):
        execute(world, donor, address)
    execute(world, receiver, 11)
    execute(world, receiver, 12)
    assert world.total_fragments_exchanged == 1
    execute(world, receiver, 9)
    child = world.programs[3]
    assert child.code == SEED_PROGRAM[:1] + [word] + SEED_PROGRAM[2:]
    assert child.donor_ids == [donor.id]
    assert child.donor_segments[0]["target_start"] == 1
    world.validate()
    return {
        "code": child.code[:],
        "donor_word": word,
        "donor_segments": child.donor_segments,
        "birth_mode": "programmed_after_engineered_one_shot_exchange",
        "bootstrap_fingerprint": world.fingerprint(),
    }


def competition(seed: int, ticks: int, *, code: list[int], swap: int,
                mode: str) -> dict:
    config = Config(
        seed=seed, founders=16, zones=2, max_population=256,
        memory_words=8192, cpu_slots=2048, quantum=8,
        season_ticks=10000, stateful_tasks_enabled=False,
        mutation_enabled=False, basal_replication_enabled=False,
    )
    world = World(config)
    initial: dict[int, str] = {}
    for zone in range(2):
        ids = [p.id for p in world.programs.values() if p.zone == zone]
        ids.sort()
        add_ids = set(ids[swap * 4:swap * 4 + 4])
        for organism_id in ids:
            p = world.programs[organism_id]
            arm = "A" if organism_id in add_ids else "B"
            initial[organism_id] = arm
            p.code = (SEED_PROGRAM[:] if mode == "sham" or arm == "B" else code[:])
            p.ip_counts = [0] * len(p.code)
    # Initial founder code assignment is an explicit intervention, recorded
    # above; the World-created BIRTH events still refer to the seed genome.
    world.drain_events()
    arms = initial.copy()
    zones = {p.id: p.zone for p in world.programs.values()}
    births: Counter[tuple[str, int]] = Counter()
    services: Counter[tuple[str, int, str]] = Counter()
    credited: Counter[tuple[str, int]] = Counter()
    population_ticks: Counter[tuple[str, int]] = Counter()
    milestones = []
    for _ in range(ticks):
        world.step()
        for event in world.drain_events():
            if event.kind == "BIRTH" and event.detail["parent"] in arms:
                arm = arms[event.detail["parent"]]
                arms[event.organism] = arm
                zones[event.organism] = event.detail["zone"]
                births[(arm, event.detail["zone"])] += 1
            elif event.kind == "TASK_SUCCESS" and event.organism in arms:
                zone = zones[event.organism]
                arm = arms[event.organism]
                services[(arm, zone, event.detail["task"])] += 1
                credited[(arm, zone)] += event.detail["reward"]
        living: Counter[tuple[str, int]] = Counter(
            (arms[p.id], p.zone) for p in world.programs.values())
        population_ticks.update(living)
        if world.tick % 500 == 0 or world.tick == ticks:
            milestones.append({
                "tick": world.tick,
                "alive": {f"{arm}{zone}": living[(arm, zone)]
                          for zone in range(2) for arm in "AB"},
                "births": {f"{arm}{zone}": births[(arm, zone)]
                           for zone in range(2) for arm in "AB"},
            })
    world.validate()
    return {
        "seed": seed, "swap": swap, "mode": mode,
        "config": config.__dict__, "initial_arms": initial,
        "births": {f"{arm}{zone}": births[(arm, zone)]
                   for zone in range(2) for arm in "AB"},
        "population_tick_integral": {
            f"{arm}{zone}": population_ticks[(arm, zone)]
            for zone in range(2) for arm in "AB"},
        "services": {f"{arm}{zone}:{task}": count
                     for (arm, zone, task), count in sorted(services.items())},
        "credited": {f"{arm}{zone}": round(credited[(arm, zone)], 6)
                     for zone in range(2) for arm in "AB"},
        "milestones": milestones, "metrics": world.metrics(),
        "fingerprint": world.fingerprint(),
    }


def natural_gate(seed: int, ticks: int) -> dict:
    base = json.loads(Path("configs/electronic-v23/vm-canary.json").read_text(
        encoding="utf-8"))
    world = World(Config(**{**base, "seed": seed}))
    gates: Counter[str] = Counter()
    original_execute = world.execute

    def observed(program):
        op, _ = decode(program.code[program.ip % len(program.code)])
        if op == Op.RECV:
            gates["recv_executions"] += 1
        elif op == Op.EXCHANGE:
            gates["exchange_executions"] += 1
            gates["exchange_with_genome_inbox"] += int(
                program.inbox is not None and program.inbox.kind == "genome")
            gates["exchange_with_live_buffer"] += int(program.child_buffer is not None)
            gates["exchange_with_both"] += int(
                program.inbox is not None and program.inbox.kind == "genome"
                and program.child_buffer is not None)
        original_execute(program)

    world.execute = observed
    world.drain_events()
    for _ in range(ticks):
        world.step()
        for event in world.drain_events():
            if event.kind in ("PACKET_SENT", "PACKET_RECEIVED"):
                gates[f"{event.kind.lower()}_{event.detail['kind']}"] += 1
            if event.kind == "FRAGMENT_EXCHANGED":
                gates["fragments_exchanged"] += 1
            if event.kind == "BIRTH" and event.detail["donor_ids"]:
                gates["donor_marked_births"] += 1
    world.validate()
    return {
        "seed": seed, "ticks": ticks, "gates": dict(sorted(gates.items())),
        "metrics": world.metrics(), "fingerprint": world.fingerprint(),
    }


def markdown(report: dict) -> str:
    lines = [
        "# v2.3 功能片段与自发交换门槛", "",
        "复跑：", "",
        "```powershell",
        "python -B scripts/electronic-v23-functional-exchange.py --seeds 20261007,20261019 --ticks 2000 --natural-ticks 2000 --output studies/electronic-v23-growth/functional-exchange-20261003.json",
        "```", "",
        "本研究不修改正在运行的世界。实验者先用真实片段包、RECV、EXCHANGE、",
        "DIVIDE 构造一个只有第 1 地址由 XOR 改为 ADD 的子代。随后将此代码",
        "置于独立、等长的创始竞争世界，与原 XOR 代码比较；此移植是人为干预，",
        "不算自然出现的重组。另设解释器忽略参数的 XOR(1) 中性标记及同码对照，",
        "分别测无功能差异和初始编号偏差。", "",
        "竞争关闭突变和人工基础复制，固定在 10,000 tick 季节内；",
        "关闭时序任务后，0 区 XOR 需求权重为 6、ADD 为 2；",
        "1 区 XOR 为 2、ADD 为 6。每区两组各 4 个创始体，",
        "互换编号并跑两个独立种子。", "",
        "| 种子 | 编号互换 | 情景 | 0 区 A/B 存活 | 1 区 A/B 存活 | 0 区 A/B 后代 | 1 区 A/B 后代 |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ]
    for item in report["competition"]:
        last = item["milestones"][-1]["alive"]
        births = item["births"]
        lines.append(
            f"| {item['seed']} | {item['swap']} "
            f"| {dict(sham='同码', neutral='XOR参数', add='ADD/XOR')[item['mode']]} "
            f"| {last['A0']}/{last['B0']} | {last['A1']}/{last['B1']} "
            f"| {births['A0']}/{births['B0']} | {births['A1']}/{births['B1']} |"
        )
    selected_births: Counter[str] = Counter()
    selected_services: Counter[str] = Counter()
    for item in report["competition"]:
        if item["mode"] != "add":
            continue
        selected_births.update(item["births"])
        selected_services.update(item["services"])
    lines += [
        "", "两种子各互换一次编号的四次 ADD/XOR 竞争中，0 区的",
        f"ADD/XOR 后代出生合计 {selected_births['A0']}/{selected_births['B0']}，",
        f"1 区为 {selected_births['A1']}/{selected_births['B1']}。",
        f"0 区 XOR 臂完成 XOR 任务 {selected_services['B0:XOR']} 次；",
        f"1 区 ADD 臂完成 ADD 任务 {selected_services['A1:ADD']} 次。",
        "中性 XOR 参数与同码对照的运行/收益指标逐项相同（遗传型数除外）。",
        "这支持该工程任务分布中的条件功能差异；不是自发交换或开放式进化。",
        "", "自发门槛组保留正式 v2.3 配置与突变，只做旁路计数；",
        "`EXCHANGE` 指令执行、持有基因包、拥有子代缓冲区须在同一次执行重合，",
        "之后还需含供体片段的出生，不能用发送数代替遗传。", "",
        "| 种子 | 基因包发送 | 基因包接收 | EXCHANGE 执行 | 有缓冲 | 有基因收件箱 | 两者重合 | 片段交换 | 供体出生 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["natural"]:
        g = item["gates"]
        lines.append(
            f"| {item['seed']} | {g.get('packet_sent_genome', 0)} "
            f"| {g.get('packet_received_genome', 0)} "
            f"| {g.get('exchange_executions', 0)} "
            f"| {g.get('exchange_with_live_buffer', 0)} "
            f"| {g.get('exchange_with_genome_inbox', 0)} "
            f"| {g.get('exchange_with_both', 0)} "
            f"| {g.get('fragments_exchanged', 0)} "
            f"| {g.get('donor_marked_births', 0)} |"
        )
    lines += [
        "", "编码载荷在出生时具有供体来源记录，且与 XOR 对照等长；",
        "竞争中的任务收益只说明这个人工基质内的条件优势或劣势。",
        "两种子、有限 tick 和工程任务权重不足以证明开放式进化。", "",
        "完整配置、各期存活/后代、分任务服务、资源账本及指纹见 JSON。", "",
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
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        parser.error("at least two distinct seeds are required")
    if args.ticks < 1 or args.natural_ticks < 1:
        parser.error("ticks must be positive")
    add = packet_born_code(encode(Op.ADD))
    marker = packet_born_code(encode(Op.XOR, 1))
    modes = (("sham", SEED_PROGRAM), ("neutral", marker["code"]),
             ("add", add["code"]))
    runs = [competition(seed, args.ticks, code=code, swap=swap, mode=mode)
            for seed in seeds for swap in (0, 1) for mode, code in modes]
    structural_metrics = {"genotypes", "heredity_types", "diversity"}
    for index in range(0, len(runs), 3):
        sham, neutral, _ = runs[index:index + 3]
        sham_dynamics = {key: value for key, value in sham["metrics"].items()
                         if key not in structural_metrics}
        neutral_dynamics = {key: value for key, value in neutral["metrics"].items()
                            if key not in structural_metrics}
        if (sham_dynamics != neutral_dynamics
                or sham["milestones"] != neutral["milestones"]
                or sham["births"] != neutral["births"]
                or sham["population_tick_integral"] !=
                    neutral["population_tick_integral"]):
            raise RuntimeError("neutral XOR argument changed ecological behavior")
    natural = [natural_gate(seed, args.natural_ticks) for seed in seeds]
    report = {
        "rules": RULE_VERSION,
        "engineered_add_recombinant": add,
        "engineered_neutral_marker_recombinant": marker,
        "seeds": seeds, "competition_ticks": args.ticks,
        "natural_ticks": args.natural_ticks,
        "neutral_matches_sham_dynamics": True,
        "competition": runs, "natural": natural,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    args.output.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"json": str(args.output),
                      "markdown": str(args.output.with_suffix('.md'))},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
