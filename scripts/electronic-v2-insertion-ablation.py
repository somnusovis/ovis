"""Paired, mutation-free competition for a traced inserted instruction.

This is a disposable assay under the existing v2.2 rule, not a VM world and
not a source of new evolutionary rules.  An exact inherited insertion is
replaced by NOP in an otherwise identical genotype and private tape.  Equal
numbers of each variant start in every zone; swapping founder slots tests
whether placement alone explains the outcome.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.electronic_v2.core import Config, Op, RULE_VERSION, World, decode, encode
from simulation.electronic_v2.insertion_trace import InsertionMarker, InsertionTrace


def select_candidate(base: dict, seed: int, ticks: int) -> dict:
    world = World(Config(**{**base, "seed": seed}))
    trace = InsertionTrace()
    for _ in range(ticks):
        world.step()
        for event in world.drain_events():
            if event.kind == "BIRTH":
                trace.birth(
                    event.organism, event.detail.get("parent"),
                    event.detail["birth_mode"], event.detail["code"],
                    event.detail.get("inserted_words", 0), event.tick,
                )
        trace.observe(world.programs.values(), world.tick)
    world.validate()
    candidates: list[tuple[tuple, object, InsertionMarker]] = []
    for program in world.programs.values():
        for marker in trace.carriers.get(program.id, ()):
            if (marker.address >= len(program.ip_counts)
                    or program.ip_counts[marker.address] == 0
                    or decode(marker.word)[0] == Op.NOP):
                continue
            ranking = (
                int(program.offspring > 0), marker.depth,
                program.offspring, program.successes, -program.id,
            )
            candidates.append((ranking, program, marker))
    if not candidates:
        raise RuntimeError(f"seed {seed} has no living, executed non-NOP basal insertion")
    _, program, marker = max(candidates, key=lambda item: item[0])
    return {
        "source_seed": seed,
        "source_tick": ticks,
        "source_world_fingerprint": world.fingerprint(),
        "source_alive": len(world.programs),
        "source_insertion_evidence": trace.summary(world.programs.values()),
        "organism": program.id,
        "generation": program.generation,
        "offspring": program.offspring,
        "services": program.successes,
        "genotype": program.genotype,
        "code": program.code[:],
        "tape": program.tape[:],
        "marker": {
            "origin": marker.origin,
            "birth_tick": marker.born,
            "address": marker.address,
            "word": marker.word,
            "opcode": decode(marker.word)[0].name,
            "argument": decode(marker.word)[1],
            "retained_depth": marker.depth,
            "executions": program.ip_counts[marker.address],
        },
    }


def ablated_code(candidate: dict) -> list[int]:
    original = candidate["code"]
    address = candidate["marker"]["address"]
    if not 0 <= address < len(original):
        raise ValueError("insertion address outside genotype")
    if original[address] != candidate["marker"]["word"]:
        raise ValueError("traced inserted word differs from candidate genotype")
    if decode(original[address])[0] == Op.NOP:
        raise ValueError("NOP insertion has no NOP ablation")
    result = original[:]
    result[address] = encode(Op.NOP)
    return result


def prepare_competition(base: dict, candidate: dict, seed: int,
                        swap: int, sham: bool = False) -> tuple[World, dict[int, str]]:
    if swap not in (0, 1):
        raise ValueError("swap must be 0 or 1")
    config = Config(**{
        **base, "seed": seed, "mutation_enabled": False,
        "structural_mutation_rate": 0.0,
    })
    world = World(config)
    intact = candidate["code"]
    ablated = intact if sham else ablated_code(candidate)
    labels: dict[int, str] = {}
    for index, program in enumerate(world.programs.values()):
        label = "intact" if (index // config.zones + swap) % 2 == 0 else "ablated"
        labels[program.id] = label
        program.code = (intact if label == "intact" else ablated)[:]
        program.tape = candidate["tape"][:]
        program.ip_counts = [0] * len(program.code)
    for zone in range(config.zones):
        counts = Counter(labels[p.id] for p in world.programs.values()
                         if p.zone == zone)
        if counts["intact"] != counts["ablated"]:
            raise ValueError("founder variants must be balanced in every zone")
    world.drain_events()  # Founder records describe SEED_PROGRAM, not assay arms.
    world.recent.clear()
    world.emit("ASSAY_INITIALIZED", None, {
        "sham": sham, "swap": swap, "founders_per_arm": config.founders // 2,
    })
    world.drain_events()
    world.validate()
    return world, labels


def competition(base: dict, candidate: dict, seed: int,
                swap: int, ticks: int, sham: bool = False) -> dict:
    world, labels = prepare_competition(base, candidate, seed, swap, sham)
    births = Counter()
    services = Counter()
    rewards = Counter()
    memory_stages = Counter()
    packet_stages = Counter()
    retained_basal_births = Counter()
    program_ticks = Counter()
    dead_instructions = Counter()
    share_sum = 0.0
    birth_modes: dict[str, Counter] = {
        "intact": Counter(), "ablated": Counter(),
    }
    code_by_id = {p.id: p.code[:] for p in world.programs.values()}
    tracked_loci = {p.id: candidate["marker"]["address"]
                    for p in world.programs.values()}
    milestones = []
    for _ in range(ticks):
        world.step()
        for event in world.drain_events():
            if event.kind == "BIRTH":
                parent = event.detail["parent"]
                label = labels[parent]
                labels[event.organism] = label
                births[label] += 1
                birth_modes[label][event.detail["birth_mode"]] += 1
                address = candidate["marker"]["address"]
                expected_word = (candidate["code"][address] if label == "intact" or sham
                                 else encode(Op.NOP))
                code = event.detail["code"]
                if (event.detail["birth_mode"] == "basal"
                        and parent in tracked_loci
                        and len(code) == len(code_by_id[parent])
                        and address < len(code)
                        and code_by_id[parent][address] == expected_word
                        and code[address] == expected_word):
                    tracked_loci[event.organism] = address
                    retained_basal_births[label] += 1
                code_by_id[event.organism] = code
            elif event.kind == "TASK_SUCCESS":
                label = labels[event.organism]
                services[label] += 1
                rewards[label] += event.detail["reward"]
            elif event.kind == "MEMORY_STAGE":
                memory_stages[labels[event.organism]] += 1
            elif event.kind == "PACKET_STAGE":
                packet_stages[labels[event.organism]] += 1
            elif event.kind == "DEATH":
                dead_instructions[labels[event.organism]] += event.detail["executions"]
        alive = Counter(labels[p.id] for p in world.programs.values())
        program_ticks.update(alive)
        if sum(alive.values()):
            share_sum += alive["intact"] / sum(alive.values())
        if world.tick % 1000 == 0:
            address = candidate["marker"]["address"]
            original_word = candidate["code"][address]
            active_original = sum(
                labels[p.id] == "intact" and p.id in tracked_loci
                and address < len(p.code)
                and p.code[address] == original_word
                and address < len(p.ip_counts) and p.ip_counts[address] > 0
                for p in world.programs.values()
            )
            milestones.append({"tick": world.tick,
                               "intact_alive": alive["intact"],
                               "ablated_alive": alive["ablated"],
                               "intact_original_word_executed_alive": active_original})
    world.validate()
    alive = Counter(labels[p.id] for p in world.programs.values())
    credit = Counter()
    for program in world.programs.values():
        credit[labels[program.id]] += program.credit
    living_instructions = Counter()
    for program in world.programs.values():
        living_instructions[labels[program.id]] += program.executions

    def arm(label: str) -> dict:
        instructions = living_instructions[label] + dead_instructions[label]
        return {
            "alive": alive[label], "births": births[label],
            "birth_modes": dict(birth_modes[label]),
            "basal_births_retaining_test_word": retained_basal_births[label],
            "program_ticks": program_ticks[label],
            "births_per_1000_program_ticks": round(
                births[label] * 1000 / max(program_ticks[label], 1), 6),
            "instructions": instructions,
            "task_services": services[label],
            "task_services_per_1000_instructions": round(
                services[label] * 1000 / max(instructions, 1), 6),
            "task_reward": round(rewards[label], 6),
            "memory_stages": memory_stages[label],
            "packet_stages": packet_stages[label],
            "living_credit": round(credit[label], 6),
        }

    return {
        "trial_seed": seed,
        "swap": swap,
        "sham": sham,
        "ticks": ticks,
        "intact_lineage_share_auc": round(share_sum / ticks, 6),
        "total_instructions": world.total_instructions,
        "intact": arm("intact"),
        "ablated": arm("ablated"),
        "milestones": milestones,
        "fingerprint": world.fingerprint(),
    }


def markdown(report: dict) -> str:
    lines = [
        "# v2.2 插字指令定点消融对照", "",
        "这是一组可丢弃的加速竞争测定；没有更改运行中的 VM 世界或规则。",
        "从两个独立来源种子的 T5000 活体中，按‘已生育、标记保留代数、子代数、任务数、ID’",
        "预先固定的顺序各选一个确证基础复制插字。只把该字换为 NOP，长度、其余代码和私有带相同。",
        "每个环境种子运行两次：两种基因型在每个区各有相等数量创始体，然后交换初始位置。",
        "测定关闭了随机突变，但保留原有任务、资源、复制和人口规则。", "",
        "| 来源种子 | 插字指令 | 环境种子 | 交换 | 原字存活/出生/服务 | NOP 存活/出生/服务 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    findings: list[str] = []
    for item in report["candidates"]:
        candidate = item["candidate"]
        marker = candidate["marker"]
        for trial in item["trials"]:
            a, b = trial["intact"], trial["ablated"]
            lines.append(
                f"| {candidate['source_seed']} | {marker['opcode']}@{marker['address']} "
                f"| {trial['trial_seed']} | {trial['swap']} "
                f"| {a['alive']}/{a['births']}/{a['task_services']} "
                f"| {b['alive']}/{b['births']}/{b['task_services']} |"
            )
        for trial in item["sham_trials"]:
            a, b = trial["intact"], trial["ablated"]
            lines.append(
                f"| {candidate['source_seed']} | 同码基线 "
                f"| {trial['trial_seed']} | {trial['swap']} "
                f"| {a['alive']}/{a['births']}/{a['task_services']} "
                f"| {b['alive']}/{b['births']}/{b['task_services']} |"
            )
        same_as_sham = all(
            trial["intact"] == sham["intact"]
            and trial["ablated"] == sham["ablated"]
            and trial["intact_lineage_share_auc"] == sham["intact_lineage_share_auc"]
            and trial["milestones"] == sham["milestones"]
            for trial, sham in zip(item["trials"], item["sham_trials"])
        )
        if same_as_sham:
            findings.append(
                f"来源种子 {candidate['source_seed']} 的 {marker['opcode']} 插字与 NOP "
                "在全部测定的存活、出生、任务收益及谱系占比上均与同码基线一致；"
                "本测定没有发现可测收益。"
            )
    lines += [
        "", *findings, "",
        "完整代码、标记来源、同区初始平衡、里程碑、任务收益与指纹见同名 JSON。",
        "候选来自存活者筛选，存在幸存者偏差；同码基线用于衡量创始槽位偏差。",
        "单字 NOP 对照只测这个遗传背景和人工基质中的局部作用；混合竞争的资源反馈、",
        "人工基础复制、有限种子及关闭突变都会限制外推。即使原字胜出，也不能推出",
        "长期适应、复杂性必然增长或开放式进化。", "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path,
                        default=Path("configs/electronic-v2/vm-canary.json"))
    parser.add_argument("--source-seeds", default="20261007,20261019")
    parser.add_argument("--source-ticks", type=int, default=5000)
    parser.add_argument("--trial-seeds", default="20261103,20261119")
    parser.add_argument("--trial-ticks", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_seeds = [int(x) for x in args.source_seeds.split(",")]
    trial_seeds = [int(x) for x in args.trial_seeds.split(",")]
    if (len(set(source_seeds)) < 2 or len(set(trial_seeds)) < 2
            or args.source_ticks < 1 or args.trial_ticks < 1):
        parser.error("two distinct source and trial seeds and positive tick counts required")
    base = json.loads(args.config.read_text(encoding="utf-8"))
    results = []
    for source_seed in source_seeds:
        candidate = select_candidate(base, source_seed, args.source_ticks)
        trials = [
            competition(base, candidate, trial_seed, swap, args.trial_ticks)
            for trial_seed in trial_seeds for swap in (0, 1)
        ]
        sham_trials = [
            competition(base, candidate, trial_seed, swap, args.trial_ticks,
                        sham=True)
            for trial_seed in trial_seeds for swap in (0, 1)
        ]
        results.append({"candidate": candidate, "trials": trials,
                        "sham_trials": sham_trials})
    report = {
        "rule": RULE_VERSION,
        "mode": "disposable matched insertion ablation, not persistent VM evidence",
        "source_selection": "offspring>0, marker depth, offspring, services, lowest id",
        "ablation": "replace exact traced word by NOP at same address; preserve length and tape",
        "base_config": base,
        "source_seeds": source_seeds,
        "trial_seeds": trial_seeds,
        "source_ticks": args.source_ticks,
        "trial_ticks": args.trial_ticks,
        "candidates": results,
        "interpretation": (
            "A local instruction effect in a finite engineered assay is not "
            "proof of long-term adaptation or open-ended evolution."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    args.output.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))


if __name__ == "__main__":
    main()
