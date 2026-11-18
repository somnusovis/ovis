"""Accelerated multi-seed reachability study; never replaces a persistent VM world."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.electronic_v2.core import Config, RULE_VERSION, SEED_PROGRAM, World
from simulation.electronic_v2.insertion_trace import InsertionTrace


def run(config: Config, ticks: int, trial_max_age: int | None = None) -> dict:
    world = World(config)
    born_length: dict[int, int] = {}
    births_by_length: Counter[int] = Counter()
    events: Counter[str] = Counter()
    task_success: Counter[str] = Counter()
    fertile_expansions = 0
    insertions = InsertionTrace()
    milestones: list[dict] = []
    started = time.perf_counter()
    for _ in range(ticks):
        world.step()
        if trial_max_age is not None:
            # Research intervention only; it is not part of the v2 rules.
            for organism in list(world.programs.values()):
                if world.tick - organism.born >= trial_max_age:
                    world._die(organism)
        for event in world.drain_events():
            events[event.kind] += 1
            if event.kind == "BIRTH":
                length = len(event.detail["code"])
                born_length[event.organism] = length
                births_by_length[length] += 1
                parent = event.detail.get("parent")
                insertions.birth(
                    event.organism, parent, event.detail["birth_mode"],
                    event.detail["code"], event.detail.get("inserted_words", 0),
                    event.tick,
                )
                if parent is not None and born_length.get(parent, 0) > len(SEED_PROGRAM):
                    fertile_expansions += 1
            elif event.kind == "TASK_SUCCESS":
                task_success[event.detail["task"]] += 1
        insertions.observe(world.programs.values(), world.tick)
        if world.tick % 1000 == 0:
            long_lived = [p for p in world.programs.values()
                          if len(p.code) > len(SEED_PROGRAM)]
            milestones.append({
                "tick": world.tick,
                "alive": len(world.programs),
                "expanded_alive": len(long_lived),
                "insertion_evidence": insertions.living(world.programs.values()),
                "expanded_parent_births": fertile_expansions,
                "births": world.total_births,
                "memory_stages": world.total_memory_stages,
                "memory_services": world.total_memory_services,
                "packet_stages": world.total_packet_stages,
                "fragment_deliveries": world.total_fragment_deliveries,
            })
    elapsed = time.perf_counter() - started
    world.validate()
    metrics = world.metrics()
    living_lengths = Counter(len(p.code) for p in world.programs.values())
    expanded = [p for p in world.programs.values()
                if len(p.code) > len(SEED_PROGRAM)]
    accounted = (sum(p.credit for p in world.programs.values())
                 + sum(packet.credit for queue in world.packet_queues for packet in queue)
                 + sum(p.inbox.credit for p in world.programs.values()
                       if p.inbox is not None)
                 + world.credits_spent + world.credits_lost)
    return {
        "seed": config.seed,
        "ticks": world.tick,
        "seconds": round(elapsed, 3),
        "ticks_per_second": round(world.tick / elapsed, 3),
        "metrics": metrics,
        "birth_lengths": dict(sorted(births_by_length.items())),
        "living_lengths": dict(sorted(living_lengths.items())),
        "largest_born_length": max(births_by_length, default=0),
        "expanded_parent_births": fertile_expansions,
        "expanded_living": len(expanded),
        "insertion_evidence": insertions.summary(world.programs.values()),
        "expanded_living_services": sum(p.successes for p in expanded),
        "milestones": milestones,
        "event_counts": dict(sorted(events.items())),
        "task_success": dict(sorted(task_success.items())),
        "credit_error": round(
            world.initial_credits + world.credits_issued - accounted, 9),
        "fingerprint": world.fingerprint(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/electronic-v2/vm-canary.json")
    parser.add_argument("--ticks", type=int, default=3000)
    parser.add_argument("--seeds", default="20261007,20261019")
    parser.add_argument(
        "--structural-rates", default=None,
        help="comma-separated insertion rates for a matched-seed diagnostic, e.g. 0,0.02",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trial-max-age", type=int,
                        help="diagnostic forced turnover; not a v2 world rule")
    args = parser.parse_args()
    if args.ticks <= 0:
        parser.error("--ticks must be positive")
    if args.trial_max_age is not None and args.trial_max_age <= 0:
        parser.error("--trial-max-age must be positive")
    base = json.loads(Path(args.config).read_text(encoding="utf-8"))
    seeds = [int(item) for item in args.seeds.split(",")]
    rates = ([float(item) for item in args.structural_rates.split(",")]
             if args.structural_rates is not None
             else [base["structural_mutation_rate"]])
    if len(seeds) < 2 or not rates or len(set(seeds)) != len(seeds):
        parser.error("at least two distinct seeds and one structural rate are required")
    results = []
    for seed in seeds:
        for rate in rates:
            result = run(
                Config(**{**base, "seed": seed,
                          "structural_mutation_rate": rate}),
                args.ticks, args.trial_max_age,
            )
            result["structural_mutation_rate"] = rate
            results.append(result)
    report = {
        "rules": RULE_VERSION,
        "config_without_seed": {key: value for key, value in base.items() if key != "seed"},
        "mode": ("accelerated diagnostic with forced-turnover intervention"
                 if args.trial_max_age is not None else
                 "accelerated diagnostic, not the persistent VM experiment"),
        "trial_max_age": args.trial_max_age,
        "seed_count": len(seeds),
        "structural_rates": rates,
        "results": results,
        "interpretation": (
            "Only a traced basal insertion locus and its exact word count as "
            "verified inheritance. Programmed copying is unresolved. "
            "Execution plus reproduction is not proof of a causal benefit or "
            "open-ended evolution."
        ),
    }
    data = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
