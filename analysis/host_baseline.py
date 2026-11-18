"""Phase-0 host baseline for the OVIS v3 audit.

Runs the existing v2.4 world engine purely in memory (no persistent world is
opened, created or written) and measures wall time, process CPU and RSS for a
fixed number of ticks.  Results are written as one JSON file so the numbers can
be cited by ``docs/v3/implementation-map.md``.

This script is analysis-only: it never participates in any runtime decision.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import psutil  # noqa: E402

from simulation.electronic_v24 import RULE_VERSION, SCHEMA_VERSION  # noqa: E402
from simulation.electronic_v24.core import Config, World  # noqa: E402

CONFIG_PATH = ROOT / "configs/electronic-v24/vm-canary.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261023)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "studies/v3-baseline/host-baseline.json")
    args = parser.parse_args()

    base = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config = Config(**{**base, "seed": args.seed})
    world = World(config)

    process = psutil.Process()
    process.cpu_percent(None)  # prime the CPU counter
    rss_before = process.memory_info().rss
    started = time.monotonic()
    population_min = 10**9
    population_max = 0
    executed_total = 0
    for _ in range(args.ticks):
        world.step()
        alive = len(world.programs)
        population_min = min(population_min, alive)
        population_max = max(population_max, alive)
        executed_total += world.metrics().get("executed_instructions", 0)
    wall = time.monotonic() - started
    cpu_times = process.cpu_times()
    rss_after = process.memory_info().rss

    report = {
        "purpose": "phase-0 resource baseline; disposable in-memory v2.4 world",
        "rules": RULE_VERSION,
        "schema": SCHEMA_VERSION,
        "config_path": str(CONFIG_PATH.relative_to(ROOT)),
        "seed": args.seed,
        "ticks": args.ticks,
        "reached_tick": world.tick,
        "population_final": len(world.programs),
        "population_min": population_min,
        "population_max": population_max,
        "wall_seconds": round(wall, 3),
        "ticks_per_second": round(args.ticks / wall, 3),
        "cpu_seconds_process": round(cpu_times.user + cpu_times.system, 3),
        "rss_mb_before": round(rss_before / 1048576, 2),
        "rss_mb_after": round(rss_after / 1048576, 2),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "note": (
            "executed_total counts the cumulative metric reset behaviour of "
            "World.metrics and is informational only."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
