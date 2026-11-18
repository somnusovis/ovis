"""Run a read-only paired common-substrate assay against an active world."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.electronic.assay import common_substrate_assay, dominant_from_world, chinese_report


def main() -> int:
    parser = argparse.ArgumentParser(description="OVIS 主导程序与人工祖先的共同基质配对复测")
    parser.add_argument("--world", type=Path, required=True, help="只读来源世界目录")
    parser.add_argument("--output", type=Path, required=True, help="独立分析输出目录")
    parser.add_argument("--ticks", type=int, default=2400)
    parser.add_argument("--replicates", type=int, default=8)
    parser.add_argument("--seed", type=int, default=91000)
    parser.add_argument("--population", type=int, default=192)
    args = parser.parse_args()
    source = dominant_from_world(args.world)
    result = common_substrate_assay(source, ticks=args.ticks, replicates=args.replicates,
                                    seed=args.seed, population=args.population)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "assay.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    report = chinese_report(result)
    (args.output / "REPORT.md").write_text(report, encoding="utf-8")
    print(args.output / "REPORT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
