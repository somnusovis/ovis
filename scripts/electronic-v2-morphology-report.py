"""Read one committed v2 checkpoint and write a concise Chinese phenotype report."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.electronic_v2 import RULE_VERSION
from simulation.electronic_v2.core import SEED_PROGRAM, World, decode
from simulation.electronic_v2.insertion_trace import InsertionTrace
from simulation.electronic_v2.phenotype import phenotype


def examine(directory: Path) -> dict:
    path = (directory / "world-v2.sqlite3").resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        try:
            metadata = dict(db.execute(
                "SELECT key,value FROM metadata WHERE key IN ('rules','runtime')"
            ))
            if metadata.get("rules") != RULE_VERSION:
                raise ValueError("v2 report rule mismatch")
            tick, fingerprint, raw = db.execute(
                "SELECT tick,fingerprint,payload FROM checkpoints "
                "ORDER BY tick DESC LIMIT 1"
            ).fetchone()
            world = World.restore(json.loads(raw))
            if world.fingerprint() != fingerprint:
                raise ValueError("v2 checkpoint fingerprint mismatch")
            metrics_row = db.execute(
                "SELECT payload FROM metrics WHERE tick=?", (tick,)
            ).fetchone()
            metrics = json.loads(metrics_row[0]) if metrics_row else world.metrics()
            programs = list(world.programs.values())
            insertions = InsertionTrace()
            for organism, parent, mode, born, code_json in db.execute(
                "SELECT id,parent,birth_mode,born,code FROM ancestry ORDER BY id"
            ):
                inherited_code = json.loads(code_json)
                parent_code = insertions.codes.get(parent)
                inserted_words = (max(0, len(inherited_code) - len(parent_code))
                                  if parent_code is not None else 0)
                insertions.birth(organism, parent, mode, inherited_code,
                                 inserted_words, born)
            insertions.observe(programs, tick)

            def executed_inserted_word(program) -> bool:
                return any(
                    marker.address < len(program.ip_counts)
                    and program.ip_counts[marker.address] > 0
                    for marker in insertions.carriers.get(program.id, ())
                )

            counts = Counter(tuple(p.code) for p in programs)
            code, dominant_count = counts.most_common(1)[0] if counts else ((), 0)
            dominant = [p for p in programs if tuple(p.code) == code]
            sample = max(dominant, key=lambda p: (p.successes, p.offspring, -p.id)) if dominant else None
            offspring_modes = dict(db.execute(
                "SELECT birth_mode,count(*) FROM ancestry WHERE parent=? "
                "GROUP BY birth_mode", (sample.id,)
            )) if sample else {}
            long = [p for p in programs if len(p.code) > len(SEED_PROGRAM)]
            lineage = []
            parent_id = sample.id if sample else None
            while parent_id is not None and len(lineage) < 128:
                row = db.execute(
                    "SELECT id,parent,birth_mode,born,genotype,offspring,code "
                    "FROM ancestry WHERE id=?", (parent_id,)
                ).fetchone()
                if row is None:
                    break
                lineage.append({
                    "id": row[0], "parent": row[1], "birth_mode": row[2],
                    "born": row[3], "genotype": row[4], "offspring": row[5],
                    "length": len(json.loads(row[6])),
                })
                parent_id = row[1]
            runtime = json.loads(metadata.get("runtime", "{}"))
            return {
                "rules": RULE_VERSION, "tick": tick, "fingerprint": fingerprint,
                "alive": len(programs), "births": metrics["births"],
                "basal_births": metrics.get("basal_births", 0),
                "structural_births": metrics.get("structural_births", 0),
                "memory_stages": metrics.get("memory_stages", 0),
                "memory_services": metrics.get("memory_services", 0),
                "packet_stages": metrics.get("packet_stages", 0),
                "fragments_exchanged": metrics.get("fragments_exchanged", 0),
                "lengths": dict(sorted(Counter(len(p.code) for p in programs).items())),
                "long_alive": len(long),
                "long_with_verified_inserted_word_executed": sum(
                    executed_inserted_word(p) for p in long),
                "insertion_living": insertions.living(programs),
                "verified_basal_insertions": len(insertions.origins),
                "unresolved_insertions": insertions.unresolved_insertions,
                "dominant": {
                    "count": dominant_count,
                    "share": round(dominant_count / len(programs), 6) if programs else 0,
                    "genotype": sample.genotype if sample else None,
                    "length": len(code),
                    "morphology": phenotype(list(code)) if code else None,
                    "members_with_verified_inserted_word_executed": sum(
                        executed_inserted_word(p) for p in dominant),
                    "sample": ({
                        "id": sample.id, "generation": sample.generation,
                        "successes": sample.successes, "offspring": sample.offspring,
                        "offspring_modes": offspring_modes,
                        "ip_counts": sample.ip_counts,
                        "traced_insertions": [
                            {"origin": marker.origin,
                             "address": marker.address,
                             "word": marker.word,
                             "depth": marker.depth,
                             "executions": sample.ip_counts[marker.address]}
                            for marker in insertions.carriers.get(sample.id, ())
                            if marker.address < len(sample.ip_counts)
                        ],
                    } if sample else None),
                    "instructions": [
                        {"address": index, "opcode": decode(word)[0].name,
                         "arg": decode(word)[1]}
                        for index, word in enumerate(code)
                    ],
                },
                "sample_lineage": lineage,
                "host": runtime.get("host", {}),
                "interpretation": (
                    "An engineered substrate with observed inheritance and execution. "
                    "Dominance alone does not prove causally superior adaptation or "
                    "open-ended evolution."
                ),
            }
        finally:
            db.rollback()


def markdown(report: dict) -> str:
    d = report["dominant"]
    sample = d["sample"]
    lines = [
        f"# OVIS v2 电子体态观察：T{report['tick']}", "",
        f"规则：`{report['rules']}`；检查点：`{report['fingerprint']}`。",
        (f"存活 {report['alive']}；累计出生 {report['births']}，其中人工基质基础复制 "
         f"{report['basal_births']}、插字出生 {report['structural_births']}。"),
        (f"长于 {len(SEED_PROGRAM)} 字的活体 {report['long_alive']}，其中可追溯基础复制插字"
         f"且该插字位点确已执行 {report['long_with_verified_inserted_word_executed']}。"),
        (f"可追溯基础复制插字 {report['verified_basal_insertions']} 次；"
         f"无法按此方法定位的扩展 {report['unresolved_insertions']} 次。"), "",
        "## 同 tick 主导程序", "",
        (f"代码型 `{d['genotype']}`：{d['count']}/{report['alive']} "
         f"（{d['share']:.1%}），长度 {d['length']} 字；遗传体态 "
         f"`{d['morphology']['id'] if d['morphology'] else '无'}`"
         f"（{d['morphology']['role'] if d['morphology'] else '无' }）。"),
        (f"该代码型中执行了可追溯插字位点的活体 "
         f"{d['members_with_verified_inserted_word_executed']}；代表个体 #{sample['id']} "
         f"G{sample['generation']}，已完成任务 {sample['successes']}，已生子代 "
         f"{sample['offspring']}（基础复制 {sample['offspring_modes'].get('basal', 0)}，"
         f"程序分裂 {sample['offspring_modes'].get('programmed', 0)}）。"
         if sample else "世界已灭绝。"),
        "", "| 地址 | 指令 | 参数 | 代表个体执行次数 |", "|---:|---|---:|---:|",
    ]
    for item in d["instructions"]:
        index = item["address"]
        count = sample["ip_counts"][index] if sample else 0
        lines.append(f"| {index} | {item['opcode']} | {item['arg']} | {count} |")
    lines += [
        "", "## 其他行为证据", "",
        (f"正确带预存 {report['memory_stages']}、完整跨期带服务 "
         f"{report['memory_services']}；正确包变换 {report['packet_stages']}、"
         f"片段交换 {report['fragments_exchanged']}。"),
        (f"代表个体主亲代路径追溯 {len(report['sample_lineage'])} 代；"
         "详细 ID、出生方式和长度见同目录 JSON。"),
        ("插字位点由基础复制出生及亲子代码重建；程序分裂来源不确定，死亡个体的逐地址执行"
         "无法从历史记录补证。"),
        "", "这些计数来自同一已提交 tick。基础复制和奖励由人工定义；主导占比、遗传与执行"
        "不能单独证明因果适应或开放式进化。", "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = examine(args.world)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in (
        ("latest.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n"),
        ("latest.md", markdown(report)),
    ):
        path = args.output_dir / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
    print(markdown(report))


if __name__ == "__main__":
    main()
