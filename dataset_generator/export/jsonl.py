"""JSONL 导出与数据集统计(规范 18/22/23 节)。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from dataset_generator.generator.teacher import EpisodeResult

SPLIT_RATIOS = {"train": 0.8, "valid": 0.1, "test": 0.1}


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> int:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(records)


def flatten_episode(result: EpisodeResult) -> list[dict[str, Any]]:
    return list(result.records)


def compute_stats(split_data: dict[str, list[dict[str, Any]]],
                  hard_negatives: list[dict[str, Any]],
                  counters: dict[str, Any]) -> dict[str, Any]:
    """生成 stats.json 内容(规范 23 节输出格式)。"""
    task_counter: Counter[str] = Counter()
    task_steps: Counter[str] = Counter()
    tool_counter: Counter[str] = Counter()
    difficulty_counter: Counter[str] = Counter()
    role_counter: Counter[str] = Counter()
    error_counter: Counter[str] = Counter()
    finish_steps = 0
    error_recovery_steps = 0
    total_steps = 0
    total_episodes = 0

    for _split, records in split_data.items():
        by_episode: dict[str, list[dict[str, Any]]] = {}
        for rec in records:
            by_episode.setdefault(rec["episode_id"], []).append(rec)
            total_steps += 1
            task_counter[rec["task"]["goal"]] += 1
            task_steps[rec["context"]["train_role"]] += 1
            tool_counter[rec["decision"].get("tool_id") or "finish"] += 1
            role_counter[rec["context"]["train_role"]] += 1
            if rec["decision"].get("action_type") == "finish":
                finish_steps += 1
            if rec["context"]["train_role"] == "error_recovery":
                error_recovery_steps += 1
            if not rec["observation"].get("success"):
                error_counter[(rec["observation"].get("error") or {}).get("type", "?")] += 1
        for _eid, rs in by_episode.items():
            difficulty_counter[rs[0]["context"]["difficulty"]] += 1
        total_episodes += len(by_episode)

    neg_kinds: Counter[str] = Counter()
    for n in hard_negatives:
        for cand in n.get("negatives", []):
            neg_kinds[cand.get("kind", "?")] += 1

    def pct(n: int, d: int) -> float:
        return round(100.0 * n / d, 1) if d else 0.0

    return {
        "episodes": total_episodes,
        "decision_steps": total_steps,
        "tasks": {g: {"steps": c, "percent": pct(c, total_steps)} for g, c in task_counter.most_common()},
        "tools": {t: {"calls": c, "percent": pct(c, total_steps)} for t, c in tool_counter.most_common()},
        "difficulty": {d: {"episodes": difficulty_counter[d], "percent": pct(difficulty_counter[d], total_episodes)}
                       for d in ("easy", "medium", "hard")},
        "roles": {r: {"steps": role_counter[r], "percent": pct(role_counter[r], total_steps)}
                  for r in role_counter},
        "role_targets": counters.get("role_targets", {}),
        "finish_steps": finish_steps,
        "error_recovery_steps": error_recovery_steps,
        "failed_observations": sum(error_counter.values()),
        "error_types": dict(error_counter.most_common()),
        "hard_negatives": {"records": len(hard_negatives), "kinds": dict(neg_kinds.most_common())},
        "splits": {s: {"episodes": len({r["episode_id"] for r in recs}),
                       "steps": len(recs)}
                   for s, recs in split_data.items()},
        "generated": counters.get("generated", total_episodes),
        "valid": counters.get("valid", total_episodes),
        "invalid": counters.get("invalid", 0),
        "filtered": counters.get("filtered", 0),
        "drop_reasons": counters.get("drop_reasons", {}),
        "avg_steps_per_episode": round(total_steps / total_episodes, 2) if total_episodes else 0.0,
    }


def print_stats(stats: dict[str, Any]) -> None:
    """规范 23 节的终端输出格式。"""
    print(f"Episodes:          {stats['episodes']}")
    print(f"Decision steps:    {stats['decision_steps']}")
    print(f"Valid:             {stats['valid']}")
    print(f"Invalid:           {stats['invalid']}")
    print(f"Filtered:          {stats['filtered']}")
    print()
    print("Tasks (by steps):")
    for goal, info in stats["tasks"].items():
        print(f"  {goal:<18} {info['percent']:>5}%  ({info['steps']})")
    print()
    print("Tool distribution:")
    for tool, info in stats["tools"].items():
        print(f"  {tool:<20} {info['percent']:>5}%  ({info['calls']})")
    print()
    print("Difficulty (by episodes):")
    for d, info in stats["difficulty"].items():
        print(f"  {d:<8} {info['percent']:>5}%  ({info['episodes']})")
    print()
    print("Step roles:")
    for r, info in stats["roles"].items():
        print(f"  {r:<16} {info['percent']:>5}%  ({info['steps']})")
    print()
    print(f"Finish steps:        {stats['finish_steps']}")
    print(f"Error-recovery steps:{stats['error_recovery_steps']}")
    print(f"Failed observations: {stats['failed_observations']}")
    for etype, c in stats["error_types"].items():
        print(f"  {etype:<22} {c}")
    print(f"Avg steps/episode:   {stats['avg_steps_per_episode']}")
    print(f"Hard negatives:      {stats['hard_negatives']['records']} records")
