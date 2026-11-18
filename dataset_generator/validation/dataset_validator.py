"""DatasetValidator(规范 21 节):12 项质量检查的编排器。

- 结构/语义/一致性检查基于 JSONL 行本身,可独立运行(CLI validate);
- 生成管线内还会用 SyntheticWorld 对每条轨迹做重放(trajectory.replay_episode),
  逐字段比对 Observation 与 next_state —— 这是 #8/#9 的强校验;
- #12 重复检测:按任务+世界内容指纹识别重复 episode(finish 切片按 step 布局区分)。

校验器只依赖 schema/world/tools,不依赖生成器内部(设计约束 25 节)。
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from dataset_generator.tools.registry import build_default_registry
from dataset_generator.validation import consistency, schema

MAX_STEPS = 8


class DatasetValidator:
    """对"按 episode 分组、按 step 排序"的轨迹记录做全部检查。"""

    def __init__(self, registry: dict | None = None):
        self.tool_ids = set(build_default_registry().keys()) if registry is None else set(registry)
        self.check_counter: Counter[str] = Counter()

    # -- 单 episode ------------------------------------------------------------
    def validate_episode(self, records: list[dict[str, Any]]) -> list[str]:
        """返回该 episode 的全部问题(空 = 通过)。"""
        problems: list[str] = []
        ordered = sorted(records, key=lambda r: r["step"])
        # 规范 16 节:注入的错误调用(invalid_target)+ 紧随的语义合法成功恢复 = 合法训练轨迹
        recovered: set[int] = set()
        sem_problems: list[list[str]] = [
            schema.check_decision_semantics(rec, self.tool_ids) for rec in ordered
        ]
        for i, rec in enumerate(ordered):
            err = rec["observation"].get("error") or {}
            if err.get("type") == "invalid_target" and i + 1 < len(ordered):
                nxt_ok = ordered[i + 1]["observation"].get("success") is True
                nxt_clean = not any("target type mismatch" in p or "target not present" in p
                                    or "unknown tool_id" in p for p in sem_problems[i + 1])
                if nxt_ok and nxt_clean:
                    recovered.add(i)
        for i, rec in enumerate(ordered):
            rec_problems = []
            for p in schema.check_record_structure(rec):
                self.check_counter["1_json_schema"] += 1
                rec_problems.append(f"step {rec['step']} [{p}]")
            for p in sem_problems[i]:
                # 恢复模式中的类型错配是规范 16 节要求的失败样例,不计违规
                if i in recovered and ("target type mismatch" in p or "target not present" in p):
                    continue
                self.check_counter["2_6_decision_semantics"] += 1
                rec_problems.append(f"step {rec['step']} [{p}]")
            for p in consistency.check_state_relations(rec["state"]):
                self.check_counter["7_relation_refs"] += 1
                rec_problems.append(f"step {rec['step']} [{p}]")
            for p in consistency.check_observation_consistency(rec):
                self.check_counter["8_observation_env"] += 1
                rec_problems.append(f"step {rec['step']} [{p}]")
            problems.extend(rec_problems)
        for i, rec in enumerate(ordered):
            nxt = ordered[i + 1] if i + 1 < len(ordered) else None
            for p in consistency.check_state_continuity(rec, nxt):
                self.check_counter["9_next_state"] += 1
                problems.append(p)
        for p in consistency.check_finish_semantics(ordered):
            self.check_counter["10_finish"] += 1
            problems.append(p)
        for p in consistency.check_loops(ordered, MAX_STEPS):
            self.check_counter["11_loops"] += 1
            problems.append(p)
        return problems

    # -- 文件级(CLI validate / stats) ------------------------------------------
    def validate_file(self, path: str | Path) -> dict[str, Any]:
        episodes, parse_errors = load_jsonl_episodes(path)
        valid_lines = 0
        invalid_lines = 0
        bad_episodes = 0
        fingerprints: dict[str, str] = {}
        duplicates = 0
        for episode_id, records in episodes.items():
            problems = self.validate_episode(records)
            if problems:
                bad_episodes += 1
                invalid_lines += len(records)
            else:
                valid_lines += len(records)
            fp = episode_fingerprint(records)
            if fp in fingerprints and fingerprints[fp] != episode_id:
                same_layout = _same_layout(episodes[fingerprints[fp]], records)
                if not same_layout:
                    duplicates += 1
                    problems = problems or []
                    problems.append("duplicate episode fingerprint")
                    bad_episodes += 1
                    invalid_lines += len(records)
                    valid_lines -= len(records)
            else:
                fingerprints[fp] = episode_id
        total_lines = valid_lines + invalid_lines
        return {
            "file": str(path),
            "episodes": len(episodes),
            "lines": total_lines + parse_errors,
            "parse_errors": parse_errors,
            "valid_episodes": len(episodes) - bad_episodes,
            "invalid_episodes": bad_episodes,
            "valid_lines": max(0, valid_lines),
            "invalid_lines": invalid_lines,
            "duplicates": duplicates,
            "checks_triggered": dict(self.check_counter),
        }


def _same_layout(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> bool:
    """finish 切片(单步、history 完整)与原 episode 末步布局不同,不算重复。"""
    return (len(a), len(a[-1]["context"]["history"])) == (len(b), len(b[-1]["context"]["history"]))


def episode_fingerprint(records: list[dict[str, Any]]) -> str:
    """episode 内容指纹:任务 + 末步已揭示世界的实质内容 + 动作序列。

    只用观察获得的信息(文件级校验看不到隐藏世界),但对内容敏感:
    版本号、文件大小、端口、进程组合等都会改变指纹。
    """
    last = records[-1]
    ents = [(e["type"], str(e["attributes"].get("path") or e["attributes"].get("name")),
             str(e["attributes"].get("size")), str(e["attributes"].get("version")),
             str(e["attributes"].get("pid")))
            for e in last["state"].get("entities", [])]
    actions = [(r["decision"].get("tool_id"), r["decision"].get("target_id"),
                json.dumps(r["decision"].get("arguments"), sort_keys=True))
               for r in records]
    payload = json.dumps({
        "goal": records[0]["task"].get("goal"),
        "params": records[0]["task"].get("parameters"),
        "entities": sorted(ents),
        "actions": actions,
    }, sort_keys=True, ensure_ascii=True)
    return hashlib.sha1(payload.encode()).hexdigest()


def load_jsonl_episodes(path: str | Path) -> tuple[dict[str, list[dict[str, Any]]], int]:
    """读取 JSONL,按 episode 分组并按 step 排序;返回 (episodes, 解析失败行数)。"""
    episodes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    parse_errors = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                parse_errors += 1
                continue
            episodes[str(rec.get("episode_id", "?"))].append(rec)
    for records in episodes.values():
        records.sort(key=lambda r: r.get("step", 0))
    return dict(episodes), parse_errors


def iter_jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)
