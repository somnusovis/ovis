"""Experience Layer — 持久化(Phase 11 §8)。

沿用仓库既有风格(JSONL,与 `hard_examples/store.py` 一致),而非引入 sqlite:
经验条数是**几十级**,不需要索引;JSONL 可 diff、可人工复核、可直接 grep。

布局:
    <dir>/strategies.jsonl   已验证策略(Experience)
    <dir>/failures.jsonl     过闸门前的原始失败轨迹(证据台账)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ldm.experience.schema import Experience

STRATEGIES_FILE = "strategies.jsonl"
FAILURES_FILE = "failures.jsonl"


class ExperienceStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    # -- 策略 ---------------------------------------------------------------

    @property
    def strategies_path(self) -> Path:
        return self.root / STRATEGIES_FILE

    def save(self, experiences: list[Experience]) -> Path:
        p = self.strategies_path
        with open(p, "w", encoding="utf-8") as fh:
            for e in experiences:
                fh.write(json.dumps(e.to_json(), ensure_ascii=True) + "\n")
        return p

    def load(self, statuses: tuple[str, ...] | None = None) -> list[Experience]:
        p = self.strategies_path
        if not p.exists():
            return []
        out: list[Experience] = []
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                e = Experience.from_json(json.loads(line))
                if statuses and e.status not in statuses:
                    continue
                out.append(e)
        return out

    # -- 原始失败(证据台账) ------------------------------------------------

    @property
    def failures_path(self) -> Path:
        return self.root / FAILURES_FILE

    def save_failures(self, records: list[dict[str, Any]]) -> Path:
        p = self.failures_path
        with open(p, "w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=True) + "\n")
        return p

    def load_failures(self) -> list[dict[str, Any]]:
        p = self.failures_path
        if not p.exists():
            return []
        with open(p, "r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
