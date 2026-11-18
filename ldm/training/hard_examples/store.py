"""错题集存储:评估阶段发现的失败样本(学生错在哪 + 教师正确动作)。

以 DatasetExample 同构格式持久化(JSONL),source 固定为 hard_example,
由 CurriculumSampler 按 hard_ratio 混入后续训练——这就是
"错误轨迹 → Hard Example Dataset → 重新训练" 的回灌闭环。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ldm.training.dataset.dataset import DatasetExample

SOURCE = "hard_example"


class HardExampleStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.items: list[DatasetExample] = []
        if self.path and self.path.exists():
            self.items = self._load(self.path)

    def add(
        self,
        context: dict[str, Any],
        teacher_decision: dict[str, Any],
        student_decision: dict[str, Any] | None = None,
        error_type: str = "",
        scenario_id: str = "",
        level: int = 0,
    ) -> DatasetExample:
        label = {
            "action_type": teacher_decision.get("action_type", "tool_call"),
            "tool_id": teacher_decision.get("tool_id"),
            "target_id": teacher_decision.get("target_id"),
            "arguments": teacher_decision.get("arguments") or {},
            "version": teacher_decision.get("version", "1.0"),
        }
        example = DatasetExample(
            context=context,
            label=label,
            level=level,
            scenario_id=scenario_id,
            source=SOURCE,
        )
        # 附带错误诊断信息(训练时不进入模型输入,便于人工审查)
        example.context.setdefault("_diagnostics", {})
        example.context["_diagnostics"] = {
            "error_type": error_type,
            "student_decision": student_decision or {},
        }
        self.items.append(example)
        self._flush(example)
        return example

    def all(self) -> list[DatasetExample]:
        return list(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def clear(self) -> None:
        self.items = []
        if self.path and self.path.exists():
            self.path.unlink()

    def _flush(self, example: DatasetExample) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(example.to_json(), ensure_ascii=True) + "\n")

    @staticmethod
    def _load(path: Path) -> list[DatasetExample]:
        items: list[DatasetExample] = []
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    items.append(DatasetExample.model_validate(json.loads(line)))
        return items
