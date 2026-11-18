"""Dataset Builder:把 Trajectory JSONL 转成 (context, correct action) 训练样本。

输入是统一的 Trajectory 协议(方案 2.5 节),因此任何 Teacher
(规则/LLM/人工)产出的轨迹都能进同一套训练管道。

样本形态:
    {"context": DecisionContext JSON, "label": Decision JSON,
     "level": 1-8, "scenario_id": "...", "source": "teacher|hard_example"}

过滤规则:
- Validator 拒绝的决策(PERMISSION_DENIED / INVALID_*)不入集——那是环境问题,
  不是要模仿的行为;
- 工具执行失败的决策默认保留(错误恢复本身就是要学的技能),
  可用 `drop_failed_steps=True` 关闭。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

BLOCKING_ERROR_PREFIXES = ("PERMISSION_DENIED", "INVALID_PARAMS", "TOOL_NOT_FOUND", "INVALID_TARGET", "PATH_FORBIDDEN")


class DatasetExample(BaseModel):
    """一条监督样本:(context) → 正确动作。"""

    context: dict[str, Any]
    label: dict[str, Any]
    level: int = 0
    scenario_id: str = ""
    source: str = "teacher"  # teacher | hard_example

    def to_json(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class DatasetBuilder:
    """轨迹 → 样本。scenario_index 提供 episode_id → (level, scenario_id) 元数据。"""

    def build(
        self,
        records: list[dict[str, Any]],
        scenario_index: dict[str, dict[str, Any]] | None = None,
        drop_failed_steps: bool = False,
        source: str = "teacher",
    ) -> list[DatasetExample]:
        scenario_index = scenario_index or {}
        examples: list[DatasetExample] = []
        for record in records:
            decision = record.get("decision") or {}
            observation = record.get("observation") or {}
            context = record.get("context") or {}
            episode_id = str(record.get("episode_id") or "")
            meta = scenario_index.get(episode_id, {})
            level = int(meta.get("level", 0))

            error = str(observation.get("error") or "")
            if any(error.startswith(prefix) for prefix in BLOCKING_ERROR_PREFIXES):
                continue  # 环境拒绝的动作不是示范
            if drop_failed_steps and observation.get("success") is False:
                continue

            label = {
                "action_type": decision.get("action_type", "tool_call"),
                "tool_id": decision.get("tool_id"),
                "target_id": decision.get("target_id"),
                "arguments": decision.get("arguments") or {},
                "version": decision.get("version", "1.0"),
            }
            examples.append(
                DatasetExample(
                    context=context,
                    label=label,
                    level=level,
                    scenario_id=meta.get("scenario_id", episode_id),
                    source=source,
                )
            )
        return examples

    def from_trajectories(
        self,
        records_by_scenario: list[tuple[dict[str, Any], list[dict[str, Any]]]],
        drop_failed_steps: bool = False,
        source: str = "teacher",
    ) -> list[DatasetExample]:
        """便捷入口:[(spec_dict, records), ...] → 样本列表。"""
        all_records: list[dict[str, Any]] = []
        index: dict[str, dict[str, Any]] = {}
        for spec, records in records_by_scenario:
            scenario_id = str(spec.get("scenario_id", ""))
            index[scenario_id] = {"level": spec.get("level", 0), "scenario_id": scenario_id}
            all_records.extend(records)
        return self.build(all_records, scenario_index=index, drop_failed_steps=drop_failed_steps, source=source)

    @staticmethod
    def save_jsonl(examples: list[DatasetExample], path: str) -> int:
        import json
        from pathlib import Path

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            for example in examples:
                fh.write(json.dumps(example.to_json(), ensure_ascii=True) + "\n")
        return len(examples)

    @staticmethod
    def load_jsonl(path: str) -> list[DatasetExample]:
        import json
        from pathlib import Path

        examples: list[DatasetExample] = []
        with open(Path(path), "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    examples.append(DatasetExample.model_validate(json.loads(line)))
        return examples
