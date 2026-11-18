"""DatasetLoader:dataset_generator 产出的 Trajectory JSONL → 训练/评估样本。

输入是规范 10 节记录格式:
    {episode_id, step, task, state{entities,relations}, context{difficulty,
     train_role, history}, available_tools, decision, observation, next_state, done}

输出为 DatasetExample(context/label 同构格式),其中 context 已归一化为
模型输入:{"task", "state", "tools", "history", "_meta"}。episode 元数据
(task/difficulty/train_role/episode_id/step)保留在 context["_meta"],
供评估分层统计,模型编码器忽略未知键。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ldm.training.dataset.dataset import DatasetExample

# 与 DatasetBuilder 一致的纪律:被环境拒绝的决策(教师故意注入的
# permission_denied / invalid_target 演示等)不是要模仿的行为,
# 不进训练集,也不进逐步评分。
# 注意数据集记录的 observation.error 是结构化 dict {"type": ...}(运行时为字符串)。
BLOCKING_ERROR_TYPES = frozenset({"permission_denied", "invalid_target", "invalid_params", "tool_not_found"})


def _is_blocking(record: dict[str, Any]) -> bool:
    error = (record.get("observation") or {}).get("error")
    if isinstance(error, dict):
        return str(error.get("type") or "") in BLOCKING_ERROR_TYPES
    text = str(error or "")
    return any(text.startswith(p) for p in ("PERMISSION_DENIED", "INVALID_PARAMS", "TOOL_NOT_FOUND", "INVALID_TARGET"))


def record_to_context(record: dict[str, Any]) -> dict[str, Any]:
    """规范 10 节记录 → 模型输入 context(数据集格式)。"""
    return {
        "task": {"goal": (record.get("task") or {}).get("goal", ""),
                 "parameters": dict((record.get("task") or {}).get("parameters") or {})},
        "state": {
            "entities": list((record.get("state") or {}).get("entities") or []),
            "relations": list((record.get("state") or {}).get("relations") or []),
        },
        "tools": [t.get("tool_id") for t in record.get("available_tools") or [] if t.get("tool_id")],
        "history": list((record.get("context") or {}).get("history") or []),
        "_meta": {
            "episode_id": record.get("episode_id", ""),
            "step": record.get("step", 0),
            "difficulty": (record.get("context") or {}).get("difficulty", ""),
            "train_role": (record.get("context") or {}).get("train_role", ""),
            "task_goal": (record.get("task") or {}).get("goal", ""),
        },
    }


def record_to_label(record: dict[str, Any]) -> dict[str, Any]:
    decision = record.get("decision") or {}
    return {
        "action_type": decision.get("action_type", "tool_call"),
        "tool_id": decision.get("tool_id"),
        "target_id": decision.get("target_id"),
        "arguments": dict(decision.get("arguments") or {}),
    }


def load_split(path: str | Path, limit: int | None = None, drop_blocking: bool = True) -> list[DatasetExample]:
    """加载一个 split 的 JSONL 为样本列表(按 episode 分组保序)。

    drop_blocking=True 时跳过被环境拒绝的步骤(与 DatasetBuilder 同一口径)。
    """
    examples: list[DatasetExample] = []
    with open(Path(path), "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            record = json.loads(line)
            if drop_blocking and _is_blocking(record):
                continue
            examples.append(DatasetExample(
                context=record_to_context(record),
                label=record_to_label(record),
                scenario_id=str(record.get("episode_id", "")),
                source="teacher",
            ))
            if limit is not None and len(examples) >= limit:
                break
    return examples


def load_hard_negatives(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    """加载 hard_negative.jsonl(HardNegativeRecord dict 列表)。"""
    records: list[dict[str, Any]] = []
    with open(Path(path), "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            records.append(json.loads(line))
            if limit is not None and len(records) >= limit:
                break
    return records


def hard_negative_context(record: dict[str, Any]) -> dict[str, Any]:
    """HardNegativeRecord → 模型输入 context(无历史,工具表为全集)。"""
    from ldm.model.decision_model import DATASET_TOOL_IDS

    return {
        "task": {"goal": record.get("goal") or (record.get("task") or {}).get("goal", ""),
                 "parameters": dict((record.get("task") or {}).get("parameters") or {})},
        "state": {
            "entities": list((record.get("state") or {}).get("entities") or []),
            "relations": list((record.get("state") or {}).get("relations") or []),
        },
        "tools": list(DATASET_TOOL_IDS),
        "history": [],
        "_meta": {"episode_id": record.get("episode_id", ""), "step": record.get("step", 0)},
    }
