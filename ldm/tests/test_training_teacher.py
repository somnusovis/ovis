"""Teacher 协议与实现测试。"""

import pytest

from ldm.core.schemas.decision import Decision
from ldm.training.teacher.teacher import (
    DecisionModelTeacher,
    EnsembleTeacher,
    LLMTeacher,
    RuleTeacher,
)

CONTEXT = {
    "task": {"goal": "READ_CONFIG", "parameters": {}, "description": ""},
    "state": {"cwd": "/w", "files": ["config.yaml"]},
    "tools": ["filesystem.read", "filesystem.list"],
    "history": [],
}


def test_rule_teacher_produces_valid_decision():
    decision = RuleTeacher().decide(CONTEXT)
    parsed = Decision.model_validate(decision.model_dump(mode="json"))
    assert parsed.action_type in ("tool_call", "finish")


def test_decision_model_teacher_adapter():
    class Fixed:
        def decide(self, context):
            return Decision(action_type="finish", reason="ok")

    teacher = DecisionModelTeacher(Fixed(), name="fixed")
    assert teacher.name == "fixed"
    assert teacher.decide(CONTEXT).action_type == "finish"


def test_ensemble_follows_majority():
    class Wrong:
        def decide(self, context):
            return Decision(action_type="tool_call", tool_id="process.inspect")

    ensemble = EnsembleTeacher([RuleTeacher(), RuleTeacher(), Wrong()])
    decision = ensemble.decide(CONTEXT)
    assert decision.tool_id in ("filesystem.read", None)  # 多数派(规则教师)
    assert ensemble.last_disagreement is True  # 少数派存在,标记分歧


def test_ensemble_requires_teachers():
    with pytest.raises(ValueError):
        EnsembleTeacher([])


def test_llm_teacher_is_extension_point():
    with pytest.raises(NotImplementedError):
        LLMTeacher().decide(CONTEXT)
