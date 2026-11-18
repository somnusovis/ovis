"""教师 Agent(训练闭环第一阶段:Agent 教模型)。

Teacher 与 DecisionModel 遵循同一决策契约:decide(context) -> Decision。
区别在角色:Teacher 产出**高质量示范轨迹**作为训练标签,因此:

- 必须可换:RuleTeacher(确定性、免费、可大批量)/ LLMTeacher(更强泛化)/
  EnsembleTeacher(多教师投票)/ 未来的人工专家标注;
- 只依赖 core 协议,不依赖具体 Agent Loop 实现——任何能对
  DecisionContext 给出合法 Decision 的系统都可以当老师。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

from ldm.core.protocols.model_interface import DecisionModel
from ldm.core.schemas.decision import Decision
from ldm.model.decision_model import RuleBasedModel


class Teacher(ABC):
    """教师协议:与 DecisionModel 相同的 decide 契约 + 标识。"""

    name: str = "teacher"

    @abstractmethod
    def decide(self, context: dict[str, Any]) -> Decision:
        raise NotImplementedError


class RuleTeacher(Teacher):
    """规则教师:包装内置规则策略,确定性、可无限生成示范。"""

    def __init__(self, rules: RuleBasedModel | None = None):
        self._rules = rules or RuleBasedModel()
        self.name = "rule"

    def decide(self, context: dict[str, Any]) -> Decision:
        return self._rules.decide(context)


class DecisionModelTeacher(Teacher):
    """适配器:任何 DecisionModel(包括已训练的 LDM)都可担任教师
    (例如用上一代模型给新场景预标注,再人工/规则复核)。"""

    def __init__(self, model: DecisionModel, name: str = "decision_model"):
        self._model = model
        self.name = name

    def decide(self, context: dict[str, Any]) -> Decision:
        return self._model.decide(context)


class EnsembleTeacher(Teacher):
    """多教师集成:逐个询问,取多数一致的 tool_id;无一致时退回首选教师。

    用于提升示范质量:规则教师与 LLM 教师结论一致才写入标签,
    不一致的样本可标记为"待复核"进入人工审核队列。
    """

    def __init__(self, teachers: Sequence[Teacher], tie_breaker: Teacher | None = None):
        if not teachers:
            raise ValueError("EnsembleTeacher 需要至少一个教师")
        self.teachers = list(teachers)
        self.tie_breaker = tie_breaker or self.teachers[0]
        self.name = "ensemble(" + "+".join(getattr(t, "name", t.__class__.__name__) for t in self.teachers) + ")"
        self.last_disagreement: bool = False

    def decide(self, context: dict[str, Any]) -> Decision:
        decisions = [t.decide(context) for t in self.teachers]
        self.last_disagreement = False

        tool_votes: dict[tuple, int] = {}
        for d in decisions:
            key = (d.action_type, d.tool_id)
            tool_votes[key] = tool_votes.get(key, 0) + 1
        best_key, votes = max(tool_votes.items(), key=lambda kv: kv[1])
        if votes == 1 and len(decisions) > 1:
            self.last_disagreement = True  # 完全不一致,交由 tie_breaker
            return self.tie_breaker.decide(context)

        winner = next(d for d in decisions if (d.action_type, d.tool_id) == best_key)
        self.last_disagreement = votes < len(decisions)
        return winner


class LLMTeacher(Teacher):
    """LLM 教师扩展点(Claude / DeepSeek / 本地大模型…)。

    接入方式:子类实现 `_llm_decide`,把 DecisionContext 序列化为提示词,
    要求模型只输出符合 Decision 协议的 JSON,再用 `Decision.model_validate`
    校验——非法输出应重试或降级,绝不让自由文本进入轨迹。

    本仓库不绑定任何具体 LLM 服务,保持训练系统与教师实现解耦。
    """

    name = "llm"

    def decide(self, context: dict[str, Any]) -> Decision:
        raise NotImplementedError(
            "LLMTeacher 是扩展点:请子类实现 _llm_decide() 接入具体服务"
        )

    def _llm_decide(self, context: dict[str, Any]) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError
