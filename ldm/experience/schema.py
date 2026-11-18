"""Experience Layer — 推理侧经验记忆(Phase 11)。

与 `ldm/training/hard_examples/store.py` 的**本质区别**:

- HardExampleStore 是**训练侧**:失败 → 训练样本 → 重训 → 经验固化进**权重**;
- Experience 是**推理侧**:失败 → 策略 → 推理时检索注入 → 经验留在**外部结构**,权重不动。

Phase 12 的假设("固定模型参数,Memory 开/关")只有后者能证。

本模块只定义**数据契约**(schema)。持久化见 `store.py`,检索见 `retriever.py`,
偏置编译见 `compile.py`,挖掘见 `extractor.py`。

设计要点:经验必须是**结构化**的。`strategy: "socket -> pid -> process"` 这种
自由文本对结构化策略模型是不可消费的(要消费就得加 LLM 解析,违反 LDM 定位)。
因此 `when` 是结构化前置条件,`then` 是结构化决策先验。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Status = Literal["candidate", "testing", "verified", "deprecated"]

# 经验来源(可追溯)
Source = Literal["failure_mining", "hard_example_store", "human", "import"]


class ExperienceWhen(BaseModel):
    """结构化前置条件。**全部满足**才命中(AND 语义)。

    不做语义相似度、不引入 LLM —— 只做精确结构匹配,保证可复现。
    """

    history_has_tools: list[str] = Field(default_factory=list)
    """history 中必须出现过的工具 id(全部出现)。"""

    history_lacks_tools: list[str] = Field(default_factory=list)
    """history 中必须**未**出现过的工具 id(一个都不能有)。"""

    state_has_types: list[str] = Field(default_factory=list)
    """state.entities 中必须存在的实体 type(全部存在)。"""

    task_params: list[str] = Field(default_factory=list)
    """task.parameters 中必须存在的键(只查存在性,不查值)。"""

    def signature(self) -> str:
        """规范化签名片段(排序后拼接,保证确定性)。"""
        parts: list[str] = []
        if self.history_has_tools:
            parts.append("has:" + ",".join(sorted(self.history_has_tools)))
        if self.history_lacks_tools:
            parts.append("miss:" + ",".join(sorted(self.history_lacks_tools)))
        if self.state_has_types:
            parts.append("types:" + ",".join(sorted(self.state_has_types)))
        if self.task_params:
            parts.append("params:" + ",".join(sorted(self.task_params)))
        return "|".join(parts)


class ExperienceThen(BaseModel):
    """结构化决策先验。编译为 logits 偏置(见 `compile.py`)。"""

    prefer_tools: dict[str, float] = Field(default_factory=dict)
    """工具 id → 正向偏置权重(>0 鼓励)。"""

    avoid_tools: dict[str, float] = Field(default_factory=dict)
    """工具 id → 负向偏置权重(>0 表示抑制;编译时取负)。"""

    prefer_target_types: dict[str, float] = Field(default_factory=dict)
    """实体 type → 正向偏置权重。"""

    prefer_target_path_prefix_of: dict[str, float] = Field(default_factory=dict)
    """任务参数名 → 权重。实体 `attributes.path` 是该参数值的**路径前缀**时加权。

    用途:实测发现 REAL_FAILURE 的主导模式是**目录导航失败**
    (26/26 从未列到目标目录),而 GT 的导航正是"沿 directory 参数的路径前缀逐级下钻"。
    该规则从 context 现算,跨 episode 可迁移(不依赖具体实体 id)。
    """

    avoid_repeat_targets: float = 0.0
    """已在本 episode history 里被同一工具作用过的实体,按此权重**降权**。

    实测:58% 的 REAL_FAILURE episode 出现重复 list 调用(占全部 list 调用 26%)。
    """


class Experience(BaseModel):
    """一条已验证策略。"""

    id: int
    goal: str
    """任务目标(检索主键之一),如 FIND_PORT_OWNER。"""

    when: ExperienceWhen = Field(default_factory=ExperienceWhen)
    then: ExperienceThen = Field(default_factory=ExperienceThen)

    confidence: float = 0.5
    status: Status = "candidate"
    usage: int = 0
    """被检索并注入的次数(用于 Phase 13 的价值评估)。"""

    evidence: list[str] = Field(default_factory=list)
    """产生该经验的 episode id(可追溯、可复核)。"""

    source: Source = "failure_mining"

    note: str = ""
    """人类可读说明。**仅供人读,不参与任何决策路径**。"""

    # -- 检索 ---------------------------------------------------------------

    def canonical_key(self) -> str:
        """检索键 = goal + when 的结构签名。精确匹配用。"""
        sig = self.when.signature()
        return f"{self.goal}|{sig}" if sig else self.goal

    def matches(self, context: dict[str, Any]) -> bool:
        """结构化匹配:goal 相等 + when 全部满足。"""
        task = context.get("task") or {}
        if str(task.get("goal") or "") != self.goal:
            return False

        called = _history_tool_ids(context.get("history") or [])
        if not set(self.when.history_has_tools) <= called:
            return False
        if set(self.when.history_lacks_tools) & called:
            return False

        if self.when.state_has_types:
            types = {str(e.get("type") or "") for e in _state_entities(context)}
            if not set(self.when.state_has_types) <= types:
                return False

        if self.when.task_params:
            params = task.get("parameters") or {}
            if not set(self.when.task_params) <= set(params):
                return False

        return True

    # -- 序列化 -------------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Experience":
        return cls.model_validate(data)


# ---------------------------------------------------------------------------
# 辅助:兼容两种 history 记录形态
#   数据集格式: {"step":0, "action": {...}, "observation": {...}}
#   运行时格式: {"step":0, "decision": {...}, "observation": {...}}
# ---------------------------------------------------------------------------

def _history_tool_ids(history: list[Any]) -> set[str]:
    ids: set[str] = set()
    for entry in history:
        if not isinstance(entry, dict):
            continue
        action = entry.get("action") or entry.get("decision") or {}
        if isinstance(action, dict) and action.get("tool_id"):
            ids.add(str(action["tool_id"]))
        # finish 步没有 tool_id,但"已 finish"是重要条件,单独记
        if isinstance(action, dict) and action.get("action_type") == "finish":
            ids.add("finish")
    return ids


def _state_entities(context: dict[str, Any]) -> list[dict[str, Any]]:
    state = context.get("state") or {}
    entities = state.get("entities")
    return [e for e in entities if isinstance(e, dict)] if isinstance(entities, list) else []
