"""决策模型模块(方案 4 节)。

- decision_model.RuleBasedModel:规则/Dummy 策略,用于跑通 Agent Loop 与验收。
- decision_model.TorchDecisionModel:结构化决策模型骨架
  (实体编码器 + Relation-aware Transformer + Action/Target/Arguments 三头),
  参数规模可配置,torch 可用时才可实例化。
"""

from ldm.model.decision_model import RuleBasedModel, TorchDecisionModel, ModelConfig

__all__ = ["RuleBasedModel", "TorchDecisionModel", "ModelConfig"]
