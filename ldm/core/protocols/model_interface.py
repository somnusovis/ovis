"""决策模型抽象接口(方案 3.5 节)。

模型本身仅依赖该接口:decide(context) -> Decision。
允许使用 Dummy/规则策略、本地模型或远程 API 任意替换。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

from ldm.core.schemas.decision import Decision


class DecisionModel(ABC):
    """决策模型接口。"""

    @abstractmethod
    def decide(self, context: dict[str, Any]) -> Decision:
        """输入 Context Builder 产出的结构化上下文,输出合法 Decision。"""
        raise NotImplementedError

    def train_batch(
        self,
        context_batch: Sequence[dict[str, Any]],
        action_batch: Sequence[dict[str, Any]],
    ) -> float:
        """训练接口(方案 4 节):接受批次结构化输入,返回损失。

        规则/Dummy 模型无训练过程,默认抛出 NotImplementedError。
        """
        raise NotImplementedError(f"{type(self).__name__} 不支持训练")
