"""执行器抽象接口(方案 3.7 节)。"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ldm.core.schemas.decision import Decision
from ldm.core.schemas.observation import Observation


class ExecutorProtocol(ABC):
    """执行经过验证的工具调用并生成 Observation。"""

    @abstractmethod
    def execute(self, decision: Decision) -> Observation:
        raise NotImplementedError
