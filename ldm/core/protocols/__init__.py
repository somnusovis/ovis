"""模块抽象接口(方案 3.1/3.5/3.7 节):只要符合接口即可替换实现。"""

from ldm.core.protocols.collector import Collector
from ldm.core.protocols.executor import ExecutorProtocol
from ldm.core.protocols.model_interface import DecisionModel

__all__ = ["Collector", "DecisionModel", "ExecutorProtocol"]
