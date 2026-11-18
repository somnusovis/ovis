"""环境采集模块(方案 3.1 节)。

子采集器:system / hardware / filesystem / process / network / runtime,
由 manager 汇总为统一的 WorldState JSON。各采集器失败时返回空片段,不阻塞整体。
"""

from ldm.environment.manager import EnvironmentManager

__all__ = ["EnvironmentManager"]
