"""LDM — Local Decision Model。

低耦合、模块化的本地决策模型系统:环境采集、世界状态存储、工具插件、
上下文构建、决策模型接口、动作验证、执行与主循环。
各模块之间仅通过统一的 JSON/Pydantic 协议交互(方案见 deep-research-report.md)。
"""

__version__ = "0.1.0"

PROTOCOL_VERSION = "1.0"
