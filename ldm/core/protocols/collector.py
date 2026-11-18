"""环境采集器抽象接口(方案 3.1 节)。"""

from __future__ import annotations

from typing import Any

from abc import ABC, abstractmethod


class Collector(ABC):
    """单个采集子模块:输出部分状态字典,由 EnvironmentManager 汇总为 WorldState。"""

    name: str = "collector"

    @abstractmethod
    def collect(self) -> dict[str, Any]:
        """返回该子模块负责的状态片段,如 {"system": {...}}。采集失败应返回空片段而非抛异常。"""
        raise NotImplementedError
