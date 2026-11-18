"""场景规格:一份可执行、可评分的合成环境描述。

ScenarioSpec 是纯数据(Pydantic 协议的一部分),不包含任何执行逻辑:
- files:工作区内要创建的文件(真实落盘,走真实 filesystem 工具);
- fake_processes / fake_connections:模拟的进程与套接字,由 Runner 以
  受控 handler 覆盖对应工具(环境交互器);
- fail_first:注入瞬时故障(工具前 N 次调用失败),制造错误恢复训练信号;
- expected:标准答案,供 Evaluator/Reward 判分;
- level:课程难度 1-8。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ldm.core.schemas.task import Task

MIN_LEVEL = 1
MAX_LEVEL = 8


class FileSpec(BaseModel):
    """工作区内的一个文件(相对路径)。"""

    path: str
    content: str = ""


class SimulatedProcess(BaseModel):
    """模拟进程。"""

    pid: int
    name: str
    cmdline: str = ""


class SimulatedConnection(BaseModel):
    """模拟套接字(网络观察响应)。"""

    laddr_addr: str = "0.0.0.0"
    laddr_port: int
    status: str = "LISTEN"
    pid: int | None = None


class ScenarioSpec(BaseModel):
    """一个合成训练/评估场景。"""

    scenario_id: str
    level: int
    task: Task
    files: list[FileSpec] = Field(default_factory=list)
    fake_processes: list[SimulatedProcess] = Field(default_factory=list)
    fake_connections: list[SimulatedConnection] = Field(default_factory=list)
    # tool_id -> 前几次调用失败(瞬时故障,训练错误恢复)
    fail_first: dict[str, int] = Field(default_factory=dict)
    # 标准答案:{"file": "...", "found": "...", "port": ..., "pid": ..., "name": "..."}
    expected: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0

    def has_simulated_tools(self) -> bool:
        return bool(self.fake_processes or self.fake_connections or self.fail_first)
