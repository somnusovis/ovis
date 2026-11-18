"""Context Builder(方案 3.4 节):WorldState + 任务 → 结构化 DecisionContext。

流程(方案 6 节 Mermaid 图):
WorldState → Filter by Task → Compress → Check Budget → Context JSON
"""

from __future__ import annotations

import os
from typing import Any

from ldm.context import compressor
from ldm.context.selector import relevance_filter
from ldm.context.task_types import GOAL_IDENTIFY_PORT_OWNER, GOAL_INSPECT_PROCESS, GOAL_PORT_OWNER_DETAILS
from ldm.core.schemas.context import DecisionContext
from ldm.core.schemas.task import Task
from ldm.core.schemas.world_state import WorldState
from ldm.world.manager import StateManager


def _entity_pid(raw: Any) -> Any:
    """实体 ID/属性里的 PID 统一为 int(状态库以字符串存储)。"""
    return int(raw) if str(raw).isdigit() else raw


class ContextBuilder:
    """从 WorldState 和任务信息中提取相关上下文,生成模型输入。"""

    def __init__(
        self,
        budget_chars: int = 4096,
        max_history_steps: int = 5,
        default_tools: tuple[str, ...] | list[str] = (),
    ):
        self.budget_chars = budget_chars
        self.max_history_steps = max_history_steps
        self.default_tools = tuple(default_tools)

    def build(
        self,
        world_state: WorldState,
        task: Task,
        tools: list[str] | tuple[str, ...],
        history: list[dict[str, Any]],
        state_manager: StateManager | None = None,
    ) -> DecisionContext:
        """构建结构化上下文;state_manager 用于补充实体信息(如端口归属)。"""
        state_dict = world_state.model_dump(mode="json")
        state = relevance_filter(state_dict, task.to_dict())

        # 实体补充:从状态库取观察回写后的实体信息(端口归属/进程详情),
        # 对应方案 3.4 节上下文示例 network:[{"port":8080,"status":"LISTEN","pid":1234}]
        if task.goal in (GOAL_IDENTIFY_PORT_OWNER, GOAL_PORT_OWNER_DETAILS) and state_manager is not None:
            ports = []
            for e in state_manager.find_entities(type="port"):
                pid = None
                listens = state_manager.find_relations(name="listens_on", target=e.id)
                if listens:
                    pid = _entity_pid(listens[0].source.split(":", 1)[1])
                ports.append(
                    {
                        "id": e.id,
                        "port": e.attributes.get("port"),
                        "status": e.attributes.get("status"),
                        "pid": pid,
                    }
                )
            # 相关性筛选:只保留任务关心的端口
            target_port = task.parameters.get("port")
            if target_port is not None:
                ports = [p for p in ports if p.get("port") == target_port]
            ports = ports[:20]
            if ports:
                state["ports"] = ports

        if task.goal in (GOAL_INSPECT_PROCESS, GOAL_PORT_OWNER_DETAILS) and state_manager is not None:
            pid = task.parameters.get("pid")
            details = []
            if pid is not None:
                proc_entity = state_manager.get_entity(f"proc:{pid}")
                if proc_entity is not None:
                    details.append({"pid": pid, **proc_entity.attributes})
            else:
                for e in state_manager.find_entities(type="process")[:15]:
                    details.append({"pid": _entity_pid(e.id.split(":", 1)[1]), **e.attributes})
            if details:
                state["process_details"] = details

        tools = list(tools or self.default_tools)
        history = compressor.truncate_history(history, self.max_history_steps)

        context = DecisionContext(
            task=task,
            state=state,
            tools=tools,
            history=history,
        )
        # 预算控制:超限按优先级裁剪
        trimmed = compressor.enforce_budget(context.model_dump(mode="json"), self.budget_chars)
        return DecisionContext.model_validate(trimmed)


def file_abspath(state: dict[str, Any], name: str) -> str:
    """上下文中的相对文件名 → 绝对路径(供模型构造工具参数)。"""
    return os.path.abspath(os.path.join(state.get("cwd", os.getcwd()), name))
