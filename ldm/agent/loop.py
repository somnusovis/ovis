"""Agent Loop(方案 3.8 节):主逻辑独立于模型,保证模型替换灵活。

流程:
1. 收集(Collector 更新 State,同步进状态库)
2. 构建 Context → DecisionModel.decide → Decision
3. Validator 校验 → Executor 执行 → Observation
4. apply_observation 更新 WorldState → 记录 Snapshot/Diff
5. 重复直至 action_type=finish 或达到终止条件;每步记录 TrajectoryStep
"""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ldm.agent.termination import TerminationPolicy
from ldm.context.builder import ContextBuilder
from ldm.context.task_types import DEFAULT_TOOLSET
from ldm.core.logging_utils import get_json_logger, log_json
from ldm.core.protocols.model_interface import DecisionModel
from ldm.core.schemas.decision import Decision
from ldm.core.schemas.observation import Observation
from ldm.core.schemas.task import Task
from ldm.core.schemas.trajectory import TrajectoryStep
from ldm.data.trajectory import TrajectoryRecorder
from ldm.environment.manager import EnvironmentManager
from ldm.executor.executor import ToolExecutor
from ldm.executor.validator import Validator
from ldm.tools.capability import DEFAULT_GRANTED_PERMISSIONS
from ldm.tools.registry import build_default_registry
from ldm.world.manager import StateManager
from ldm.world.store import SqliteStateStore

logger = get_json_logger("ldm.agent")


@dataclass
class EpisodeResult:
    """一次任务的运行结果。"""

    episode_id: str
    task: Task
    success: bool
    stop_reason: str
    steps: int
    decisions: list[Decision] = field(default_factory=list)
    final_reason: str | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "goal": self.task.goal,
            "success": self.success,
            "stop_reason": self.stop_reason,
            "steps": self.steps,
            "final_reason": self.final_reason,
        }


class AgentLoop:
    """完整决策-执行循环。workspace 提供时切换进程工作目录,
    使环境采集、工具沙箱与状态图共享同一 cwd 基准。"""

    def __init__(
        self,
        model: DecisionModel,
        workspace: str | Path | None = None,
        db_path: str = ":memory:",
        granted_permissions: tuple[str, ...] | list[str] = DEFAULT_GRANTED_PERMISSIONS,
        max_steps: int = 20,
        invalid_action_limit: int = 3,
        budget_chars: int = 4096,
        fs_depth: int = 2,
        fs_max_entries: int = 500,
        tools: tuple[str, ...] | list[str] = DEFAULT_TOOLSET,
        trajectory_path: str | Path | None = None,
    ):
        self.model = model
        if workspace:
            os.chdir(workspace)  # 单 Agent 进程内统一 cwd 基准
        self.env = EnvironmentManager(fs_depth=fs_depth, fs_max_entries=fs_max_entries)
        self.store = SqliteStateStore(db_path)
        self.state = StateManager(self.store)
        self.registry = build_default_registry()
        self.validator = Validator(self.registry, granted_permissions=granted_permissions, state_manager=self.state)
        self.executor = ToolExecutor(self.registry)
        self.context_builder = ContextBuilder(budget_chars=budget_chars, default_tools=tools)
        self.policy = TerminationPolicy(max_steps=max_steps, invalid_action_limit=invalid_action_limit)
        self.tools = tuple(tools)
        self.recorder = TrajectoryRecorder(path=trajectory_path)

    def run_episode(self, task: Task, episode_id: str | None = None) -> EpisodeResult:
        """执行一个任务直到 finish 或终止条件。"""
        episode_id = episode_id or f"E{uuid.uuid4().hex[:8]}"
        history: list[dict[str, Any]] = []
        decisions: list[Decision] = []
        invalid_streak = 0
        stop_reason = ""
        final_reason: str | None = None

        step = 1
        while True:
            world_state = self.env.collect()
            self.state.sync_world_state(world_state)

            context = self.context_builder.build(
                world_state, task, list(self.tools), history, state_manager=self.state
            )
            context_dict = context.model_dump(mode="json")
            state_before = world_state.model_dump(mode="json")

            started = time.perf_counter()
            decision = self.model.decide(context_dict)
            decisions.append(decision)

            # 终止检查(finish / 上限)
            should_stop, reason = self.policy.check(step, decision, invalid_streak)

            observation: Observation
            if decision.action_type == "tool_call":
                validation = self.validator.validate(decision)
                if validation.ok:
                    observation = self.executor.execute(decision)
                    invalid_streak = 0
                else:
                    invalid_streak += 1
                    observation = Observation(
                        tool_id=decision.tool_id or "unknown",
                        success=False,
                        error=f"{validation.code}: {validation.reason}",
                    )
                    log_json(
                        logger,
                        {"event": "invalid_decision", "step": step, "code": validation.code, "reason": validation.reason},
                    )
            else:  # finish
                observation = Observation(tool_id="agent.finish", success=True, data={"reason": decision.reason})

            # 状态回写 + Diff
            next_state = self.env.collect()
            changes = self.state.apply_observation(observation)
            self.state.sync_world_state(next_state, record_snapshot=bool(changes))

            history.append(
                {
                    "step": step,
                    "decision": decision.model_dump(mode="json"),
                    "observation": _compact_observation(observation),
                }
            )
            self.recorder.add(
                TrajectoryStep(
                    step=step,
                    episode_id=episode_id,
                    state=state_before,
                    context=context_dict,
                    decision=decision.model_dump(mode="json"),
                    observation=observation.model_dump(mode="json"),
                    next_state=next_state.model_dump(mode="json"),
                )
            )
            log_json(
                logger,
                {
                    "event": "step",
                    "episode_id": episode_id,
                    "step": step,
                    "action_type": decision.action_type,
                    "tool_id": decision.tool_id,
                    "success": observation.success,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                },
            )

            if should_stop:
                stop_reason = reason
                final_reason = decision.reason
                break
            step += 1

        success = stop_reason == "finished" and (final_reason or "").startswith(("read_completed", "found:", "listed", "port_", "proc_"))
        return EpisodeResult(
            episode_id=episode_id,
            task=task,
            success=success,
            stop_reason=stop_reason,
            steps=len(decisions),
            decisions=decisions,
            final_reason=final_reason,
        )

    def close(self) -> None:
        self.state.close()


def _compact_observation(observation: Observation) -> dict[str, Any]:
    """历史记录中的观察摘要(方案 6 节压缩策略):保留成败/错误/小体量数据。

    完整观察数据由 Executor 写入状态库(apply_observation),模型通过
    上下文中的状态片段(如 ports/process_details)按需获取,避免 history 膨胀。
    """
    payload = observation.model_dump(mode="json")
    data = payload.get("data")
    if isinstance(data, dict):
        compact = {}
        for key, value in data.items():
            if isinstance(value, list):
                compact[f"{key}_count"] = len(value)
                compact[key] = value[:5]
            elif isinstance(value, str) and len(value) > 200:
                compact[key] = value[:200] + "...(truncated)"
            else:
                compact[key] = value
        payload["data"] = compact
    return payload
