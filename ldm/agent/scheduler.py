"""调度器(方案 12 节 agent/scheduler.py):顺序运行多个任务,汇总结果。"""

from __future__ import annotations

from typing import Any

from ldm.agent.loop import AgentLoop, EpisodeResult
from ldm.core.schemas.task import Task


class Scheduler:
    """按顺序执行任务队列;同一 loop 实例复用注册表与状态库。"""

    def __init__(self, loop: AgentLoop):
        self.loop = loop

    def run_all(self, tasks: list[Task]) -> list[EpisodeResult]:
        results: list[EpisodeResult] = []
        for index, task in enumerate(tasks):
            results.append(self.loop.run_episode(task, episode_id=f"E{index + 1:03d}"))
        return results

    @staticmethod
    def summarize(results: list[EpisodeResult]) -> dict[str, Any]:
        """汇总:任务完成率(方案 10 节指标)。"""
        if not results:
            return {"episodes": 0, "task_completion_rate": 0.0}
        done = sum(1 for r in results if r.success)
        return {
            "episodes": len(results),
            "completed": done,
            "task_completion_rate": round(done / len(results), 3),
            "results": [r.summary() for r in results],
        }
