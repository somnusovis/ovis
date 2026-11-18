"""场景运行器:把 ScenarioSpec 变成可交互环境,驱动任意决策模型跑完整 episode。

- 真实部分:工作区文件真实落盘,filesystem 工具真实读写(走沙箱校验);
- 模拟部分:fake_processes / fake_connections 以受控 handler 覆盖
  process.inspect / network.sockets;fake pids 注入 WorldState,
  保证状态图与真实采集保持同一套协议;
- 故障注入:fail_first 让工具前 N 次调用抛 ToolError(瞬时故障)。

教师与学生走完全相同的环境构造,保证示范与考试可比。
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ldm.agent.loop import AgentLoop, EpisodeResult
from ldm.context.task_types import FULL_TOOLSET
from ldm.core.protocols.collector import Collector
from ldm.core.protocols.model_interface import DecisionModel
from ldm.core.schemas.observation import Observation
from ldm.core.schemas.trajectory import TrajectoryStep
from ldm.core.schemas.tool_spec import ToolSpec
from ldm.environment.hardware import HardwareCollector
from ldm.environment.network import NetworkCollector
from ldm.environment.runtime import RuntimeCollector
from ldm.environment.system import SystemCollector
from ldm.executor.sandbox import ToolError
from ldm.training.generator.scenario import ScenarioSpec


class ScenarioOverlayCollector(Collector):
    """把模拟进程 PID 注入 WorldState(替换真实进程列表,构造自洽的假机器)。"""

    name = "scenario_overlay"

    def __init__(self, fake_pids: list[int]):
        self.fake_pids = sorted(fake_pids)

    def collect(self) -> dict[str, Any]:
        return {"processes": list(self.fake_pids)}


@dataclass
class ScenarioRunResult:
    """一个模型在一个场景上的运行产物。"""

    spec: ScenarioSpec
    episode: EpisodeResult
    records: list[TrajectoryStep] = field(default_factory=list)
    workspace: str = ""

    @property
    def scenario_id(self) -> str:
        return self.spec.scenario_id


class ScenarioRunner:
    """环境交互器:spec → 可执行环境 → (records, episode result)。"""

    def __init__(
        self,
        granted_permissions: tuple[str, ...] = ("read", "query"),
        max_steps: int = 12,
        workroot: str | Path | None = None,
        keep_workspace: bool = False,
    ):
        self.granted_permissions = tuple(granted_permissions)
        self.max_steps = max_steps
        self.workroot = Path(workroot) if workroot else None
        self.keep_workspace = keep_workspace

    def run(self, model, spec: ScenarioSpec) -> ScenarioRunResult:
        """model: 任何满足 decide(context)->Decision 契约的对象
        (DecisionModel / Teacher 均可——训练闭环不区分这两者)。"""
        workspace = Path(tempfile.mkdtemp(prefix="ldm-scenario-", dir=self.workroot))
        prev_cwd = os.getcwd()
        try:
            self._materialize(spec, workspace)
            loop = self._build_loop(model, spec, workspace)
            try:
                episode = loop.run_episode(spec.task, episode_id=spec.scenario_id)
                records = loop.recorder.all()
            finally:
                loop.recorder.close()
                loop.close()
            return ScenarioRunResult(
                spec=spec,
                episode=episode,
                records=[r for r in records if r.episode_id == spec.scenario_id],
                workspace=str(workspace) if self.keep_workspace else "",
            )
        finally:
            os.chdir(prev_cwd)
            if not self.keep_workspace:
                shutil.rmtree(workspace, ignore_errors=True)

    # -- 内部 -----------------------------------------------------------------

    def _materialize(self, spec: ScenarioSpec, workspace: Path) -> None:
        for f in spec.files:
            target = workspace / f.path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f.content, encoding="utf-8")

    def _build_loop(self, model: DecisionModel, spec: ScenarioSpec, workspace: Path) -> AgentLoop:
        collectors = None
        if spec.fake_processes:
            # 用 overlay 替换真实进程列表,使状态图与模拟环境自洽
            collectors = [
                SystemCollector(),
                HardwareCollector(),
                NetworkCollector(),
                ScenarioOverlayCollector([p.pid for p in spec.fake_processes]),
                RuntimeCollector(),
            ]
        loop = AgentLoop(
            model=model,
            workspace=str(workspace),
            db_path=":memory:",
            granted_permissions=self.granted_permissions,
            max_steps=self.max_steps,
            fs_depth=2,
            fs_max_entries=500,
            tools=FULL_TOOLSET,
        )
        if collectors is not None:
            loop.env.collectors = collectors + [loop.env.fs_collector]
        self._install_simulations(loop, spec)
        return loop

    def _install_simulations(self, loop: AgentLoop, spec: ScenarioSpec) -> None:
        """以受控 handler 覆盖模拟工具(工具协议不变,仅替换实现)。"""
        if spec.fake_connections:
            payload = {
                "connections": [c.model_dump() for c in spec.fake_connections],
                "interfaces": [],
                "count": len(spec.fake_connections),
            }
            self._override(loop, "network.sockets", lambda **kw: dict(payload))
        if spec.fake_processes:
            procs = [p.model_dump() for p in spec.fake_processes]

            def inspect(pid: int | None = None) -> dict[str, Any]:
                if pid is not None:
                    match = [p for p in procs if p["pid"] == int(pid)]
                    if not match:
                        raise ToolError(f"process not accessible: pid={pid} (NoSuchProcess)")
                    return {"processes": match, "count": 1}
                return {"processes": procs, "count": len(procs)}

            self._override(loop, "process.inspect", inspect)
        for tool_id, times in spec.fail_first.items():
            if times <= 0:
                continue
            original = loop.registry.get_handler(tool_id)
            spec_obj = loop.registry.get_tool(tool_id)
            state = {"remaining": int(times)}

            def flaky(*args, _original=original, _state=state, **kwargs):
                if _state["remaining"] > 0:
                    _state["remaining"] -= 1
                    raise ToolError("simulated transient failure")
                return _original(**kwargs)

            loop.registry.register(spec_obj, flaky, force=True)

    @staticmethod
    def _override(loop: AgentLoop, tool_id: str, handler) -> None:
        spec_obj: ToolSpec = loop.registry.get_tool(tool_id)
        loop.registry.register(spec_obj, handler, force=True)


def check_expected(
    expected: dict[str, Any],
    stop_reason: str,
    final_reason: str | None,
    records: list[Any],
) -> tuple[bool, str]:
    """按标准答案判定任务是否真正完成(纯数据版,供 Evaluator / Reward 复用)。

    records 元素为 TrajectoryStep 或同构 dict(需有 decision/observation 字段)。
    """
    reason = final_reason or ""

    def _get(record: Any, key: str) -> Any:
        value = record.get(key) if isinstance(record, dict) else getattr(record, key)
        return value or {}

    if stop_reason != "finished":
        return False, f"not_finished:{stop_reason}"
    if "file" in expected:
        target = str(expected["file"]).replace("\\", "/")
        read_ok = any(
            (_get(r, "decision").get("tool_id") == "filesystem.read")
            and (_get(r, "observation").get("success") is True)
            and str(_get(r, "decision").get("arguments", {}).get("path", "")).replace("\\", "/").endswith(target)
            for r in records
        )
        if not read_ok:
            return False, "wrong_file_read"
        return True, reason
    if "found" in expected:
        if reason.startswith("found:") and str(expected["found"]) in reason:
            return True, reason
        return False, f"wrong_find:{reason}"
    if "port" in expected and "name" in expected:
        ok = reason == f"port_{expected['port']}_pid_{expected['pid']}_is_{expected['name']}"
        return ok, reason
    if "port" in expected and "pid" in expected:
        ok = reason == f"port_{expected['port']}_owner_pid_{expected['pid']}"
        return ok, reason
    # 无明确答案的场景(如列目录):以成功 finish 为准
    return True, reason


def expected_checker(spec: ScenarioSpec, result: EpisodeResult, records: list[TrajectoryStep]) -> tuple[bool, str]:
    """ScenarioRunResult 版判定(委托给纯数据版)。"""
    return check_expected(spec.expected, result.stop_reason, result.final_reason, records)


def observation_of(records: list[TrajectoryStep], step_index: int) -> Observation | None:
    """便捷:取某步的 Observation(已通过协议校验)。"""
    if 0 <= step_index < len(records):
        raw = records[step_index].observation
        try:
            return Observation.model_validate(raw)
        except Exception:
            return None
    return None
