"""Trajectory 层(规范 10/25 节):Scenario + Task + GroundTruth -> Trajectory -> Dataset。

EpisodeBuilder 编排一次 episode 的生成:
    plan(TaskGenerator) -> world(ScenarioBuilder) -> task 落地 -> GT solve -> 教师执行
并在每个环节做一致性校验:
- GT 答案必须与任务计划的目标摆放一致(世界生成 bug 会导致整集废弃,而不是错误标签);
- 教师每步 target 断言(见 teacher.py);
- 生成的 records 直接是规范 10 节的 JSONL 行格式(dict)。
"""

from __future__ import annotations

import random
from typing import Any, Optional

from dataset_generator.generator.ground_truth import GroundTruth, GroundTruthEngine, InfeasibleTask
from dataset_generator.generator.scenario import ScenarioBuilder, UNIVERSES
from dataset_generator.generator.teacher import EpisodeDropped, EpisodeResult, RuleTeacher
from dataset_generator.generator.task import TaskGenerator
from dataset_generator.tools.registry import build_default_registry, execute
from dataset_generator.world.state import KnownView


class EpisodeBuilder:
    """按 goal/difficulty/fault 构建单个 episode。"""

    def __init__(self, rng: random.Random, universe_name: str, id_range: tuple[int, int]):
        self.rng = rng
        self.universe = UNIVERSES[universe_name]
        self.id_range = id_range
        self.task_gen = TaskGenerator(rng, self.universe)
        self.gt_engine = GroundTruthEngine()
        self.teacher = RuleTeacher(rng, registry=build_default_registry())

    def build(self, episode_id: str, goal: str, difficulty: str, fault_kind: Optional[str]) -> EpisodeResult:
        plan = self.task_gen.make_plan(goal, difficulty, fault_kind)
        world, facts = ScenarioBuilder(self.rng, self.universe, self.id_range).build(plan.request)
        task = self.task_gen.finalize(plan, world, facts)
        gt = self.gt_engine.solve(task, world)
        self._cross_check(plan, gt, world, facts)
        return self.teacher.generate(episode_id, task, world, gt, difficulty, plan.fault)

    # -- GT 与计划摆放的交叉校验(规范 11 节:标签必须来自世界事实) --------------
    def _cross_check(self, plan: Any, gt: GroundTruth, world: Any, facts: dict[str, Any]) -> None:
        goal = plan.goal
        answer = gt.answer
        teach = plan.teach
        if goal in ("FIND_FILE", "READ_FILE", "FIND_CONFIG"):
            expected_paths = {teach.get("target_path"), teach.get("answer_path")} - {None}
            if str(answer.get("path")) not in expected_paths:
                raise InfeasibleTask(f"GT path {answer.get('path')} not in plan placement {expected_paths}")
        elif goal == "LIST_DIRECTORY":
            if str(answer.get("path")) != teach.get("target_directory"):
                raise InfeasibleTask("GT list target != planned directory")
        elif goal == "FIND_PROCESS":
            if answer.get("target") != facts.get("target_process_id"):
                raise InfeasibleTask("GT process != planned target process")
        elif goal == "FIND_PORT_OWNER":
            if (answer.get("target") != facts.get("target_process_id")
                    or answer.get("port") != facts.get("target_process_port")):
                raise InfeasibleTask("GT port owner != planned process/port")
        elif goal == "FIND_PROCESS_PORT":
            if answer.get("process_entity_id") != facts.get("target_process_id"):
                raise InfeasibleTask("GT process != planned target process")
        elif goal == "INSPECT_RUNTIME":
            target_id = answer.get("target")
            entity = world.get(str(target_id)) if target_id else None
            expected_id = facts.get("target_runtime_id")
            if expected_id is not None and target_id != expected_id:
                raise InfeasibleTask("GT runtime != planned target runtime")
            if entity is None or entity.type != "runtime":
                raise InfeasibleTask("GT runtime target is not a runtime entity")
        elif goal == "TRACE_PROCESS":
            if answer.get("target") != facts.get("target_process_id"):
                raise InfeasibleTask("GT traced process != planned target process")

    # -- FINISH_DECISION 切片(规范 7.10 节) ------------------------------------
    @staticmethod
    def finish_slice(episode_id: str, base: EpisodeResult) -> Optional[dict[str, Any]]:
        """把 base episode 的收尾 finish 作为一个独立 1 步 episode 再训练一次:
        state 已包含目标证据、历史显示答案已定位,正确决策是立即 finish(不再调用工具)。"""
        if not base.records:
            return None
        last = base.records[-1]
        if not last["done"]:
            return None
        return {
            "episode_id": episode_id,
            "step": 0,
            "task": dict(last["task"]),
            "state": last["state"],
            "context": {
                "difficulty": base.difficulty,
                "train_role": "finish",
                "history": [dict(h) for h in base.history],
            },
            "available_tools": last["available_tools"],
            "decision": {"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}},
            "observation": {"tool_id": "finish", "success": True, "data": {}, "error": None},
            "next_state": {"added_entities": [], "added_relations": []},
            "done": True,
        }


def replay_episode(world: Any, records: list[dict[str, Any]]) -> list[str]:
    """用同一世界对轨迹做重放校验(规范 21 节 #8/#9):返回问题列表。

    重放不依赖生成器内部状态:从 bootstrap 视图开始,重新执行每个 decision,
    逐字段比较 Observation 与 next_state 增量。仅被 dataset_validator 调用。
    """
    problems: list[str] = []
    machine = next(iter(world.by_type("machine")))
    agent_user = str(machine.attributes.get("user", "root"))
    view = KnownView.bootstrap(world)
    registry = build_default_registry()
    for rec in records:
        decision = rec["decision"]
        obs = execute(registry, world, view, decision, agent_user).model_dump()
        if obs != rec["observation"]:
            problems.append(f"step {rec['step']}: observation mismatch on replay")
        delta = view.update_from_observation(obs, world)
        if delta != rec["next_state"]:
            problems.append(f"step {rec['step']}: next_state mismatch on replay")
        if rec["done"]:
            break
    return problems
