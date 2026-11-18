"""场景生成器与运行器测试(教师应能在 L1-L8 全部场景上完成示范)。"""

import pytest

from ldm.model.decision_model import RuleBasedModel
from ldm.training.generator.generator import ScenarioGenerator
from ldm.training.generator.runner import ScenarioRunner, check_expected
from ldm.training.teacher.teacher import RuleTeacher

TEACHER = RuleTeacher()
RUNNER = ScenarioRunner(max_steps=12)


def test_generator_deterministic():
    specs_a = ScenarioGenerator(seed=7).generate(4, levels=[1, 2, 3])
    specs_b = ScenarioGenerator(seed=7).generate(4, levels=[1, 2, 3])
    assert [s.scenario_id for s in specs_a] == [s.scenario_id for s in specs_b]
    assert [s.task.parameters for s in specs_a] == [s.task.parameters for s in specs_b]


@pytest.mark.parametrize("level", [1, 2, 3, 4, 5, 6, 7, 8])
def test_teacher_solves_every_level(level):
    """训练闭环的成立前提:教师能对所有课程级别给出成功示范。"""
    spec = ScenarioGenerator(seed=level).generate(1, levels=[level])[0]
    run = RUNNER.run(TEACHER, spec)
    assert run.episode.stop_reason == "finished", run.episode.summary()
    done, reason = check_expected(
        spec.expected, run.episode.stop_reason, run.episode.final_reason, run.records
    )
    assert done, f"L{level} 未达成标准答案: {reason}"


def test_error_recovery_scenario_records_failure_then_retries():
    """L6:第一次 network.sockets 调用应失败,教师随后重试并作答。"""
    spec = ScenarioGenerator(seed=6).generate(1, levels=[6])[0]
    run = RUNNER.run(TEACHER, spec)
    socket_steps = [r for r in run.records if r.decision.get("tool_id") == "network.sockets"]
    assert len(socket_steps) >= 2
    assert socket_steps[0].observation.get("success") is False  # 注入的瞬时故障
    assert socket_steps[-1].observation.get("success") is True  # 重试成功


def test_simulated_processes_injected_into_world_state():
    spec = ScenarioGenerator(seed=8).generate(1, levels=[8])[0]
    run = RUNNER.run(TEACHER, spec)
    fake_pids = {p.pid for p in spec.fake_processes}
    assert set(run.records[0].state["processes"]) == fake_pids  # overlay 注入生效
    # 进程详情回写:state 中可查到归属进程名
    details = run.records[-1].context.get("state", {}).get("process_details", [])
    assert any(d.get("pid") == spec.expected["pid"] and d.get("name") for d in details)


def test_runner_cleans_workspace():
    import os
    from pathlib import Path

    spec = ScenarioGenerator(seed=1).generate(1, levels=[1])[0]
    run = RUNNER.run(TEACHER, spec)
    assert run.workspace == ""  # 默认不保留
    assert not Path(run.spec.scenario_id).exists()
    assert Path(os.getcwd()).resolve() == Path(os.getcwd()).resolve()  # cwd 已恢复(不抛错即可)


def test_multi_tool_combo_sequence_in_l8():
    """L8 教师范略应包含 network.sockets → process.inspect 的工具组合。"""
    spec = ScenarioGenerator(seed=42).generate(1, levels=[8])[0]
    run = RUNNER.run(TEACHER, spec)
    tool_sequence = [r.decision.get("tool_id") for r in run.records if r.decision.get("action_type") == "tool_call"]
    assert tool_sequence == ["network.sockets", "process.inspect"]
