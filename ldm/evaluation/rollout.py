"""交互式 rollout 评估(Phase 9 §14):策略在全新 Synthetic World 上执行任务。

用 dataset_generator 的 EpisodeBuilder 构造带隐藏世界与 Ground Truth 的新
episode,策略逐步决策(registry.execute 真实执行、KnownView 逐步揭示),
按 GT 证据链判定任务完成:
- success = 在步数预算内 finish,且 GT 链中 note ∈ {answer, confirm} 的
  证据步骤(tool_id, target_id)都以成功观察出现过。

指标:task_completion_rate / invalid_action_rate / steps_to_goal /
recovery_rate(出现工具失败后仍完成的比例)。
"""

from __future__ import annotations

import random
from statistics import mean
from typing import Any

from dataset_generator.generator.scenario import UNIVERSES
from dataset_generator.generator.sampler import Sampler
from dataset_generator.generator.trajectory import EpisodeBuilder
from dataset_generator.tools.registry import build_default_registry, execute
from dataset_generator.world.state import KnownView

EVIDENCE_NOTES = ("answer", "confirm")
INVALID_PREFIXES = ("PERMISSION_DENIED", "INVALID_", "TOOL_NOT_FOUND", "PATH_FORBIDDEN")
DATASET_TOOLS = ["filesystem.list", "filesystem.stat", "filesystem.read", "process.list",
                 "process.inspect", "network.sockets", "network.interfaces", "runtime.list", "service.list"]


def gt_evidence(gt: Any) -> list[tuple[str, str | None]]:
    """GT 链中必须成功出现的 (tool_id, target_id) 步骤(按链序)。"""
    out = []
    for step in gt.chain:
        if step.get("note") in EVIDENCE_NOTES and step.get("action_type") == "tool_call":
            out.append((str(step.get("tool_id")), step.get("target_id")))
    return out


def _covers(trajectory: list[dict[str, Any]], evidence: list[tuple[str, str | None]]) -> bool:
    """证据覆盖:每个 (tool, target) 在轨迹中都有成功观察(允许乱序)。"""
    for (tool_id, target_id) in evidence:
        hit = any(
            rec["decision"].get("tool_id") == tool_id
            and (target_id is None or rec["decision"].get("target_id") == target_id)
            and rec["observation"].get("success") is True
            for rec in trajectory
        )
        if not hit:
            return False
    return True


def build_episodes(n_episodes: int, universe: str, seed: int, id_range: tuple[int, int] = (30000, 39999)):
    """用与正式数据生成完全相同的管线构造新 episode(世界 + GT + 任务)。"""
    import yaml
    from pathlib import Path

    cfg_path = Path(__file__).parents[2] / "dataset_generator" / "configs" / "generator.yaml"
    cfg = {}
    if cfg_path.exists():
        with open(cfg_path, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
    rng = random.Random(seed)
    sampler = Sampler(rng, cfg.get("sampler"))
    builder = EpisodeBuilder(random.Random(rng.randint(0, 2**31 - 1)), universe, id_range)
    assert universe in UNIVERSES
    episodes = []
    attempts = 0
    while len(episodes) < n_episodes and attempts < n_episodes * 4 + 100:
        attempts += 1
        builder.task_gen.large_file_prob = sampler.large_file_prob
        goal, difficulty, fault_kind = sampler.sample()
        try:
            result = builder.build(f"R{attempts:06d}", goal, difficulty, fault_kind)
        except Exception:  # noqa: BLE001 - 生成失败换一个
            continue
        episodes.append(result)
    return episodes


def rollout_episode(policy: Any, result: Any, max_steps: int = 8) -> dict[str, Any]:
    """单 episode 交互执行。policy.decide(context) → decision dict。"""
    world = result.world
    task = result.task
    machine = next(iter(world.by_type("machine")))
    agent_user = str(machine.attributes.get("user", "root"))
    view = KnownView.bootstrap(world)
    registry = build_default_registry()
    trajectory: list[dict[str, Any]] = []
    invalid_decisions = 0
    stop_reason = "max_steps"
    for step in range(max_steps):
        context = {
            "task": {"goal": task.goal, "parameters": dict(task.parameters)},
            "state": view.serialize(),
            "tools": list(DATASET_TOOLS),
            "history": [
                {"step": i, "action": rec["decision"],
                 "observation": {"tool_id": rec["observation"].get("tool_id"),
                                 "success": rec["observation"].get("success"),
                                 "error_type": (rec["observation"].get("error") or {}).get("type")
                                 if rec["observation"].get("error") else None}}
                for i, rec in enumerate(trajectory)
            ],
        }
        decision = policy.decide(context)
        if hasattr(decision, "model_dump"):
            decision = decision.model_dump(mode="json")
        obs = execute(registry, world, view, decision, agent_user)
        obs_dict = obs.model_dump()
        error = str((obs_dict.get("error") or {}).get("type") or "")
        if any(error.startswith(p) for p in INVALID_PREFIXES):
            invalid_decisions += 1
        trajectory.append({"decision": {k: decision.get(k) for k in ("action_type", "tool_id", "target_id", "arguments")},
                           "observation": obs_dict})
        view.update_from_observation(obs_dict, world)
        if decision.get("action_type") == "finish":
            stop_reason = "finished"
            break
    evidence = gt_evidence(result.gt)
    success = stop_reason == "finished" and _covers(trajectory, evidence)
    had_failure = any(not rec["observation"].get("success") and rec["decision"].get("action_type") != "finish"
                      for rec in trajectory)
    return {
        "task": task.goal,
        "difficulty": result.difficulty,
        "steps": len(trajectory),
        "success": success,
        "stop_reason": stop_reason,
        "invalid_decisions": invalid_decisions,
        "had_failure": had_failure,
        "decisions": len(trajectory),
    }


def rollout_eval(policy: Any, n_episodes: int, universe: str, seed: int, max_steps: int = 8) -> dict[str, Any]:
    """多 episode rollout → §14 指标。"""
    episodes = build_episodes(n_episodes, universe, seed)
    records = [rollout_episode(policy, ep, max_steps=max_steps) for ep in episodes]
    n = len(records)
    successes = [r for r in records if r["success"]]
    with_failure = [r for r in records if r["had_failure"]]
    invalid_total = sum(r["invalid_decisions"] for r in records)
    decisions_total = sum(r["decisions"] for r in records)
    by_task: dict[str, list] = {}
    for r in records:
        by_task.setdefault(r["task"], []).append(r)
    return {
        "episodes": n,
        "task_completion_rate": round(len(successes) / n, 4) if n else 0.0,
        "invalid_action_rate": round(invalid_total / max(1, decisions_total), 4),
        "steps_to_goal_mean": round(mean(r["steps"] for r in successes), 2) if successes else None,
        "steps_to_goal_by_task": {t: round(mean(x["steps"] for x in rs if x["success"]), 2)
                                  for t, rs in sorted(by_task.items()) if any(x["success"] for x in rs)},
        "recovery_rate": round(sum(1 for r in with_failure if r["success"]) / len(with_failure), 4) if with_failure else None,
        "with_failure_episodes": len(with_failure),
        "by_task_completion": {t: round(sum(1 for x in rs if x["success"]) / len(rs), 4)
                               for t, rs in sorted(by_task.items())},
        "by_difficulty_completion": {
            d: round(sum(1 for x in records if x["difficulty"] == d and x["success"]) / max(1, sum(1 for x in records if x["difficulty"] == d)), 4)
            for d in ("easy", "medium", "hard")
        },
    }
