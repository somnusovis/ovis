"""Experience Layer — 轨迹采集(Phase 11 前置)。

把冻结策略(frozen policy)放到**新构造**的 episode 上自由行动,记录**完整轨迹**,
供 `failure_classifier` / `extractor` 消费。

为什么不用 `ldm/evaluation/rollout.py`:`rollout_episode` 只回传汇总指标
(success/steps/...),**不保留轨迹与观察内容**。经验挖掘必须看到"模型当时看到了什么",
否则无法判断失败是"没拿到答案"还是"拿到了但没按 GT 规程确认"。

数据隔离纪律(沿用 Phase 10 §十七):
- 本模块默认在 `mine` 宇宙(30000-39999)构造 episode —— 与 train/valid/test/unseen
  四个宇宙的实体 ID 段完全错开,故挖掘集与任何评测集天然不相交。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dataset_generator.tools.registry import build_default_registry, execute
from dataset_generator.world.state import KnownView
from ldm.evaluation.rollout import DATASET_TOOLS, build_episodes, gt_evidence

# 与 rollout.py 保持一致:这些前缀算"非法动作"
INVALID_PREFIXES = ("PERMISSION_DENIED", "INVALID_", "TOOL_NOT_FOUND", "PATH_FORBIDDEN")


def load_policy(run_dir: str | Path):
    """加载冻结策略(用于经验实验的**唯一** policy,避免与训练混在一起)。"""
    from ldm.evaluation.exp_eval import _load_model

    model, ckpt_name = _load_model(Path(run_dir))
    return model, ckpt_name


def rollout_with_trace(policy: Any, result: Any, max_steps: int = 8,
                       bias: Any = None) -> dict[str, Any]:
    """单 episode 交互执行,返回**完整轨迹**(含每步观察与当时可见实体)。

    与 `rollout_episode` 的唯一区别:保留 trajectory / 每步可见实体 / GT 链,
    判定口径(success = finished 且覆盖 evidence)保持一致。

    `bias`:可选。两种形态:
      - `BiasPair` —— 固定偏置,整集注入;
      - 可调用对象 `f(context) -> BiasPair | None` —— **逐 context 条件注入**
        (见 `inject.Injector`)。这是推荐形态:固定注入会废掉经验的 `when` 门控。
    给出时走 `decode_batch(..., bias=...)`(纯 logits 后处理),否则走原 `decide()`
    路径 —— 保证 OFF 腿与既有行为逐位一致。
    """
    world = result.world
    task = result.task
    machine = next(iter(world.by_type("machine")))
    agent_user = str(machine.attributes.get("user", "root"))
    view = KnownView.bootstrap(world)
    registry = build_default_registry()

    steps: list[dict[str, Any]] = []
    seen_entity_ids: set[str] = set(view.entities.keys())
    invalid_decisions = 0
    stop_reason = "max_steps"

    for _ in range(max_steps):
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
                for i, rec in enumerate(steps)
            ],
        }
        step_bias = bias(context) if callable(bias) else bias
        decision = (policy.decode_batch([context], bias=step_bias)[0]
                    if (step_bias is not None and hasattr(policy, "decode_batch"))
                    else policy.decide(context))
        if hasattr(decision, "model_dump"):
            decision = decision.model_dump(mode="json")
        obs = execute(registry, world, view, decision, agent_user)
        obs_dict = obs.model_dump()
        error = str((obs_dict.get("error") or {}).get("type") or "")
        if any(error.startswith(p) for p in INVALID_PREFIXES):
            invalid_decisions += 1
        view.update_from_observation(obs_dict, world)
        seen_entity_ids |= set(view.entities.keys())

        steps.append({
            "decision": {k: decision.get(k) for k in ("action_type", "tool_id", "target_id", "arguments")},
            "observation": {
                "tool_id": obs_dict.get("tool_id"),
                "success": obs_dict.get("success"),
                "error_type": error or None,
                "data": obs_dict.get("data"),
            },
        })
        if decision.get("action_type") == "finish":
            stop_reason = "finished"
            break

    evidence = gt_evidence(result.gt)
    success = stop_reason == "finished" and _covers(steps, evidence)

    return {
        "episode_id": result.episode_id,
        "goal": task.goal,
        "parameters": dict(task.parameters),
        "difficulty": result.difficulty,
        "fault": result.fault,
        "success": success,
        "stop_reason": stop_reason,
        "invalid_decisions": invalid_decisions,
        "gt_chain": result.gt.chain,
        "gt_answer": result.gt.answer,
        "evidence": [list(e) for e in evidence],
        "steps": steps,
        "seen_entity_ids": sorted(seen_entity_ids),
    }


def _covers(steps: list[dict[str, Any]], evidence: list[tuple[str, str | None]]) -> bool:
    """GT 证据步是否都以成功观察出现过(与 rollout.py 同口径)。"""
    for tool_id, target_id in evidence:
        ok = False
        for rec in steps:
            dec, obs = rec["decision"], rec["observation"]
            if dec.get("tool_id") != tool_id or not obs.get("success"):
                continue
            if target_id is not None and dec.get("target_id") != target_id:
                continue
            ok = True
            break
        if not ok:
            return False
    return True


def collect(
    policy: Any,
    n_episodes: int,
    universe: str = "mine",
    seed: int = 20260920,
    max_steps: int = 8,
    out_path: str | Path | None = None,
    only_failures: bool = True,
) -> list[dict[str, Any]]:
    """跑 n 个 episode,返回(可选落盘)轨迹记录。"""
    episodes = build_episodes(n_episodes, universe, seed, _id_range(universe))
    records: list[dict[str, Any]] = []
    for er in episodes:
        try:
            rec = rollout_with_trace(policy, er, max_steps=max_steps)
        except Exception as exc:  # noqa: BLE001 - 单集异常不该中断整批
            rec = {"episode_id": er.episode_id, "goal": er.goal, "error": f"{type(exc).__name__}: {exc}",
                   "success": False, "steps": []}
        records.append(rec)

    if only_failures:
        records = [r for r in records if not r.get("success")]

    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=True) + "\n")
    return records


def _id_range(universe: str) -> tuple[int, int]:
    from dataset_generator.cli import _UNIVERSE_ID_RANGE, _DEFAULT_UNIVERSE_ID_RANGE

    return _UNIVERSE_ID_RANGE.get(universe, _DEFAULT_UNIVERSE_ID_RANGE)
