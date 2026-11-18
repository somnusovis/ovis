"""Real Agent 闭环(Phase 10 §六/§十):

Real Environment → WorldState → Context → TorchDecisionModel → Decision
→ Validator → ToolExecutor → Observation → WorldState Update

模型不允许绕过 Validator;默认只读(read/query 权限,system.command 未注册)。
每步轨迹带 timestamp 保存,写入前做 secret 脱敏。
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from ldm.core.schemas.decision import Decision
from ldm.environment.adapters.local import LocalMachineAdapter
from ldm.environment.adapters.real_tools import RealToolExecutor, build_real_tool_specs
from ldm.executor.validator import Validator
from ldm.tools.registry import ToolRegistry

DATASET_TOOLS = ["filesystem.list", "filesystem.stat", "filesystem.read", "process.list",
                 "process.inspect", "network.sockets", "network.interfaces", "runtime.list", "service.list"]

# §十 脱敏:禁止写入 password/token/secret/private_key/cookie/authorization/credential
_SECRET_RE = re.compile(
    r"(?i)(password|passwd|token|secret|private[_-]?key|cookie|authorization|credential|api[_-]?key)\s*[=:]\s*(\S{1,64})"
)


def sanitize_value(value: Any, _depth: int = 0) -> Any:
    """递归脱敏:命中敏感键/敏感串时以 [REDACTED] 替换值。"""
    if _depth > 8:
        return "[TRUNCATED]"
    if isinstance(value, str):
        return _SECRET_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", value)
    if isinstance(value, dict):
        return {k: sanitize_value(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_value(v, _depth + 1) for v in value[:200]]
    return value


class _ViewEntity:
    __slots__ = ("id", "type", "attributes")

    def __init__(self, d: dict):
        self.id, self.type, self.attributes = d.get("id"), d.get("type"), d.get("attributes") or {}


class _ViewState:
    """给 Validator 提供目标实体存在性检查(基于当前 KnownView)。"""

    def __init__(self, view):
        self.view = view

    def get_entity(self, entity_id: str):
        d = self.view.entities.get(entity_id)
        return _ViewEntity(d) if d else None


class RealToolRegistry(ToolRegistry):
    """把真实只读工具的 ToolSpec 装进现有 ToolRegistry 接口。"""

    def __init__(self):
        self._specs = {s.tool_id: s for s in build_real_tool_specs()}

    def has_tool(self, tool_id: str) -> bool:
        return tool_id in self._specs

    def get_tool(self, tool_id: str):
        return self._specs[tool_id]

    def list_tools(self) -> list:
        return list(self._specs.values())


class RealAgentLoop:
    """真实环境只读闭环。model 为加载好 checkpoint 的 TorchDecisionModel。"""

    def __init__(self, model, adapter: LocalMachineAdapter | None = None, max_steps: int = 8):
        self.model = model
        self.adapter = adapter or LocalMachineAdapter()
        self.executor = RealToolExecutor(self.adapter)
        self.validator = Validator(RealToolRegistry(), granted_permissions=["read", "query"],
                                   state_manager=None)
        self.max_steps = max_steps
        self.trajectory: list[dict[str, Any]] = []
        self.episode_id = ""

    # -- 单 episode ------------------------------------------------------------
    def run(self, task: dict[str, Any], episode_id: str = "") -> dict[str, Any]:
        import torch

        torch.set_num_threads(8)
        self.episode_id = episode_id or f"real-{int(time.time() * 1000)}"
        if self.adapter.world is None:
            self.adapter.collect()
        view = self.adapter.bootstrap_view()
        params = dict(task.get("parameters") or {})
        records: list[dict[str, Any]] = []
        invalid_count = 0
        stop_reason = "max_steps"
        for step in range(self.max_steps):
            context = {
                "task": {"goal": task["goal"], "parameters": params},
                "state": view.serialize(),
                "tools": list(DATASET_TOOLS),
                "history": [
                    {"step": r["step"], "action": r["decision"],
                     "observation": {"tool_id": r["observation"]["tool_id"],
                                     "success": r["observation"]["success"],
                                     "error_type": (r["observation"].get("error") or {}).get("type")
                                     if r["observation"].get("error") else None}}
                    for r in records
                ],
            }
            decision = self.model.decode_batch([context])[0]
            # Validator:模型不允许绕过(目标存在性检查基于当前视图)
            self.validator.state = _ViewState(view)
            vr = self.validator.validate(Decision(**{k: decision.get(k) for k in
                                                     ("action_type", "tool_id", "target_id", "arguments")}))
            if not vr.ok:
                invalid_count += 1
                stop_reason = f"invalid:{vr.code}"
                records.append(self._record(step, context, decision,
                                            {"tool_id": decision.get("tool_id") or "finish",
                                             "success": False, "data": None,
                                             "error": {"type": vr.code, "target_id": decision.get("target_id"),
                                                       "detail": vr.reason}}, view, done=True))
                break
            obs = self.executor.execute(decision) if decision["action_type"] == "tool_call" else \
                {"tool_id": "finish", "success": True, "data": {}, "error": None}
            done = decision["action_type"] == "finish"
            records.append(self._record(step, context, decision, obs, view, done=done))
            view.update_from_observation(obs, self.adapter.world)
            if done:
                stop_reason = "finished"
                break
        self.trajectory.extend(records)
        return {"episode_id": self.episode_id, "task": task, "steps": len(records),
                "stop_reason": stop_reason, "invalid_count": invalid_count, "records": records}

    def _record(self, step, context, decision, obs, view, done) -> dict[str, Any]:
        from datetime import datetime, timezone

        return {
            "episode_id": self.episode_id,
            "step": step,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "task": {"goal": context["task"]["goal"], "parameters": dict(context["task"]["parameters"])},
            "context": {"difficulty": "real", "train_role": "real", "history": context["history"]},
            "state": context["state"],
            "available_tools": context["tools"],
            "decision": {k: decision.get(k) for k in ("action_type", "tool_id", "target_id", "arguments")},
            "observation": obs,
            "next_state": {},
            "done": done,
        }

    # -- 轨迹保存(§十:脱敏) ------------------------------------------------------
    def save_trajectory(self, path: str | Path) -> int:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with open(out, "a", encoding="utf-8") as fh:
            for rec in self.trajectory:
                safe = sanitize_value(rec)
                fh.write(json.dumps(safe, ensure_ascii=True, default=str) + "\n")
                n += 1
        return n
