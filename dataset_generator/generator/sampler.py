"""Sampler(规范 18 节):控制任务/难度/故障的采样分布,并按实际产出动态调整。

episode 级采样 -> step 级角色分布由教师标注产生;每生成 adjust_every 个 episode,
根据已实现的 step 角色占比对 goal 权重与故障率做比例微调(规范 18 节"允许动态调整")。
"""

from __future__ import annotations

import random
from typing import Any, Optional

GOALS = (
    "LIST_DIRECTORY",   # Phase 10 §十二
    "FIND_FILE",
    "READ_FILE",
    "FIND_PROCESS",
    "FIND_PORT_OWNER",
    "FIND_PROCESS_PORT",
    "FIND_CONFIG",
    "INSPECT_RUNTIME",
    "TRACE_PROCESS",
)

DEFAULT_GOAL_WEIGHTS = {
    "LIST_DIRECTORY": 10,   # Phase 10 §十二:真实机器 5 任务之一,给足样本
    "FIND_FILE": 15,
    "READ_FILE": 13,
    "FIND_PROCESS": 12,
    "FIND_PORT_OWNER": 14,
    "FIND_PROCESS_PORT": 9,
    "FIND_CONFIG": 10,
    "INSPECT_RUNTIME": 8,
    "TRACE_PROCESS": 10,
}
DIFFICULTY_WEIGHTS = {"easy": 18, "medium": 37, "hard": 45}

# goal -> 可注入的故障(教师按计划执行;规范 16 节)
GOAL_FAULTS = {
    "LIST_DIRECTORY": ["invalid_target_inject"],
    "FIND_FILE": ["timeout_list", "empty_dir_decoy", "stale_dir_hint", "permission_denied_list",
                  "invalid_target_inject"],
    "READ_FILE": ["permission_denied_read", "timeout_list", "stale_dir_hint", "invalid_target_inject"],
    "FIND_PROCESS": ["dead_end_inspect", "invalid_target_inject"],
    "FIND_PORT_OWNER": ["dead_end_inspect", "invalid_target_inject"],
    "FIND_PROCESS_PORT": ["invalid_target_inject"],
    "FIND_CONFIG": ["invalid_target_inject"],
    "INSPECT_RUNTIME": ["invalid_target_inject"],
    "TRACE_PROCESS": ["invalid_target_inject"],
}

LONG_CHAIN_GOALS = ("TRACE_PROCESS", "FIND_PROCESS_PORT", "FIND_PROCESS")
ROLE_TARGETS = {"finish": 0.10, "error_recovery": 0.15, "arguments": 0.10,
                "target_selection": 0.20, "tool_selection": 0.25, "multi_step": 0.20}


class Sampler:
    def __init__(self, rng: random.Random, cfg: dict[str, Any] | None = None):
        cfg = cfg or {}
        self.rng = rng
        self.goal_weights: dict[str, float] = dict(cfg.get("goal_weights") or DEFAULT_GOAL_WEIGHTS)
        # 动态调整的权重边界:不超过初始权重的 2 倍、不低于 0.5 倍(防止分布漂移失控)
        self._w_bounds = {g: (w * 0.5, w * 2.0) for g, w in self.goal_weights.items()}
        self.difficulty_weights: dict[str, float] = dict(cfg.get("difficulty_weights") or DIFFICULTY_WEIGHTS)
        self.p_fault = float(cfg.get("fault_probability", 0.32))
        self.finish_slice_rate = float(cfg.get("finish_slice_rate", 0.10))
        self.large_file_prob = 0.55
        self.difficulty_fault_boost = {"easy": 0.5, "medium": 1.0, "hard": 1.6}

    # -- 采样 -----------------------------------------------------------------
    def sample(self) -> tuple[str, str, Optional[str]]:
        goal = self.rng.choices(list(self.goal_weights), weights=list(self.goal_weights.values()), k=1)[0]
        difficulty = self.rng.choices(list(self.difficulty_weights),
                                      weights=list(self.difficulty_weights.values()), k=1)[0]
        fault_kind: Optional[str] = None
        if self.rng.random() < min(0.55, self.p_fault * self.difficulty_fault_boost[difficulty]):
            fault_kind = self.rng.choice(GOAL_FAULTS[goal])
        return goal, difficulty, fault_kind

    def want_finish_slice(self) -> bool:
        return self.rng.random() < self.finish_slice_rate

    # -- 动态调整(规范 18 节) --------------------------------------------------
    def adjust(self, role_shares: dict[str, float], episode_count: int) -> dict[str, Any]:
        """根据已实现的 step 角色占比微调采样参数;返回本次调整说明。"""
        notes: dict[str, Any] = {}
        target_err = ROLE_TARGETS["error_recovery"]
        if episode_count >= 500:
            err = role_shares.get("error_recovery", 0.0)
            if err < target_err - 0.03:
                self.p_fault = min(0.5, self.p_fault + 0.03)
                notes["p_fault"] = self.p_fault
            elif err > target_err + 0.06:
                self.p_fault = max(0.08, self.p_fault - 0.03)
                notes["p_fault"] = self.p_fault
            args_share = role_shares.get("arguments", 0.0)
            if args_share < ROLE_TARGETS["arguments"] - 0.05:
                self.large_file_prob = min(0.85, self.large_file_prob + 0.05)
                notes["large_file_prob"] = self.large_file_prob
            fin = role_shares.get("finish", 0.0)
            if fin > ROLE_TARGETS["finish"] + 0.04:
                moved = False
                for g in LONG_CHAIN_GOALS:
                    lo, hi = self._w_bounds[g]
                    new_w = min(hi, self.goal_weights[g] * 1.15)
                    if new_w != self.goal_weights[g]:
                        self.goal_weights[g] = new_w
                        moved = True
                if moved:
                    notes["long_goal_boost"] = True
            elif fin < ROLE_TARGETS["finish"] - 0.03:
                moved = False
                for g in LONG_CHAIN_GOALS:
                    lo, hi = self._w_bounds[g]
                    new_w = max(lo, self.goal_weights[g] * 0.9)
                    if new_w != self.goal_weights[g]:
                        self.goal_weights[g] = new_w
                        moved = True
                if moved:
                    notes["long_goal_cut"] = True
        notes["p_fault"] = notes.get("p_fault", self.p_fault)
        return notes
