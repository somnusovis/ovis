"""Phase 3.6 单生物 E2E 的**共享夹具**。

`_rig.py` 以下划线开头 → pytest 不会当测试文件收集，只作为工具模块被 import。

## 纪律

- **不 mock 任何东西。** 夹具只负责"建一个真生物 + 挂进引擎 + 读结果"，
  所有行为必须真实穿过 `Observation → Decision → Validator → Executor → life`。
- **不重复实现指纹 / 快照 / RNG 读法** —— 全部走既有公开接口
  （`env.fingerprint()` / `env.snapshot()` / `read_life_trace`）。
- 行为**不预测答案**：断言只读真实运行结果。

## 注入策略的边界

规则策略 `survive_policy` 在**默认世界**里自然覆盖 `search / eat / rest`，
但不 `move`：资源分支要"本地无可吃食物 **且** 他处有食物"（默认世界不出现），
暴露分支要 `stress > 0.55`（结构性不可达，实测上界 0.35 = 出生值，仍 < 0.55）——
两条路径都在 `bridge/needs.py`，那里有各自的独立测试。

规格允许"测试层直接注入已存在的确定性 decision policy"，
所以这里提供 `move_policy` 等强制策略 —— 但它们仍然只产出
`action_type / tool_id / target_id`，**照样要过 `Validator` 与 `Executor`**，
不能直接改状态。
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Any, Callable

from soft_environment.config import SoftEnvConfig
from soft_environment.environment import SoftEnvironment

from bridge import loop as bl
from simulation.engine import EngineConfig, SimulationEngine, read_life_trace

# 3.6 规定的最小真实配置
DEFAULT_CFG: dict[str, Any] = dict(seed=0, population=1,
                                   initial_food=16, initial_processes=8)

Policy = Callable[[dict[str, Any]], dict[str, Any]]


# --------------------------------------------------------------------------
# 确定性策略（**只产出决策，不改状态**）
# --------------------------------------------------------------------------
def move_policy(context: dict[str, Any]) -> dict[str, Any]:
    """一直挪到别的 zone —— 默认策略从不触发 `move`，必须显式覆盖。"""
    st = context["state"]
    here = st["observation"]["self"]["location"]
    others = [e for e in st["entities"]
              if e["type"] == "location"
              and (e.get("attributes") or {}).get("zone") != here]
    if not others:
        return {"action_type": "tool_call", "tool_id": "organism.rest",
                "target_id": None}
    return {"action_type": "tool_call", "tool_id": "organism.move",
            "target_id": others[0]["id"]}


def eat_policy(context: dict[str, Any]) -> dict[str, Any]:
    """一直吃视野内能量最高的食物。"""
    foods = [e for e in context["state"]["entities"] if e["type"] == "food"]
    if not foods:
        return {"action_type": "tool_call", "tool_id": "organism.search",
                "target_id": None}
    best = max(foods, key=lambda e: float(
        (e.get("attributes") or {}).get("energy", 0.0)))
    return {"action_type": "tool_call", "tool_id": "organism.eat",
            "target_id": best["id"]}


def search_policy(context: dict[str, Any]) -> dict[str, Any]:
    return {"action_type": "tool_call", "tool_id": "organism.search",
            "target_id": None}


def rest_policy(context: dict[str, Any]) -> dict[str, Any]:
    return {"action_type": "tool_call", "tool_id": "organism.rest",
            "target_id": None}


def history_sensitive_policy(context: dict[str, Any]) -> dict[str, Any]:
    """**真的读 history** 的策略 —— 用来证明"history 恢复"是必要的。

    ```
    history 为空 → 一律 rest      （与连续跑的决策不同 → 会分叉）
    history 非空 → 交回规则策略    （与连续跑一致）
    ```

    这条设计让"history 没恢复"这件事**可观测**：行为会立刻分叉。
    """
    if not context["history"]:
        return {"action_type": "tool_call", "tool_id": "organism.rest",
                "target_id": None}
    return bl.survive_policy(context)


def posture_policy(posture: str | None, tool_id: str = "organism.search",
                   target_id: str | None = None) -> Policy:
    """发出**固定姿态意图**的确定性策略（裁定 B）。

    它只比别的策略多产出一个字段 `posture`：

    ```
    {"action_type": "tool_call", "tool_id": ..., "target_id": ..., "posture": ...}
    ```

    `posture` **不是工具** —— 动作仍然要过 `Validator` 与 `Executor`，
    姿态则走 `bridge.actions.commit_posture` 的两条硬规则
    （动作成功才提交；值必须来自 `life.config.POSTURES`）。
    """
    def _p(context: dict[str, Any]) -> dict[str, Any]:
        return {"action_type": "tool_call", "tool_id": tool_id,
                "target_id": target_id, "posture": posture}
    return _p


# --------------------------------------------------------------------------
# 夹具
# --------------------------------------------------------------------------
class OrganismRig:
    """一个**真实**生物 + 引擎 + 落盘目录。"""

    def __init__(self, out_dir: Path, *, every: int = 1,
                 policy: Policy | None = None,
                 history_seed: Any = None,
                 max_history: int = 8,
                 **cfg_kw: Any) -> None:
        self.out_dir = Path(out_dir)
        merged = {**DEFAULT_CFG, **cfg_kw}
        self.env = SoftEnvironment.start(SoftEnvConfig(**merged))
        self.organism_id: str = next(iter(self.env.state.organisms))
        self.runtime = bl.OrganismRuntime(
            env=self.env, organism_id=self.organism_id,
            policy=policy or bl.survive_policy, history_seed=history_seed,
            max_history=max_history)
        self.engine = SimulationEngine(
            self.env, EngineConfig(out_dir=self.out_dir, trajectory_every=every))
        self.engine.attach_organism(self.runtime)

    # ---- 驱动 ----
    def run(self, ticks: int) -> None:
        self.engine.run(ticks)

    def step(self) -> None:
        self.engine.step()

    # ---- 构造：从已有 env 接续（restore 之后用）----
    @classmethod
    def resume(cls, env: SoftEnvironment, organism_id: str, out_dir: Path, *,
               policy: Policy | None = None, every: int = 1,
               trace_path: Path | None = None,
               seed_history: bool = True) -> "OrganismRig":
        """从**已有** `env`（通常是 `SoftEnvironment.restore(...)` 的产物）接续。

        与 `__init__` 的唯一区别：不再 `SoftEnvironment.start()`，而是接管现成的世界。

        - `seed_history=True`（默认）走**生产入口**
          `SimulationEngine.resume_organism()` —— **与 Phase 4 会用的是同一个入口**。
          测试必须走生产路径，否则测的是一个平行实现，生产坏了也照样绿。
        - `seed_history=False` 是**故意走错路**：直接构造 runtime、history 为空。
          只用于证明"不喂 history 真的会分叉"（即这组测试有牙齿），
          生产代码不许这么写。
        """
        obj = cls.__new__(cls)
        obj.out_dir = Path(out_dir)
        obj.env = env
        obj.organism_id = organism_id
        obj.engine = SimulationEngine(
            env, EngineConfig(out_dir=obj.out_dir, trajectory_every=every))
        if seed_history:
            obj.runtime = obj.engine.resume_organism(
                trace_path or (obj.out_dir / "life_trace.jsonl"),
                organism_id=organism_id, policy=policy)
        else:
            obj.runtime = bl.OrganismRuntime(
                env=env, organism_id=organism_id,
                policy=policy or bl.survive_policy)
            obj.engine.attach_organism(obj.runtime)
        return obj

    # ---- 读结果（全部走既有公开接口）----
    def rows(self) -> list[dict[str, Any]]:
        return read_life_trace(self.trace_path, self.organism_id)

    @property
    def trace_path(self) -> Path:
        return self.out_dir / "life_trace.jsonl"

    def trace_bytes(self) -> bytes:
        return self.trace_path.read_bytes() if self.trace_path.exists() else b""

    def trace_hash(self) -> str:
        return hashlib.sha256(self.trace_bytes()).hexdigest()

    def fingerprint(self) -> str:
        return self.env.fingerprint()

    def rng_state(self) -> Any:
        """RNG 状态的**公开**读法：它就在快照里。"""
        return pickle.loads(self.env.snapshot())["rng_state"]

    def organism_state(self) -> dict[str, Any]:
        """生物状态的**逐字段**视图（A6 / A7 要求逐字段比较，不是"主要字段"）。"""
        rec = self.runtime.record
        assert rec is not None
        return {
            "id": rec.id,
            "generation": rec.generation,
            "energy": rec.energy,
            "health": rec.health,
            "stress": rec.stress,
            "hunger": rec.hunger,
            "age": rec.age,
            "location": rec.location,
            "knowledge": rec.knowledge,
            "adaptation": rec.adaptation,
            "copies": rec.copies,
            "posture": rec.posture,
            "alive": rec.alive,
            "death_cause": rec.death_cause,
            "suspicion": rec.suspicion,
            "flagged": rec.flagged,
            "last_energy_delta": rec.last_energy_delta,
            "last_suspicion_delta": rec.last_suspicion_delta,
        }

    def history(self) -> list[dict[str, Any]]:
        return self.runtime.history

    def behavior_sequence(self) -> list[str]:
        """**台账里**的执行路径（`life_behavior`）—— 受降采样影响。"""
        return [r["life_behavior"] for r in self.rows()]

    def full_behavior_sequence(self) -> list[str]:
        """**真实**执行路径，从 `runtime.steps` 读 —— **不受降采样影响**。

        降采样只决定"记不记这一行"，不决定"走不走这一步"；
        这条读法正是那个不变量的观测口。
        """
        return [s.get("life_behavior") for s in self.runtime.steps
                if not s.get("skipped")]

    def close(self) -> None:
        """幂等 —— 重复调用不该炸（`SqliteStateStore.close()` 不幂等）。"""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self.runtime.close()


def snapshot_at(rig: OrganismRig, tick: int) -> bytes:
    """跑到 `tick` 并存快照 —— 用 `tick` 而不是 `len(steps)`，避免口径歧义。"""
    while rig.env.state.tick < tick:
        rig.step()
    return rig.env.snapshot()


__all__ = [
    "DEFAULT_CFG",
    "OrganismRig",
    "Policy",
    "eat_policy",
    "history_sensitive_policy",
    "move_policy",
    "posture_policy",
    "rest_policy",
    "search_policy",
    "snapshot_at",
]
