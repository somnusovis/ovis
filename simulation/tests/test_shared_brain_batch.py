"""Stage 4.2 验收：真实 ④-2 LDM Brain 接进 Population batch path。

## 这组测试要证明的两件事

```
(A) 批量确实是"一次前向"，不是 N 次 decide()
    batch_requested = true
    batch_capable   = true
    batch_fallback  = false
    batch_size      = N

(B) serial 与 batch 在**同一 World(T) / seed / Brain** 下逐位等价：
    observation / decision / validation / action /
    state transition / WorldState / RNG
```

## 为什么不满足于"最终 fingerprint 一样"

`fingerprint` 只覆盖 `SoftWorldState`。两条路径完全可能**中间过程不同**
（比如 decision 不同但恰好被 fallback 抹平、或 RNG 消耗时机不同而末态相同），
最后收敛到同一个指纹 —— 那**不是等价，是巧合**。

★ 所以本文件强制做 **per-tick canonical comparison**：
逐 tick、逐 organism 比对 `life_trace` 的行为链投影，任何一 tick 有差异即失败。
（这正是"结构变了会伪装成值变了"那条教训的对应做法。）

## 这个文件与 `test_serial_batch_equivalence.py` 的分工

```
test_serial_batch_equivalence.py   Stage 4.0/4.1：**规则策略**下 serial≡batch
test_shared_brain_batch.py         Stage 4.2：**真实 LDM Brain** 下 serial≡batch
                                   + 证明真批量（不退化）
```

前者不需要 torch/ckpt，跑得快；后者要真 checkpoint。
分开的理由：**4.0 的语义等价与 4.2 的 Brain 接入是两个独立命题**，
混在一个文件里会让"Brain 加载失败"看起来像"语义回归"。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import bridge.loop as bl
from bridge.brain import BrainPolicy
from soft_environment.config import SoftEnvConfig
from soft_environment.environment import SoftEnvironment
from simulation.engine import EngineConfig, SimulationEngine

# ④-2 的两个真实 checkpoint（**不重训、不改**）。
# sha256 见 `runs/stage4.2-execution-record.md`：
#   natural  = bdfbaa1b40cde9ac3541de75fc6a65e3f97107aeb994569327704580ef9d7d68
#   pressure = 7f1c7153bbf70003cbb77e7e0f684e183e3e77c52fabb091634db7890d6a49b8
CKPT_NATURAL = "runs/exp_organism_p4d_natural/checkpoints/best.pt"
CKPT_PRESSURE = "runs/exp_organism_p4d_pressure/checkpoints/best.pt"

SEED = 7
POPULATION = 4
TICKS = 12


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _require_ckpt(rel: str) -> Path:
    p = _repo_root() / rel
    if not p.exists():
        pytest.skip(f"checkpoint 缺失：{p}（Stage 4.2 需要 ④-2 ckpt）")
    return p


# --------------------------------------------------------------- 运行工具


class _Recorder:
    """包一层 BrainPolicy，记录**每次**推理的调用形态。

    用途：区分"一次前向"与"N 次 decide"。`decide_batch` 与 `__call__`
    各计一个计数器 —— 若 batch 路径真的走了一次 `decide_batch(4)`，
    那么 `batch_calls == ticks` 且 `single_calls == 0`。
    """

    def __init__(self, policy: BrainPolicy) -> None:
        self.policy = policy
        self.batch_calls = 0
        self.single_calls = 0
        self.batch_sizes: list[int] = []

    def __getattr__(self, name: str) -> Any:      # 透传 decide_batch / 统计字段
        return getattr(self.policy, name)

    @property
    def model(self) -> Any:
        return self.policy.model

    def __call__(self, context: dict[str, Any]) -> dict[str, Any]:
        self.single_calls += 1
        return self.policy(context)

    def decide_batch(self, contexts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self.batch_calls += 1
        self.batch_sizes.append(len(contexts))
        return self.policy.decide_batch(contexts)


def _canonical_step(engine: SimulationEngine, env: SoftEnvironment) -> dict[str, Any]:
    """**本 tick 的 canonical 视图** —— 逐位可比较的中间过程快照。

    刻意包含 `life_trace` 的行为链（decision / validation / executed_action /
    energy / health / state_delta）—— 这些是"过程"，不是"末态"。
    """
    rows: dict[str, Any] = {}
    for rt in engine.organisms:
        fields = rt.trace_fields()
        if fields is not None:
            rows[rt.organism_id] = fields
    return {
        "tick": env.state.tick,
        "rng": env._rng.getstate() if hasattr(env, "_rng") else None,
        "organisms": {
            oid: {"alive": r.alive, "energy": r.energy, "health": r.health,
                  "age": r.age, "posture": getattr(r, "posture", None)}
            for oid, r in sorted(env.state.organisms.items())
        },
        "resources": sorted(
            (f["id"], f.get("zone"), json.dumps(f.get("attributes", {}), sort_keys=True))
            for f in _food_rows(env)
        ),
        "trace": rows,
    }


def _food_rows(env: SoftEnvironment) -> list[dict[str, Any]]:
    out = []
    for oid, obj in sorted(getattr(env.state, "entities", {}).items()):
        if getattr(obj, "type", None) == "food":
            out.append({"id": oid, "zone": getattr(obj, "zone", None),
                        "attributes": dict(getattr(obj, "attributes", {}) or {})})
    return out


def _run(batch: bool, ckpt: Path, root: Path, *,
         seed: int = SEED, population: int = POPULATION,
         ticks: int = TICKS, record: bool = False) -> dict[str, Any]:
    """跑一条路径。★ 两条路径的构造序列**完全相同**，唯一变量是 `batch_brain`。"""
    env = SoftEnvironment.start(SoftEnvConfig(seed=seed, population=population))
    policy = bl_brain_policy(ckpt)                    # 独立实例：统计不串
    recorder = _Recorder(policy) if record else None
    active = recorder if recorder is not None else policy

    engine = SimulationEngine(env, EngineConfig(batch_brain=batch))
    for oid in env.state.organisms:
        engine.attach_organism(bl.OrganismRuntime(
            env=env, organism_id=oid, policy=active, max_history=8))

    steps: list[dict[str, Any]] = []
    for _ in range(ticks):
        engine.step()
        steps.append(_canonical_step(engine, env))

    out: dict[str, Any] = {
        "fingerprint": env.fingerprint(),
        "steps": steps,
        "batch_stats": dict(engine.batch_stats),
        "policy_calls": policy.calls,
        "policy_invalid": policy.invalid_outputs,
        "policy_histogram": dict(policy.action_histogram),
    }
    if recorder is not None:
        out["recorder"] = recorder
    return out


def bl_brain_policy(ckpt: Path) -> BrainPolicy:
    from bridge.brain import load_brain_policy
    return load_brain_policy(str(ckpt))


def _diff_steps(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> str | None:
    """per-tick canonical comparison。返回第一处差异的描述，全同则 None。"""
    if len(a) != len(b):
        return f"tick 数不同：{len(a)} vs {len(b)}"
    for i, (x, y) in enumerate(zip(a, b)):
        for key in ("tick", "rng", "organisms", "resources"):
            if x[key] != y[key]:
                return f"tick 索引 {i}（tick={x['tick']}）字段 {key!r} 不同\n" \
                       f"    serial = {x[key]!r}\n    batch  = {y[key]!r}"
        xa, ya = x["trace"], y["trace"]
        if set(xa) != set(ya):
            return f"tick 索引 {i} trace 的 organism 集合不同：{sorted(xa)} vs {sorted(ya)}"
        for oid in xa:
            if xa[oid] != ya[oid]:
                return (f"tick 索引 {i}（tick={x['tick']}）organism {oid} "
                        f"行为链不同\n    serial = {xa[oid]!r}\n    batch  = {ya[oid]!r}")
    return None


# =============================================================== (A) 真批量


def test_batch_brain_actually_batches(tmp_path: Path) -> None:
    """★ **4.2 第一验收**：真批量，不是 N 次 decide()。"""
    ckpt = _require_ckpt(CKPT_NATURAL)
    r = _run(True, ckpt, tmp_path / "b", record=True)

    assert r["batch_stats"] == {
        "batch_requested": True,
        "batch_capable": True,
        "batch_fallback": False,
        "batch_size": POPULATION,
    }, f"批量诊断不符：{r['batch_stats']}"

    rec: _Recorder = r["recorder"]
    assert rec.batch_calls == TICKS, \
        f"decide_batch 调用次数 = {rec.batch_calls}，期望 {TICKS}（每 tick 一次）"
    assert rec.single_calls == 0, \
        f"batch 路径不该走单条 __call__，实测 {rec.single_calls} 次"
    assert rec.batch_sizes == [POPULATION] * TICKS, \
        f"每 tick 的 batch_size 应为 {POPULATION}，实测 {rec.batch_sizes}"


def test_brain_policy_exposes_decide_batch() -> None:
    """`BrainPolicy` 必须**显式提供** `decide_batch` —— 否则 `_batch_decide` 退化。

    这条锁住 4.2 的核心改动：没有它，population 里的 4 个生物会各自前向，
    而 `batch_stats` 会写 `batch_capable=False / batch_fallback=True`。
    """
    ckpt = _require_ckpt(CKPT_NATURAL)
    p = bl_brain_policy(ckpt)
    assert hasattr(p, "decide_batch"), "BrainPolicy 缺少 decide_batch（Stage 4.2）"
    assert callable(p.decide_batch)


def test_call_is_single_element_batch() -> None:
    """★ `__call__(ctx)` ≡ `decide_batch([ctx])[0]` —— serial 与 batch 同段代码。

    这条把"两条路径语义等价"从**人工约定**变成**结构必然**：
    `__call__` 就是批量为 1 的退化情形。
    """
    ckpt = _require_ckpt(CKPT_NATURAL)
    env = SoftEnvironment.start(SoftEnvConfig(seed=SEED, population=POPULATION))
    p = bl_brain_policy(ckpt)
    rts = [bl.OrganismRuntime(env=env, organism_id=oid, policy=p, max_history=8)
           for oid in env.state.organisms]
    plans = [rt.step_organisms_batch() for rt in rts]
    ctxs = [x["context"] for x in plans if x is not None]

    singles = [p(c) for c in ctxs]
    batched = p.decide_batch(ctxs)
    assert singles == batched, "decide_batch(N) 与逐个 __call__ 结果不同"


# =============================================================== (B) 语义等价


def _assert_equivalent(ckpt_rel: str, tmp_path: Path, *,
                       label: str, seed: int = SEED,
                       population: int = POPULATION, ticks: int = TICKS) -> None:
    ckpt = _require_ckpt(ckpt_rel)
    s = _run(False, ckpt, tmp_path / "s", seed=seed, population=population, ticks=ticks)
    b = _run(True, ckpt, tmp_path / "b", seed=seed, population=population, ticks=ticks)

    # (1) 末态 WorldState
    assert s["fingerprint"] == b["fingerprint"], (
        f"[{label}] 世界指纹不一致：\n  serial = {s['fingerprint']}\n"
        f"  batch  = {b['fingerprint']}")

    # (2) ★ per-tick canonical comparison —— **中间过程也要一致**
    diff = _diff_steps(s["steps"], b["steps"])
    assert diff is None, f"[{label}] per-tick 过程不等价：\n{diff}"

    # (3) 决策统计（observation/decision/validation/action 的聚合侧证）
    assert s["policy_calls"] == b["policy_calls"], \
        f"[{label}] policy 调用次数不同：{s['policy_calls']} vs {b['policy_calls']}"
    assert s["policy_histogram"] == b["policy_histogram"], (
        f"[{label}] 动作分布不同：\n  serial = {s['policy_histogram']}\n"
        f"  batch  = {b['policy_histogram']}")
    assert s["policy_invalid"] == b["policy_invalid"] == 0, \
        f"[{label}] invalid_outputs 非 0：{s['policy_invalid']} vs {b['policy_invalid']}"

    # (4) batch 腿必须**真的**批量（否则等价是"都退化"的假等价）
    assert b["batch_stats"]["batch_fallback"] is False, \
        f"[{label}] batch 腿退化了：{b['batch_stats']}"


def test_equivalence_natural(tmp_path: Path) -> None:
    """④-2 `p4d_natural`：population=4，12 tick。"""
    _assert_equivalent(CKPT_NATURAL, tmp_path, label="natural")


def test_equivalence_pressure(tmp_path: Path) -> None:
    """④-2 `p4d_pressure`：另一个 ckpt 上同样成立 —— 不是单个 ckpt 的巧合。"""
    _assert_equivalent(CKPT_PRESSURE, tmp_path, label="pressure")


def test_equivalence_longer_run(tmp_path: Path) -> None:
    """拉长到 40 tick：分歧不会只在开头冒一次头。"""
    _assert_equivalent(CKPT_NATURAL, tmp_path, label="natural-40", ticks=40)


def test_equivalence_different_seed(tmp_path: Path) -> None:
    """换 seed（13）—— 等价与特定随机轨迹无关。"""
    _assert_equivalent(CKPT_NATURAL, tmp_path, label="natural-seed13", seed=13)


# =============================================================== (C) 有牙齿


def test_fallback_path_is_detectable(tmp_path: Path) -> None:
    """★ **反向证明**：把 `decide_batch` 摘掉，`_batch_decide` 必须**显式退化**。

    这条证明 (A) 的断言有牙齿 —— 若 `BrainPolicy` 没有 `decide_batch`，
    `batch_stats` 必须变成 `batch_capable=False / batch_fallback=True`，
    而不是"静默逐个调用但看起来像批量"。
    """
    ckpt = _require_ckpt(CKPT_NATURAL)
    env = SoftEnvironment.start(SoftEnvConfig(seed=SEED, population=POPULATION))
    p = bl_brain_policy(ckpt)
    engine = SimulationEngine(env, EngineConfig(batch_brain=True))
    for oid in env.state.organisms:
        engine.attach_organism(bl.OrganismRuntime(
            env=env, organism_id=oid, policy=p, max_history=8))

    # 把类上的 decide_batch 临时藏起来（不改生产代码）
    import bridge.brain as brain_mod
    saved = brain_mod.BrainPolicy.decide_batch
    try:
        del brain_mod.BrainPolicy.decide_batch
        env.tick()
        engine.step()
        stats = engine.batch_stats
    finally:
        brain_mod.BrainPolicy.decide_batch = saved

    assert stats["batch_fallback"] is True, \
        f"摘掉 decide_batch 后应显式退化，实测 {stats}"
    assert stats["batch_capable"] is False, f"实测 {stats}"


def test_field_reads_both_object_and_dict() -> None:
    """★ `_to_raw` 必须同时吃 `Decision` 对象与裸 dict（Stage 4.2 静默失败修复）。

    历史：`decode_batch` 返回**裸 dict**，而 `_to_raw` 只用 `getattr` ——
    dict 没有 `.tool_id` 属性，`getattr` 静默返回 None →
    每个决策的 tool_id 都变 None → 全退化成 finish → 生物全员 idle，
    **且不抛任何异常**。
    """
    from dataclasses import dataclass

    @dataclass
    class _FakeDecision:
        action_type: str = "tool_call"
        tool_id: str = "organism.search"
        target_id: str | None = None
        posture: str | None = None
        reason: str | None = None

    p = BrainPolicy(model=None)
    as_obj = p._to_raw(_FakeDecision())
    as_dict = p._to_raw({"action_type": "tool_call", "tool_id": "organism.search",
                         "target_id": None, "posture": None, "reason": None})
    assert as_obj["tool_id"] == "organism.search"
    assert as_dict["tool_id"] == "organism.search", \
        "裸 dict 的 tool_id 被读取成 None —— 静默失败回归"
