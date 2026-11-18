"""Stage 4.0/4.3 验收：`serial ≡ batch`（Rule 4）。

## 这组测试要证明的唯一命题

```
serial(seed, N, ticks)  ==  batch(seed, N, ticks)      # 逐位一致
```

在 **Stage 4.0 冻结的 `World(T)` 同步观察语义**（Rule 1）下，
`serial` 与 `batch` 是**同一语义的两种实现**：

```
serial :  N 次 policy(context)            逐个问
batch  :  1 次 decode_batch([ctx...])     一次前向
```

两者必须给出同一个 `World(T+1)`。**不等价 = bug，不是"两种实验条件"。**

## 为什么必须有这一组（Stage 2 的历史）

Stage 2 实测过两条路径**语义不同**：serial 交错 `observe→commit`，
后位个体看得到前位吃掉的；batch 全部先 observe。实测 `seed=11 / tick=7`
同 zone 抢食时，serial 下 `org_000002/3/4` 分别看到 **15/14/13** 个食物，
batch 下三者都看到 **16**。

Stage 4.0 契约（`runs/stage4.0-shared-brain-contract.md`）裁定：
**同步观察是唯一正确语义**，serial 向 batch 对齐。
本文件就是那条裁定的机器可验证形式。

## 覆盖范围（用户裁定要求）

| 场景 | 测的是什么 |
|---|---|
| `contended` | **同 zone 抢食**（探针抓到的 tick=7 场景）—— 必须覆盖 |
| `sparse` | 跨 zone 无争抢 —— 没有竞争时两条路径本就该一致 |
| `death` | 个体中途死亡 —— 死亡边界两侧的阶段划分不能漂 |
| `denied` | 权限拒绝提前终止 —— `Validator` 拒绝后两条路径的 fallback 一致 |

★ 另外加了 `legacy` 反向证明：**这组测试有牙齿** ——
如果故意把 serial 退回交错实现，`contended` 必须红。
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

import bridge.loop as bl
from soft_environment.config import SoftEnvConfig
from soft_environment.environment import SoftEnvironment
from simulation.engine import EngineConfig, SimulationEngine

TICKS = 8
SEED = 11


# --------------------------------------------------------------- 工具


def _run(batch: bool, root: Path, *, seed: int = SEED, population: int = 4,
         ticks: int = TICKS, cfg_kw: dict | None = None) -> dict:
    """跑一条路径，返回可逐位比较的产物。

    ★ **两条路径走完全相同的构造序列** —— 唯一变量是 `batch_brain`。
    任何其它差异（population / seed / ticks / config）都会污染结论。
    """
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)

    kw = dict(seed=seed, population=population)
    kw.update(cfg_kw or {})
    env = SoftEnvironment.start(SoftEnvConfig(**kw))

    eng = SimulationEngine(
        env, EngineConfig(out_dir=root, batch_brain=batch,
                          durable=True, snapshot_every=0))
    # ★ 必须挂全部生物（`resume_all_organisms`），否则一边 4 个一边 1 个，
    #   指纹必然不同 —— 而报错只会说"指纹不一致"，指不到真正原因。
    eng.resume_all_organisms(root / "life_trace.jsonl")
    assert len(eng.organisms) == population, (
        f"挂了 {len(eng.organisms)} 个生物，期望 {population}")

    for _ in range(ticks):
        eng.step()

    result = {
        "fingerprint": env.fingerprint(),
        "life_trace": (root / "life_trace.jsonl").read_bytes(),
        "population": (root / "population.jsonl").read_bytes()
        if (root / "population.jsonl").exists() else b"",
    }
    eng.close()
    return result


def _assert_equivalent(tmp_path: Path, *, seed: int = SEED, population: int = 4,
                       ticks: int = TICKS, cfg_kw: dict | None = None,
                       label: str = "") -> None:
    s = _run(False, tmp_path / "s", seed=seed, population=population,
             ticks=ticks, cfg_kw=cfg_kw)
    b = _run(True, tmp_path / "b", seed=seed, population=population,
             ticks=ticks, cfg_kw=cfg_kw)

    assert s["fingerprint"] == b["fingerprint"], (
        f"[{label}] 世界指纹不一致：\n  serial = {s['fingerprint']}\n"
        f"  batch  = {b['fingerprint']}")
    assert s["life_trace"] == b["life_trace"], (
        f"[{label}] life_trace 不一致（{len(s['life_trace'])} vs "
        f"{len(b['life_trace'])} 字节）")
    assert s["population"] == b["population"], (
        f"[{label}] population.jsonl 不一致")


def _patch_serial_back_to_interleaved(monkeypatch) -> None:
    """把 serial 临时退回 Stage 1 的**交错**实现（只为此测试存在）。

    用途：证明下面那些等价断言**真的有牙齿** —— 若语义分叉回来，
    断言必须红。不改生产代码，只在测试内 monkeypatch。
    """
    def _legacy(self, organisms=None):  # noqa: ANN001
        rts = self._organisms if organisms is None else organisms
        out: dict = {}
        for rt in rts:
            rt.step_organism()          # ← 交错：observe→decide→commit
            fields = rt.trace_fields()
            if fields is not None:
                out[rt.organism_id] = fields
        return out

    monkeypatch.setattr(SimulationEngine, "_drive_organisms_serial", _legacy)


# --------------------------------------------------------------- 场景 1：同 zone 抢食


def test_contended_same_zone_food(tmp_path: Path) -> None:
    """★ **核心场景**：同 zone 抢食（探针抓到的 `seed=11 / tick=7` 场景）。

    这是 Stage 2 分叉的原始现场：4 个生物挤在少数 zone 抢同一批食物，
    后位个体在 serial 下必然看到被前位吃掉的世界。Stage 4.0 之后两条路径
    必须给出同一个结果。
    """
    _assert_equivalent(tmp_path, seed=11, population=4, ticks=8,
                       label="contended")


def test_contended_longer_run(tmp_path: Path) -> None:
    """拉长到 30 tick —— 分歧不会只在第 7 tick 冒一次头。"""
    _assert_equivalent(tmp_path, seed=11, population=4, ticks=30,
                       label="contended-30")


# --------------------------------------------------------------- 场景 2：跨 zone 无争抢


def test_sparse_no_contention(tmp_path: Path) -> None:
    """**无争抢**：食物充裕 + 每个 zone 都有 —— 没有竞争时本就该一致。

    这条用来区分"Stage 4 修好了"与"世界太简单、恰好没触发"：
    即便这里绿，`contended` 才是真正的判据。
    """
    _assert_equivalent(tmp_path, seed=3, population=2, ticks=10,
                       cfg_kw=dict(initial_food=64, max_food=128),
                       label="sparse")


# --------------------------------------------------------------- 场景 3：个体中途死亡


def test_organism_death_midway(tmp_path: Path) -> None:
    """**死亡边界**：让生物饿死，锁住"死亡那一 tick"两侧的阶段划分。

    Stage 3 的死亡逻辑在 `_commit_one` 内部（阶段 3），
    而 `_active_organism_ids()` 的过滤在下一 tick 才生效。
    如果两条路径对"谁在这一 tick 还活着"的判定不同，
    死亡边界就会漂 —— 这条测试专门锁它。

    造法：极小 `initial_food` + 高 `organism_lifespan` 之外的压力，
    让至少一个个体在 60 tick 内自然饿死。
    """
    _assert_equivalent(tmp_path, seed=5, population=4, ticks=60,
                       cfg_kw=dict(initial_food=2, max_food=4),
                       label="death")


def test_organism_age_limit_death(tmp_path: Path) -> None:
    """**AGE_LIMIT 死亡**：寿命到点 —— 与饿死是不同死因，走不同的收口点。"""
    _assert_equivalent(tmp_path, seed=5, population=3, ticks=40,
                       cfg_kw=dict(organism_lifespan=12),
                       label="age-limit")


# --------------------------------------------------------------- 场景 4：权限拒绝提前终止


def test_validator_denial_equivalence(tmp_path: Path) -> None:
    """**权限拒绝**：`Validator` 拒了动作 → fallback 路径必须一致。

    用"目标食物不存在"的强制策略制造 `INVALID_TARGET` 拒绝
    （这与阶段 ④-3 / ⑤ 观察到的 `(INVALID_PARAMS, organism.eat, target=None)`
    是同一类拒绝）。
    """
    events: list[dict] = []

    def _deny_policy(context):
        # 指向一个**必然不存在**的目标 → Validator 拒 → 走 fallback
        return {"action_type": "tool_call", "tool_id": "organism.eat",
                "target_id": "food:999999"}

    def _run_with_policy(batch: bool, root: Path) -> dict:
        root = Path(root)
        if root.exists():
            shutil.rmtree(root)
        env = SoftEnvironment.start(SoftEnvConfig(seed=9, population=2))
        eng = SimulationEngine(
            env, EngineConfig(out_dir=root, batch_brain=batch,
                              durable=True, snapshot_every=0))
        eng.resume_all_organisms(root / "life_trace.jsonl")
        for rt in eng.organisms:
            rt.policy = _deny_policy
        for _ in range(6):
            eng.step()
        result = {
            "fingerprint": env.fingerprint(),
            "life_trace": (root / "life_trace.jsonl").read_bytes(),
        }
        eng.close()
        return result

    s = _run_with_policy(False, tmp_path / "s")
    b = _run_with_policy(True, tmp_path / "b")
    assert s["fingerprint"] == b["fingerprint"], "被拒场景下两条路径分叉"
    assert s["life_trace"] == b["life_trace"], "被拒场景下 life_trace 不一致"


# --------------------------------------------------------------- 反向证明：这组测试有牙齿


def test_legacy_interleaved_actually_diverges(tmp_path: Path,
                                              monkeypatch) -> None:
    """★ **反向证明**：把 serial 退回交错实现 → `contended` 必须红。

    没有这条，上面所有绿都可能只是"世界太简单，两条路本来就一样"。
    这条测试证明：**判据本身能抓到 Stage 2 那个分叉**。

    （这正是 `runs/probe_stage4_obs_boundary.py` 在 Stage 4.0 Preflight
    实测到的现象 —— tick=7 起 serial 15/14/13 vs batch 16/16/16。）
    """
    _patch_serial_back_to_interleaved(monkeypatch)
    with pytest.raises(AssertionError):
        _assert_equivalent(tmp_path, seed=11, population=4, ticks=8,
                           label="legacy-must-diverge")


def test_legacy_interleaved_is_what_e001_used() -> None:
    """语义常量与 `e001` 的标注必须对得上（防止字符串被改坏）。

    `e001` 是在 Stage 4 之前的串行交错语义下跑出来的，其 manifest
    已显式标注为 `legacy-serial-interleaved`。这条测试把
    "标注字符串" 与 "代码里的常量" 锁在一起。
    """
    from simulation.persistence import (
        OBSERVATION_SEMANTICS_LEGACY_SERIAL,
        OBSERVATION_SEMANTICS_SYNCHRONOUS,
    )

    assert OBSERVATION_SEMANTICS_LEGACY_SERIAL == "legacy-serial-interleaved"
    assert OBSERVATION_SEMANTICS_SYNCHRONOUS == "synchronous"
    assert OBSERVATION_SEMANTICS_LEGACY_SERIAL != OBSERVATION_SEMANTICS_SYNCHRONOUS
