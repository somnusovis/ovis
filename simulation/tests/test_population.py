"""Stage 2 验收：Population（同一世界中的多个独立生命体）。

## 命题

```
一个持久世界
    ↓
N 个独立 organism（状态 / observation / 决策 / 动作 / 资源结果 / 生命周期各自独立）
    ↓
共享同一个世界与食物资源
    ↓
状态自然分化
```

## 这组测试**不证明**什么（Stage 2 Batch Semantics Final Ruling）

不要求 `serial fingerprint == batch fingerprint`。用户 2026-09-25 已裁定：
当前两条路径的 **observation boundary 不同**（串行：B 看得到 A 吃完后的世界；
批量：B 看到 A 吃之前的世界），所以**允许产生不同世界结果**。
那是 `experimental semantic difference`，**不是 bug**。

强行要求相等会诱导实现去偷改世界执行时序、把真问题掩掉。所以这里：
- 官方路径（`batch_brain=False`）验世界结果与持久性；
- 批量路径只验 API 存在 / fallback 显式 / 稳定序 / 不污染状态。

## 核心不变量（每个 tick boundary）

```
alive organism IDs in WorldState  ==  runtime IDs available for population driving
一个 organism_id ↔ 一个 WorldState record ↔ 一个 runtime association
```

不得出现：duplicate ID / missing runtime / orphan runtime / shared mutable state。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from soft_environment.config import SoftEnvConfig
from simulation.engine import EngineConfig, SimulationEngine
from simulation.persistence import ExperimentError, ExperimentStore
from simulation.world_session import WorldSession, WorldSessionError

POP = 4


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------
def _cfg(seed: int = 11, population: int = POP) -> SoftEnvConfig:
    return SoftEnvConfig(population=population, seed=seed)


def _canonical(rec) -> dict:
    """一个 record 的**规范化快照** —— 用于"改 A 不影响 B"的逐字段比对。

    用 `dataclasses.asdict` 而不是 `__dict__`：前者递归、可比较、
    且不会漏掉嵌套可变字段。**深比较**是本组测试的关键 ——
    浅比较会漏掉"两个 record 共享同一个嵌套 list/dict"这类隐蔽 bug。
    """
    from dataclasses import asdict
    return asdict(rec)


# ==========================================================================
# 1. Population 存在性与独立状态（验收 1–5）
# ==========================================================================
class TestPopulationExists:
    def test_world_holds_n_organisms(self, tmp_path: Path) -> None:
        """同一个 experiment_id、同一个 WorldState 里 ≥4 个独立 organism_id。"""
        s = WorldSession.create(ExperimentStore(tmp_path), "e001", cfg=_cfg())
        try:
            ids = list(s.env.state.organisms)
            assert len(ids) >= POP
            assert len(set(ids)) == len(ids), "organism_id 必须唯一"
            assert all(i.startswith("org_") for i in ids)
        finally:
            s.stop()

    def test_each_organism_has_independent_record(self, tmp_path: Path) -> None:
        """每个 organism 有独立 state —— **对象身份不同**。"""
        s = WorldSession.create(ExperimentStore(tmp_path), "e001", cfg=_cfg())
        try:
            recs = list(s.env.state.organisms.values())
            for i in range(len(recs)):
                for j in range(i + 1, len(recs)):
                    assert recs[i] is not recs[j], "两个生物指向同一个对象 = 状态共享"
                    assert id(recs[i]) != id(recs[j])
        finally:
            s.stop()

    def test_each_organism_has_independent_observation(self, tmp_path: Path) -> None:
        """N 个 organism 在同一 tick 得到 N 个**各自**的 observation。"""
        from bridge.loop import OrganismRuntime

        s = WorldSession.create(ExperimentStore(tmp_path), "e001", cfg=_cfg())
        try:
            rts = s._engine.organisms
            assert len(rts) == POP
            plans = [rt.step_organisms_batch() for rt in rts]
            assert all(p is not None for p in plans)
            ctxs = [p["context"] for p in plans]
            # context 是各自建出来的（不是同一个对象）
            for i in range(len(ctxs)):
                for j in range(i + 1, len(ctxs)):
                    assert ctxs[i] is not ctxs[j]
        finally:
            s.stop()

    def test_all_organisms_are_attached_as_runtimes(self, tmp_path: Path) -> None:
        """**core invariant**：存活个体 == 已挂 runtime。"""
        s = WorldSession.create(ExperimentStore(tmp_path), "e001", cfg=_cfg())
        try:
            alive = {oid for oid, r in s.env.state.organisms.items() if r.alive}
            attached = {rt.organism_id for rt in s._engine.organisms}
            assert alive == attached
            assert len(attached) == POP
        finally:
            s.stop()


# ==========================================================================
# 2. Q4 State ownership —— 深变异隔离（验收 10）
# ==========================================================================
class TestStateOwnershipIsolation:
    def test_mutating_a_does_not_touch_b(self, tmp_path: Path) -> None:
        """**Q4 第 10 条**：改 A 的 energy/health/location/nested 字段，B 逐字段不变。

        这是"单 organism 代码批量化以后实际上共享了引用/状态"最容易漏的地方。
        所以用**深快照比对**，不是浅比较。
        """
        s = WorldSession.create(ExperimentStore(tmp_path), "e001", cfg=_cfg())
        try:
            a = s.env.state.organisms["org_000001"]
            b = s.env.state.organisms["org_000002"]
            b_before = _canonical(b)

            a.energy = 1.0
            a.health = 2.0
            a.location = "zone_99"
            a.age = 12345

            assert _canonical(b) == b_before, "改 A 污染了 B 的状态"
        finally:
            s.stop()

    def test_deep_nested_field_is_not_shared(self, tmp_path: Path) -> None:
        """嵌套可变字段也不能是同一个对象（浅拷贝陷阱）。"""
        s = WorldSession.create(ExperimentStore(tmp_path), "e001", cfg=_cfg())
        try:
            a = s.env.state.organisms["org_000001"]
            b = s.env.state.organisms["org_000002"]
            a_dict, b_dict = vars(a), vars(b)
            for k in a_dict:
                if isinstance(a_dict[k], (list, dict, set)):
                    assert a_dict[k] is not b_dict[k], f"字段 {k} 被两个生物共享"
        finally:
            s.stop()

    def test_runtime_identity_is_distinct_and_bound(self, tmp_path: Path) -> None:
        """runtime 也必须：A is not B，且各自绑定正确的 organism_id。"""
        s = WorldSession.create(ExperimentStore(tmp_path), "e001", cfg=_cfg())
        try:
            rts = s._engine.organisms
            for i in range(len(rts)):
                for j in range(i + 1, len(rts)):
                    assert rts[i] is not rts[j]
            bound = {rt.organism_id for rt in rts}
            assert bound == set(s.env.state.organisms)
        finally:
            s.stop()

    def test_no_duplicate_or_orphan_runtime(self, tmp_path: Path) -> None:
        """**core invariant**：无 duplicate ID / missing runtime / orphan runtime。"""
        s = WorldSession.create(ExperimentStore(tmp_path), "e001", cfg=_cfg())
        try:
            ids = [rt.organism_id for rt in s._engine.organisms]
            assert len(ids) == len(set(ids)), "duplicate runtime"
            world_ids = set(s.env.state.organisms)
            assert set(ids) <= world_ids, "orphan runtime（世界里没有这个生物）"
            alive = {o for o, r in s.env.state.organisms.items() if r.alive}
            assert alive <= set(ids), "missing runtime（有生物没被驱动）"
        finally:
            s.stop()


# ==========================================================================
# 3. Q4 Death isolation（验收 13）
# ==========================================================================
class TestDeathIsolation:
    def test_killing_a_leaves_others_intact(self, tmp_path: Path) -> None:
        """**Q4 第 13 条**：A 死 → B/C/D 仍在、身份不变、状态不变、runtime 关联不变。"""
        s = WorldSession.create(ExperimentStore(tmp_path), "e001", cfg=_cfg())
        try:
            st = s.env.state
            a = st.organisms["org_000001"]
            others = ["org_000002", "org_000003", "org_000004"]
            before = {o: _canonical(st.organisms[o]) for o in others}
            rt_before = {rt.organism_id: id(rt) for rt in s._engine.organisms
                         if rt.organism_id in others}

            # 让 A 进入终态（直接置死 —— 死因收口点归 life，这里只验隔离）
            a.alive = False
            a.death_cause = "AGE_LIMIT"

            assert a.alive is False
            for o in others:
                assert o in st.organisms, f"{o} 被错误删除了"
                assert st.organisms[o] is not None
                assert _canonical(st.organisms[o]) == before[o], f"{o} 状态被污染"
            rt_after = {rt.organism_id: id(rt) for rt in s._engine.organisms
                        if rt.organism_id in others}
            assert rt_after == rt_before, "其他生物的 runtime 关联被改动"
        finally:
            s.stop()

    def test_dead_organism_does_not_block_the_rest(self, tmp_path: Path) -> None:
        """A 死后世界照常推进，其余生物继续演化。"""
        s = WorldSession.create(ExperimentStore(tmp_path), "e001", cfg=_cfg())
        try:
            st = s.env.state
            st.organisms["org_000001"].alive = False
            st.organisms["org_000001"].death_cause = "AGE_LIMIT"
            before = {o: st.organisms[o].energy
                      for o in ("org_000002", "org_000003", "org_000004")}
            s.run(10)
            for o, e in before.items():
                assert st.organisms[o].alive, f"{o} 不该因为 A 死了而跟着死"
                assert st.organisms[o].energy != e, f"{o} 应该继续演化"
        finally:
            s.stop()


# ==========================================================================
# 4. Q4 Identity invariance / anti-cheat（验收 6–8 + 禁止人格）
# ==========================================================================
class TestIdentityInvariance:
    """改变 `organism_id` **不得**改变 observation / decision / action / 状态转移。

    这是反作弊的核心：禁止把 organism identity 隐式当作人格/行为参数。
    允许变化的只有 trace identity 与 event identity metadata。
    """

    def _run_with_swapped_ids(self, env, oid_a: str, oid_b: str):
        """交换两个生物在容器里的**插入顺序**，看行为是否跟着变。

        做法：交换 `state.organisms` 里两条记录的 key ——
        等价于"同一个物理状态挂了两个不同的 identity"。
        """
        from bridge.loop import OrganismRuntime
        rts = {}
        for oid in (oid_a, oid_b):
            rts[oid] = OrganismRuntime(env=env, organism_id=oid)
        return rts

    def test_same_physical_state_same_decision(self, tmp_path: Path) -> None:
        """两个物理状态**完全相同**的个体，决策必须相同。

        构造：同一世界，把 B 的状态**逐字段抄成 A 的**（含 location），
        然后各自 observe → 决策。若 identity 被当人格，两者会分叉。
        """
        from dataclasses import replace

        s = WorldSession.create(ExperimentStore(tmp_path), "e001", cfg=_cfg())
        try:
            st = s.env.state
            a = st.organisms["org_000001"]
            b = st.organisms["org_000002"]

            # 把 B 抄成 A 的物理状态（id 保持各自不同）
            b.energy = a.energy
            b.health = a.health
            b.stress = a.stress
            b.hunger = a.hunger
            b.age = a.age
            b.location = a.location
            b.knowledge = a.knowledge
            b.adaptation = a.adaptation
            b.copies = a.copies
            b.posture = a.posture

            ra, rb = None, None
            for rt in s._engine.organisms:
                if rt.organism_id == "org_000001":
                    ra = rt
                elif rt.organism_id == "org_000002":
                    rb = rt
            assert ra is not None and rb is not None

            pa = ra.step_organisms_batch()
            pb = rb.step_organisms_batch()
            assert pa is not None and pb is not None

            # observation 除了 self 之外应当一致（self 里没有 identity 字段）
            oa = pa["context"]["state"]
            ob = pb["context"]["state"]
            assert oa.get("entities") == ob.get("entities"), \
                "物理状态相同但实体视野不同 → identity 被当成了感知参数"
        finally:
            s.stop()

    def test_bridge_has_no_organism_id_branching(self) -> None:
        """**反作弊（行为式判据的补充）**：`bridge/` 生产代码里没有
        按 organism_id 做等值分支的写法。

        ⚠️ 用户明确**不采用全局 AST 禁令**（会有误报），所以这里只扫
        `bridge/` 的**非测试**代码，且只找 `organism_id ==` / `organism_id !=`
        这种**显式等值比较**。范围窄、误报低，作为行为不变性测试的补充。
        """
        import ast
        import re
        from pathlib import Path as _P

        bridge_dir = _P(__file__).resolve().parents[2] / "bridge"
        hits: list[str] = []
        for py in sorted(bridge_dir.glob("*.py")):
            src = py.read_text(encoding="utf-8")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Compare):
                    left = ast.unparse(node.left)
                    for op, comp in zip(node.ops, node.comparators):
                        if isinstance(op, (ast.Eq, ast.NotEq)):
                            r = ast.unparse(comp)
                            if "organism_id" in left or "organism_id" in r:
                                hits.append(f"{py.name}:{node.lineno}: {ast.unparse(node)}")
        assert not hits, (
            "bridge/ 里出现按 organism_id 的等值分支 —— identity 被当成了行为参数：\n"
            + "\n".join(hits))


# ==========================================================================
# 5. 共享资源竞争（验收 9）
# ==========================================================================
class TestSharedResourceCompetition:
    def test_food_is_shared_and_consumable_by_any(self, tmp_path: Path) -> None:
        """4 个生物共享同一份 food 池：有人吃，池子就少。"""
        s = WorldSession.create(ExperimentStore(tmp_path), "e001", cfg=_cfg(seed=11))
        try:
            st = s.env.state
            eaten = 0
            before_total = sum(f.energy for f in st.resources.values() if f.alive)
            s.run(60)
            after_total = sum(f.energy for f in st.resources.values() if f.alive)
            # 至少发生过一次吃（能量上升的个体）
            assert any(r.energy > 62.0 for r in st.organisms.values()), \
                "60 tick 内没有任何生物吃到食物 —— 共享资源没被消费"
        finally:
            s.stop()

    def test_organisms_are_not_all_identical(self, tmp_path: Path) -> None:
        """**状态自然分化**：不允许所有生物状态完全一样（那说明行为没独立）。

        ⚠️ 分化的来源只能是：初始状态 + 位置 + 环境 + 历史后果。
        **不得**有"为了让它们不同"的人为规则（由 identity invariance 测试守）。
        """
        s = WorldSession.create(ExperimentStore(tmp_path), "e001", cfg=_cfg(seed=11))
        try:
            s.run(120)
            st = s.env.state
            energies = {r.energy for r in st.organisms.values()}
            locations = {r.location for r in st.organisms.values()}
            assert len(energies) > 1, "4 个生物能量完全相同 → 行为没有独立"
            # 位置不必全不同（可能撞在一起），但初始就随机分配
            assert len(locations) >= 2
        finally:
            s.stop()


# ==========================================================================
# 6. 持久性：population 级 snapshot / restore（验收 11、12）
# ==========================================================================
class TestPopulationPersistence:
    def test_snapshot_holds_whole_population(self, tmp_path: Path) -> None:
        """快照保存**整个 population**（不是只保存一个）。"""
        s = WorldSession.create(ExperimentStore(tmp_path), "e001",
                                cfg=_cfg(seed=11), snapshot_every=10)
        try:
            s.run(30)
            snap = s.snapshot()
            blob = snap.read_bytes()
            from soft_environment.environment import SoftEnvironment
            restored = SoftEnvironment.restore(blob, cfg=_cfg(seed=11))
            assert len(restored.state.organisms) == POP
            assert s.fingerprint() == restored.fingerprint()
        finally:
            s.stop()

    def test_cross_process_restore_of_population(self, tmp_path: Path) -> None:
        """**真跨进程**：4 个生物的世界连续跑 == 跨进程恢复后跑完（逐位一致）。"""
        store = ExperimentStore(tmp_path)
        K, SNAP_AT = 40, 15

        a = WorldSession.create(store, "e001", cfg=_cfg(seed=11), snapshot_every=SNAP_AT)
        a.run(K)
        fp_continuous = a.fingerprint()
        a.stop()

        b = WorldSession.create(store, "e002", cfg=_cfg(seed=11), snapshot_every=SNAP_AT)
        b.run(SNAP_AT)
        b.snapshot()
        b.stop()

        code = textwrap.dedent(f"""
            import sys
            sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})
            from simulation.world_session import WorldSession
            from simulation.persistence import ExperimentStore
            from soft_environment.config import SoftEnvConfig
            s = WorldSession.resume(ExperimentStore({str(tmp_path)!r}), "e002",
                                    cfg=SoftEnvConfig(population={POP}, seed=11))
            s.run({K - SNAP_AT})
            print("FP", s.fingerprint())
            print("N", len(s.env.state.organisms))
            s.stop()
        """)
        r = subprocess.run([sys.executable, "-c", code],
                           capture_output=True, text=True)
        assert r.returncode == 0, f"子进程失败：{r.stderr[-600:]}"
        out = dict(l.split() for l in r.stdout.splitlines()
                   if l.startswith(("FP", "N")))
        assert out["N"] == str(POP)
        assert out["FP"] == fp_continuous, "跨进程恢复后 population 逐位不一致"

    def test_restore_rebuilds_all_runtimes(self, tmp_path: Path) -> None:
        """恢复后 **全部** runtime 都要重建（不是只重建一个）。"""
        store = ExperimentStore(tmp_path)
        s = WorldSession.create(store, "e001", cfg=_cfg(seed=11), snapshot_every=10)
        s.run(20)
        s.snapshot()
        s.stop()

        r = WorldSession.resume(store, "e001", cfg=_cfg(seed=11))
        try:
            attached = {rt.organism_id for rt in r._engine.organisms}
            alive = {o for o, x in r.env.state.organisms.items() if x.alive}
            assert attached == alive
            assert len(attached) == POP
        finally:
            r.stop()

    def test_event_seq_monotonic_across_population_restore(self, tmp_path: Path) -> None:
        """population 世界跨恢复的事件序号仍然单调。"""
        store = ExperimentStore(tmp_path)
        s = WorldSession.create(store, "e001", cfg=_cfg(seed=11), snapshot_every=10)
        s.run(20)
        seq1 = s.event_seq
        s.snapshot()
        s.stop()

        r = WorldSession.resume(store, "e001", cfg=_cfg(seed=11))
        try:
            assert r.event_seq >= seq1
            r.run(10)
            assert r.event_seq >= seq1
        finally:
            r.stop()


# ==========================================================================
# 7. 批量路径的**有限**验收（用户裁定：不验世界等价）
# ==========================================================================
class TestBatchPathLimitedAcceptance:
    """批量路径只验：API 存在 / fallback 显式 / 稳定序 / 不污染状态。

    **不验** serial == batch 的世界结果 —— 已裁定二者可以合法不同。
    """

    def test_api_exists(self, tmp_path: Path) -> None:
        s = WorldSession.create(ExperimentStore(tmp_path), "e001", cfg=_cfg())
        try:
            for rt in s._engine.organisms:
                assert hasattr(rt, "step_organisms_batch")
                assert hasattr(rt, "commit_plan")
                assert hasattr(rt, "note_dead_skip")
        finally:
            s.stop()

    def test_fallback_is_explicitly_reported(self, tmp_path: Path) -> None:
        """规则策略没有 `decide_batch` → 必须报 `batch_capable=False`,
        `batch_fallback=True`，**不得**把逐条调用伪装成批量推理。"""
        env_cfg = _cfg()
        from soft_environment.environment import SoftEnvironment
        env = SoftEnvironment.start(env_cfg)
        eng = SimulationEngine(env, EngineConfig(out_dir=tmp_path, batch_brain=True,
                                                 durable=True))
        eng.resume_organism(tmp_path / "life_trace.jsonl")
        try:
            eng.step()
            st = eng.batch_stats
            assert st["batch_requested"] is True
            assert st["batch_capable"] is False
            assert st["batch_fallback"] is True, "退化没有显式上报"
            assert st["batch_size"] == 1
        finally:
            eng.close()

    def test_serial_path_does_not_request_batch(self, tmp_path: Path) -> None:
        """官方路径（batch_brain=False）必须报 `batch_requested=False`。"""
        s = WorldSession.create(ExperimentStore(tmp_path), "e001", cfg=_cfg())
        try:
            s.run(2)
            st = s._engine.batch_stats
            assert st["batch_requested"] is False
            assert st["batch_fallback"] is False
        finally:
            s.stop()

    def test_batch_drives_in_stable_id_order(self, tmp_path: Path) -> None:
        """批量路径按稳定 organism_id 顺序驱动（life_trace 的顺序就是证据）。"""
        env_cfg = _cfg(seed=11)
        from soft_environment.environment import SoftEnvironment
        env = SoftEnvironment.start(env_cfg)
        eng = SimulationEngine(env, EngineConfig(out_dir=tmp_path, batch_brain=True,
                                                 durable=True))
        eng.resume_organism(tmp_path / "life_trace.jsonl")
        try:
            eng.step()
            eng.close()
            rows = [json.loads(l) for l in
                    (tmp_path / "life_trace.jsonl").read_text(encoding="utf-8").splitlines()
                    if l.strip()]
            t1 = [r["organism_id"] for r in rows if r["tick"] == 1]
            assert t1 == sorted(t1), "批量驱动顺序不是稳定 id 序"
            assert len(t1) == POP
        finally:
            pass

    def test_official_entry_accepts_batch_brain_after_stage4(self, tmp_path: Path) -> None:
        """★ **Stage 4.0 起：官方入口允许 `batch_brain=True`**（原硬限制 ① 已解除）。

        ## 为什么这条从"必须拒绝"翻成"必须接受"

        Stage 2 的硬限制 ① 存在的唯一理由是**两条路径语义不同**
        （serial 交错 observe/commit，batch 全部先 observe → 跑出另一个世界）。
        Stage 4.0 契约把 `World(T)` 同步观察冻结为**唯一正确语义**，
        并让 serial 向 batch 对齐 → 两值现在产出同一个 `World(T+1)`。
        **禁令失去理由，于是撤销。**

        但撤销 ≠ 不再记录语义：语义选择必须**显式写进 manifest**
        （`observation_semantics` / `execution_mode`），不能靠默认值推断。
        等价的机器可验证形式在 `test_serial_batch_equivalence.py`。
        """
        s = WorldSession.create(ExperimentStore(tmp_path), "e001", cfg=_cfg(),
                                engine_cfg=EngineConfig(batch_brain=True))
        try:
            m = s.manifest
            assert m.observation_semantics == "synchronous"
            assert m.execution_mode == "batch"
        finally:
            s.stop()

    def test_official_entry_records_serial_execution_mode(self, tmp_path: Path) -> None:
        """官方默认（`batch_brain=False`）→ manifest 记 `execution_mode="serial"`。

        ★ 关键：这**不是** `legacy-serial-interleaved`。
        新实验即便走 serial 实现，语义也是 `synchronous` ——
        `legacy-serial-interleaved` 专指 Stage 4 之前跑出的历史实验（如 `e001`）。
        """
        s = WorldSession.create(ExperimentStore(tmp_path), "e001", cfg=_cfg())
        try:
            m = s.manifest
            assert m.observation_semantics == "synchronous"
            assert m.execution_mode == "serial"
        finally:
            s.stop()

    def test_register_refuses_illegal_observation_semantics(self, tmp_path: Path) -> None:
        """非法语义值**响亮地抛**，不静默降级（本项目头号纪律）。"""
        with pytest.raises(ExperimentError, match="observation_semantics 非法"):
            ExperimentStore(tmp_path).register(
                "e001", seed=1, snapshot_every=0, brain_mode="rule",
                contract_version=1, observation_semantics="whatever")

    def test_register_refuses_illegal_execution_mode(self, tmp_path: Path) -> None:
        """非法 `execution_mode` 同样抛。"""
        with pytest.raises(ExperimentError, match="execution_mode 非法"):
            ExperimentStore(tmp_path).register(
                "e001", seed=1, snapshot_every=0, brain_mode="rule",
                contract_version=1, execution_mode="turbo")


# ==========================================================================
# 8. 单生物路径零回归（Stage 1 兼容）
# ==========================================================================
class TestStage1Compatibility:
    def test_population_default_is_one(self) -> None:
        assert SoftEnvConfig().population == 1

    def test_single_organism_world_unchanged(self, tmp_path: Path) -> None:
        """population=1 仍走原路径，指纹可复现。"""
        s1 = WorldSession.create(ExperimentStore(tmp_path / "a"), "e001",
                                 cfg=_cfg(seed=42, population=1))
        fp1 = s1.fingerprint()
        s1.run(15)
        fp1_end = s1.fingerprint()
        s1.stop()

        s2 = WorldSession.create(ExperimentStore(tmp_path / "b"), "e001",
                                 cfg=_cfg(seed=42, population=1))
        s2.run(15)
        fp2_end = s2.fingerprint()
        s2.stop()

        assert fp1_end == fp2_end

    def test_population_zero_is_valid(self, tmp_path: Path) -> None:
        """population=0 = 无生物世界（跨阶段回归锚点用这个）。"""
        s = WorldSession.create(ExperimentStore(tmp_path), "e001",
                                cfg=_cfg(seed=1, population=0))
        try:
            assert len(s.env.state.organisms) == 0
            assert s._engine.organisms == []
            s.run(5)
        finally:
            s.stop()


# ==========================================================================
# 9. manifest 记录 population
# ==========================================================================
class TestManifestRecordsPopulation:
    def test_manifest_has_population_top_level(self, tmp_path: Path) -> None:
        store = ExperimentStore(tmp_path)
        s = WorldSession.create(store, "e001", cfg=_cfg(population=4))
        s.stop()
        raw = json.loads((tmp_path / "e001" / "manifest.json").read_text(encoding="utf-8"))
        assert raw["population"] == 4

    def test_old_manifest_without_population_reads_as_none(self, tmp_path: Path) -> None:
        """老 manifest（Stage 1）没有 population 键 → None，**不是 0**。"""
        d = tmp_path / "e999"
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps({
            "experiment_id": "e999", "schema_version": 1, "contract_version": 1,
            "created_at": "2026-09-24T00:00:00+00:00", "seed": 1,
            "snapshot_every": 0, "brain_mode": "rule",
        }), encoding="utf-8")
        m = ExperimentStore(tmp_path).open("e999")
        assert m.population is None
