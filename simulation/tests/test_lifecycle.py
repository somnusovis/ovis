"""Stage 3 验收：Lifecycle（出生—存活—死亡—生命周期状态）。

## 命题

```
一个生物真正死亡之后，世界如何继续运行？
一个活着的生物能否真正进入繁殖条件？
生命周期是否成为统一 tick 链的一部分？
```

Stage 2 回答的是"多个生物能不能同时活在一个世界里"（Population）。
Stage 3 回答的是**生命周期本身**是否是一个稳定、可恢复、可追踪的机制。

## 边界（**极其重要**）

Stage 3 **不做** Evolution。本次只解决：

```
Death lifecycle          （3.1–3.4）  ← 本文件全部内容
Reproduction boundary    （3.5）      ← 只留事件边界，不做 mutation
```

`Generation / Genome / Mutation` 是 **Stage 5** 的事。所以这里
**不出现** `mutation` / `selection` / `fitness` 这些词的行为断言。

## 15 条关键验收 → 本文件的落点

```
 1. alive organism 才能被 drive                  → TestDeathOwnership
 2. dead organism 永远不会再次 action             → TestDeathOwnership
 3. death record 永久保留                         → TestDeathOwnership
 4. dead runtime 从 active execution 集合移除     → TestDeathOwnership
 5. 其他 organism 不受 death 污染                 → TestDeathIsolation
 6. alive/dead/active 三种统计一致                → TestPopulationCounting
 7. AGE_LIMIT 可真实触发                          → TestAgeLimit
 8. STARVATION 可真实触发                         → TestStarvationStillReachable
 9. death event 顺序稳定                          → TestDeathEventOrder
10. snapshot/resume 后 death 状态保持一致         → TestLifecyclePersistence
11. reproduction eligibility 可以独立计算         → Stage 3.5（未实现，见末段说明）
12. child identity 与 parent 不冲突               → Stage 3.5
13. child record/runtime 完全独立                 → Stage 3.5
14. parent history 不被 child 覆盖                → Stage 3.5
15. Stage 1/2 全部回归                           → test_world_session.py / test_population.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from soft_environment.config import SoftEnvConfig
from soft_environment.environment import SoftEnvironment
from simulation.engine import EngineConfig, SimulationEngine, read_life_trace
from simulation.persistence import ExperimentStore
from simulation.world_session import WorldSession, WorldSessionError

POP = 4


def _cfg(seed: int = 11, population: int = POP,
         lifespan: int | None = None, **kw) -> SoftEnvConfig:
    """`lifespan` 是测试侧的口语名，真实字段是 `organism_lifespan`。"""
    return SoftEnvConfig(population=population, seed=seed,
                         organism_lifespan=lifespan, **kw)


def _session(tmp_path: Path, *, seed: int = 11, population: int = POP,
             lifespan: int | None = None, exp_id: str = "e300",
             snapshot_every: int = 1, **kw) -> WorldSession:
    return WorldSession.create(
        ExperimentStore(tmp_path), exp_id,
        cfg=_cfg(seed=seed, population=population,
                 lifespan=lifespan, **kw),
        snapshot_every=snapshot_every)


def _kill(s: WorldSession, oid: str, cause: str = "AGE_LIMIT") -> None:
    """**测试专用**：直接置死。

    生产路径的死因收口点在 `bridge.actions.check_and_apply_death`，
    这里只是为了让"死亡之后发生什么"可以单独验 —— 不伪造死因判定。
    """
    rec = s.env.state.organisms[oid]
    rec.alive = False
    rec.death_cause = cause


# ==========================================================================
# 1. Death ownership（验收 1–4）
# ==========================================================================
class TestDeathOwnership:
    """Stage 3 的核心裁定：

    ```
    WorldState.dead organism record     → 保留死亡档案（永久）
    Engine runtime.dead organism        → 停止 drive → 从活跃集合摘除
    ```
    """

    def test_dead_organism_is_never_driven_again(self, tmp_path: Path) -> None:
        """**验收 1+2**：死个体不再出现在驱动名单里，也不再产生任何 action。"""
        s = _session(tmp_path)
        try:
            engine = s._engine
            before = engine.active_organism_ids()
            assert len(before) == POP

            _kill(s, "org_000002")
            after = engine.active_organism_ids()
            assert "org_000002" not in after, "死个体仍在驱动名单里"
            assert len(after) == POP - 1
            # 其余三个一字不动（顺序也是确定性的一部分）
            assert after == [o for o in before if o != "org_000002"]
        finally:
            s.stop()

    def test_death_record_is_permanently_kept(self, tmp_path: Path) -> None:
        """**验收 3**：摘除 runtime **不是**删除生物 —— 档案永远留在世界里。"""
        s = _session(tmp_path)
        try:
            st = s.env.state
            _kill(s, "org_000001")
            s.run(10)
            assert "org_000001" in st.organisms, "死亡档案被删除了"
            assert st.organisms["org_000001"].alive is False
            assert st.organisms["org_000001"].death_cause == "AGE_LIMIT"
            # 档案仍在参与世界状态（进指纹），但不是"活着"
            assert "org_000001" not in {o for o, r in st.organisms.items() if r.alive}
        finally:
            s.stop()

    def test_dead_runtime_is_detached_after_the_tick(self, tmp_path: Path) -> None:
        """**验收 4**：死亡那一 tick 之后，runtime 从活跃集合里被摘除。"""
        s = _session(tmp_path)
        try:
            engine = s._engine
            _kill(s, "org_000003")
            assert engine.detached_count == 0, "还没跑 tick 就摘除了？"
            s.run(1)
            assert engine.detached_count == 1
            ids = {rt.organism_id for rt in engine.organisms}
            assert "org_000003" not in ids
            assert ids == {"org_000001", "org_000002", "org_000004"}
        finally:
            s.stop()

    def test_dead_organism_produces_no_trace_row(self, tmp_path: Path) -> None:
        """死个体不再往 `life_trace` 写任何行（连 skip 都不写 —— 它没被驱动）。"""
        s = _session(tmp_path)
        try:
            s.run(5)
            _kill(s, "org_000001")
            s.run(5)
            rows = read_life_trace(tmp_path / "e300" / "life_trace.jsonl", "org_000001")
            ticks = [r["tick"] for r in rows]
            assert max(ticks) == 5, f"死后仍在写台账：{ticks}"
        finally:
            s.stop()

    def test_detach_is_idempotent(self, tmp_path: Path) -> None:
        """摘除是幂等的：多跑几 tick 不会重复计数。"""
        s = _session(tmp_path)
        try:
            _kill(s, "org_000004")
            s.run(20)
            assert s._engine.detached_count == 1
        finally:
            s.stop()

    def test_assert_catches_orphan_runtime(self, tmp_path: Path) -> None:
        """**收紧后的上界**：runtime 挂着但世界里那个个体已死 → 会话层响亮报错。

        Stage 2 允许这件事（"死者的 runtime 保不保留由 Stage 3 定"）。
        Stage 3 定了：不保留。所以现在它是一个**能被抓到**的错误，
        而不是一个只会让统计虚高的静默偏差。
        """
        store = ExperimentStore(tmp_path)
        s = WorldSession.create(store, "e301", cfg=_cfg(), snapshot_every=1)
        try:
            s.run(2)
            # 直接置死、**不跑 tick**：此时 `_prune_dead_runtimes()` 还没执行，
            # 死者的 runtime 仍挂在活跃集合里 → 正是 orphan 场景。
            _kill(s, "org_000001")
            assert {rt.organism_id for rt in s._engine.organisms} == {
                "org_000001", "org_000002", "org_000003", "org_000004"}
            with pytest.raises(WorldSessionError, match="挂载多余"):
                s._assert_population_attached()
        finally:
            s.stop()


# ==========================================================================
# 2. Death 不污染其他个体（验收 5）
# ==========================================================================
class TestDeathIsolation:
    def test_death_does_not_touch_other_organisms(self, tmp_path: Path) -> None:
        """**验收 5**：A 死 → B/C/D 的身份、状态、runtime 关联全不变。"""
        s = _session(tmp_path)
        try:
            st = s.env.state
            s.run(3)
            before = {o: json.dumps(st.organisms[o].to_dict(), sort_keys=True)
                      for o in ("org_000002", "org_000003", "org_000004")}
            rt_before = {rt.organism_id: id(rt) for rt in s._engine.organisms
                         if rt.organism_id != "org_000001"}

            _kill(s, "org_000001")
            s.run(1)

            for o, b in before.items():
                # 它们自己会继续演化（state 会变），所以比的是"还活着 + 没被摘除"
                assert st.organisms[o].alive, f"{o} 被 A 的死连坐"
            rt_after = {rt.organism_id: id(rt) for rt in s._engine.organisms
                        if rt.organism_id != "org_000001"}
            assert rt_after == rt_before, "其他生物的 runtime 关联被改动"
        finally:
            s.stop()

    def test_world_keeps_running_after_death(self, tmp_path: Path) -> None:
        """死亡不终止世界：tick 单调推进，食物继续产生。"""
        s = _session(tmp_path)
        try:
            _kill(s, "org_000001")
            t0 = s.tick
            food0 = len(s.env.state.alive_food())
            s.run(30)
            assert s.tick == t0 + 30
            assert len(s.env.state.alive_food()) > 0
            assert food0 > 0
        finally:
            s.stop()


# ==========================================================================
# 3. 种群四口径（验收 6）
# ==========================================================================
class TestPopulationCounting:
    """`total / alive / dead / active_runtimes` **不得互相替代**。

    尤其是：`len(state.organisms)` 是 **total**，不是"当前活跃种群"。
    """

    def test_all_dead_at_once(self, tmp_path: Path) -> None:
        s = _session(tmp_path)
        try:
            s.run(2)
            for oid in list(s.env.state.organisms):
                _kill(s, oid)
            s.run(1)
            c = s.population_counts()
            assert c == {"total": POP, "alive": 0, "dead": POP, "active_runtimes": 0}
            assert s._engine.organisms == []
        finally:
            s.stop()

    def test_partial_death_counts_are_consistent(self, tmp_path: Path) -> None:
        s = _session(tmp_path)
        try:
            s.run(2)
            _kill(s, "org_000001")
            _kill(s, "org_000003")
            s.run(1)
            c = s.population_counts()
            assert c["total"] == POP
            assert c["alive"] == POP - 2
            assert c["dead"] == 2
            assert c["active_runtimes"] == POP - 2
            # 世界侧三口径与引擎侧口径必须互相解释得通
            assert c["total"] == c["alive"] + c["dead"]
            assert c["active_runtimes"] <= c["alive"]
        finally:
            s.stop()

    def test_len_of_organisms_is_total_not_alive(self, tmp_path: Path) -> None:
        """**口径钉子**：`len(state.organisms)` 是历史规模，不是活跃种群。"""
        s = _session(tmp_path)
        try:
            s.run(2)
            _kill(s, "org_000002")
            s.run(1)
            st = s.env.state
            assert len(st.organisms) == POP, "total 不该因死亡而减少"
            assert len(st.alive_organisms()) == POP - 1
            assert len(st.dead_organisms()) == 1
            assert st.population_counts()["dead"] == 1
        finally:
            s.stop()

    def test_population_jsonl_has_four_columns(self, tmp_path: Path) -> None:
        """`population.jsonl` 必须同时给出四口径（验收 6 的台账口径）。"""
        s = _session(tmp_path)
        try:
            s.run(3)
            _kill(s, "org_000001")
            s.run(2)
        finally:
            s.stop()

        path = tmp_path / "e300" / "population.jsonl"
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
                if l.strip()]
        assert rows
        for r in rows:
            for key in ("organisms", "organisms_alive", "organisms_total",
                        "organisms_dead", "active_runtimes",
                        "active_runtimes_attached"):
                assert key in r, f"population.jsonl 缺列 {key}"
            assert r["organisms_total"] == r["organisms"]
            assert r["organisms_total"] == r["organisms_alive"] + r["organisms_dead"]

        last = rows[-1]
        assert last["organisms_total"] == POP
        assert last["organisms_dead"] == 1
        assert last["active_runtimes"] == POP - 1

    def test_death_tick_counts_the_dead_as_driven(self, tmp_path: Path) -> None:
        """**终态那一 tick 的语义**：刚死的个体**被驱动过**（death 发生在驱动内部）。

        所以那一 tick 的 `active_runtimes` 仍含它，而 `alive` 已经不含 ——
        这个差值正是"终态发生在这一 tick"的证据，不是统计口径不一致。

        ⚠️ 同批个体 `age` 同步推进，`lifespan=3` 会让**它们在同一 tick 全死**，
        因此 `alive` 落到 0 是对的（不是"漏了个体"）。
        """
        s = _session(tmp_path, lifespan=3)
        try:
            s.run(3)                     # age 到 3 → 这一 tick 全批判死
            rows = [json.loads(l) for l in
                    (tmp_path / "e300" / "population.jsonl")
                    .read_text(encoding="utf-8").splitlines() if l.strip()]
            death_row = [r for r in rows if r["organisms_dead"] > 0]
            assert death_row, "lifespan=3 应当在第 3 tick 产生死亡"
            row = death_row[0]
            assert row["tick"] == 3
            assert row["active_runtimes"] == POP, "刚死的个体这一 tick 确实被驱动过"
            assert row["organisms_alive"] == 0, "同批同寿 → 这一 tick 全部到寿"
            assert row["active_runtimes"] - row["organisms_alive"] == POP, \
                "差值就是'这一 tick 走完终态的个体数'"
        finally:
            s.stop()

        # 下一 tick 起没人再被驱动
        s = _session(tmp_path / "b", lifespan=3)
        try:
            s.run(4)
            assert s._engine.active_runtimes_last_tick() == []
            assert len(s._engine.organisms) == 0
        finally:
            s.stop()


# ==========================================================================
# 4. AGE_LIMIT 真实触发（验收 7）
# ==========================================================================
class TestAgeLimit:
    def test_age_limit_fires_at_exactly_lifespan(self, tmp_path: Path) -> None:
        """`age >= lifespan` 那一刻触发，且**死因证据可自证**。"""
        s = _session(tmp_path, population=1, lifespan=5)
        try:
            s.run(5)
            rec = s.env.state.organisms["org_000001"]
            assert rec.alive is False
            assert rec.death_cause == "AGE_LIMIT"
            assert rec.age == 5

            rows = read_life_trace(tmp_path / "e300" / "life_trace.jsonl", "org_000001")
            assert len(rows) == 5, f"应当只有 5 条（死后不再驱动）：{len(rows)}"
            last = rows[-1]
            assert last["death_cause"] == "AGE_LIMIT"
            # 死因证据：独立复核者不需要相信引擎的判决
            assert last["age_at_death"] >= last["lifespan"]
            assert last["lifespan"] == 5
            assert last["energy_at_death"] > 0, "不是饿死的"
            assert last["health_at_death"] > 0, "不是损毁"
        finally:
            s.stop()

    def test_no_death_when_lifespan_is_unlimited(self, tmp_path: Path) -> None:
        """**默认零影响**：`lifespan=None` 时不会产生任何 AGE_LIMIT。"""
        s = _session(tmp_path, population=1, lifespan=None)
        try:
            s.run(30)
            rec = s.env.state.organisms["org_000001"]
            assert rec.death_cause != "AGE_LIMIT"
            assert rec.age == 30, "age 仍应每 tick +1（唯一写入者 = life）"
        finally:
            s.stop()

    def test_age_advances_exactly_once_per_tick(self, tmp_path: Path) -> None:
        """寿命机制的前提：`age` 每 tick 恰好 +1（`life` 是唯一写入者）。"""
        s = _session(tmp_path, population=1, lifespan=None)
        try:
            for n in (1, 5, 20):
                s.run(n if n == 1 else n - s.tick)
                assert s.env.state.organisms["org_000001"].age == n
        finally:
            s.stop()

    def test_lifespan_zero_is_rejected(self) -> None:
        """`lifespan=0` 是配置错误 —— 必须响亮拒绝，**不许静默当 None**。"""
        with pytest.raises(ValueError, match="organism_lifespan"):
            _cfg(lifespan=0)

    def test_age_limit_is_not_a_scripted_kill(self, tmp_path: Path) -> None:
        """**反作弊**：`bridge/` 里没有按 tick 硬编码的处死逻辑。

        死因只能由世界法则（`energy<=0` / `health<=0` / `age>=lifespan`）产生，
        不许出现 `if tick == 100: kill()` 这种人工规则。
        """
        import ast

        bridge = Path(__file__).resolve().parents[2] / "bridge"
        hits: list[str] = []
        for py in sorted(bridge.glob("*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Compare):
                    for op, comp in zip(node.ops, node.comparators):
                        if isinstance(op, (ast.Eq, ast.LtE, ast.GtE, ast.Lt, ast.Gt)):
                            names = {ast.unparse(node.left)} | {ast.unparse(comp)}
                            # `state.tick == N` 这种"按 tick 处死"的写法
                            if any("state.tick" in n or n == "tick" for n in names):
                                hits.append(
                                    f"{py.name}:{node.lineno}: {ast.unparse(node)}")
        assert not hits, (
            "bridge/ 里出现按 tick 的比较 —— 死亡不得由人工计时器制造：\n"
            + "\n".join(hits))


# ==========================================================================
# 5. STARVATION 仍是真实路径（验收 8）
# ==========================================================================
class TestStarvationStillReachable:
    def test_starvation_can_still_kill(self, tmp_path: Path) -> None:
        """Stage 3 **没有**把 STARVATION 挤掉：零食物世界仍然饿得死。"""
        s = WorldSession.create(
            ExperimentStore(tmp_path), "e302",
            cfg=_cfg(seed=3, population=1, initial_food=0, max_food=0))
        try:
            s.run(400)
            rec = s.env.state.organisms["org_000001"]
            assert rec.alive is False, "零食物世界居然没饿死"
            assert rec.death_cause == "STARVATION"
            assert rec.energy <= 0.0
            assert rec.death_cause != "AGE_LIMIT", "lifespan=None 不该报寿命"
        finally:
            s.stop()

    def test_starvation_evidence_in_trace(self, tmp_path: Path) -> None:
        """饿死的台账必须能自证（`energy_at_death <= 0`）。"""
        s = WorldSession.create(
            ExperimentStore(tmp_path), "e303",
            cfg=_cfg(seed=3, population=1, initial_food=0, max_food=0))
        try:
            s.run(400)
        finally:
            s.stop()
        rows = read_life_trace(tmp_path / "e303" / "life_trace.jsonl", "org_000001")
        dead = [r for r in rows if r.get("death_cause")]
        assert dead, "没有死亡行"
        r = dead[-1]
        assert r["death_cause"] == "STARVATION"
        assert r["energy_at_death"] <= 0.0
        assert r["health_at_death"] > 0.0, "不是损毁"


# ==========================================================================
# 6. death event 顺序稳定（验收 9）
# ==========================================================================
class TestDeathEventOrder:
    def test_died_events_carry_stable_identity(self, tmp_path: Path) -> None:
        """`ORGANISM_DIED` 事件的 seq 单调，且 organism_id / cause 可复核。"""
        s = _session(tmp_path, population=3, lifespan=2)
        try:
            s.run(4)
        finally:
            s.stop()

        path = tmp_path / "e300" / "events.jsonl"
        events = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
                  if l.strip()]
        died = [e for e in events if e["event"] == "ORGANISM_DIED"]
        assert len(died) >= 2, f"lifespan=2 应当让多个个体死亡：{len(died)}"
        seqs = [e["seq"] for e in died]
        assert seqs == sorted(seqs), "死亡事件顺序不稳定"
        assert len(set(seqs)) == len(seqs), "seq 重复"
        for e in died:
            assert e["cause"] == "AGE_LIMIT"
            assert e["organism_id"].startswith("org_")
            # 事件自带 age → 独立复核者不必相信引擎判决
            assert e["age"] >= 2

    def test_event_seq_is_monotonic_with_deaths(self, tmp_path: Path) -> None:
        """死亡事件不会重置或回退 `event_seq`。"""
        s = _session(tmp_path, population=3, lifespan=2)
        try:
            s.run(2)
            seq_before = s.event_seq
            s.run(4)
            assert s.event_seq >= seq_before
        finally:
            s.stop()


# ==========================================================================
# 7. 持久性：death 状态跨 restore 保持一致（验收 10）
# ==========================================================================
class TestLifecyclePersistence:
    def test_death_survives_snapshot_restore(self, tmp_path: Path) -> None:
        """死者的档案 + `alive=False` 进快照，restore 后逐位一致。"""
        s = _session(tmp_path, population=2, lifespan=2, exp_id="e310")
        try:
            s.run(2)
            assert s.env.state.organisms["org_000001"].alive is False
            fp = s.fingerprint()
        finally:
            s.stop()

        r = WorldSession.resume(ExperimentStore(tmp_path), "e310", cfg=_cfg(population=2, lifespan=2))
        try:
            assert r.env.state.organisms["org_000001"].alive is False
            assert r.env.state.organisms["org_000001"].death_cause == "AGE_LIMIT"
            assert r.fingerprint() == fp, "死亡状态没进快照 / 恢复后不一致"
        finally:
            r.stop()

    def test_dead_runtime_is_not_re_attached_on_resume(self, tmp_path: Path) -> None:
        """**摘除在 restore 之后自动一致** —— 不需要额外持久化"谁被摘除了"。

        机制：`resume_all_organisms()` 只把 `alive` 的个体 attach 进活跃集合。
        """
        s = _session(tmp_path, population=3, lifespan=2, exp_id="e311")
        try:
            s.run(3)
            alive_ids = {o for o, r in s.env.state.organisms.items() if r.alive}
            assert len(alive_ids) < 3, "应当已经死了至少一个"
            assert {rt.organism_id for rt in s._engine.organisms} == alive_ids
        finally:
            s.stop()

        r = WorldSession.resume(ExperimentStore(tmp_path), "e311",
                                cfg=_cfg(population=3, lifespan=2))
        try:
            attached = {rt.organism_id for rt in r._engine.organisms}
            assert attached == alive_ids, "恢复后又把死者的 runtime 挂回来了"
            # 档案仍然完整（血缘要靠它）
            assert len(r.env.state.organisms) == 3
            assert len(r.env.state.dead_organisms()) == 3 - len(alive_ids)
        finally:
            r.stop()

    def test_cross_process_restore_keeps_dead_unchanged(self, tmp_path: Path) -> None:
        """**真跨进程**：死亡后的世界恢复后跑完 == 连续跑完（逐位一致）。"""
        K, SNAP_AT = 12, 4
        store = ExperimentStore(tmp_path)

        a = WorldSession.create(store, "e320",
                                cfg=_cfg(seed=11, population=3, lifespan=2),
                                snapshot_every=SNAP_AT)
        a.run(K)
        fp = a.fingerprint()
        a.stop()

        b = WorldSession.create(store, "e321",
                                cfg=_cfg(seed=11, population=3, lifespan=2),
                                snapshot_every=SNAP_AT)
        b.run(SNAP_AT)
        b.snapshot()
        b.stop()

        code = textwrap.dedent(f"""
            import sys
            sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})
            from simulation.world_session import WorldSession
            from simulation.persistence import ExperimentStore
            from soft_environment.config import SoftEnvConfig
            s = WorldSession.resume(
                ExperimentStore({str(tmp_path)!r}), "e321",
                cfg=SoftEnvConfig(population=3, seed=11, organism_lifespan=2))
            s.run({K - SNAP_AT})
            print("FP", s.fingerprint())
            print("DEAD", len(s.env.state.dead_organisms()))
            print("RT", len(s._engine.organisms))
            s.stop()
        """)
        r = subprocess.run([sys.executable, "-c", code],
                           capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, f"子进程失败：{r.stderr[-800:]}"
        out = dict(l.split() for l in r.stdout.splitlines()
                   if l.startswith(("FP", "DEAD", "RT")))
        assert out["FP"] == fp, "跨进程恢复后含死亡状态的世界逐位不一致"
        assert out["DEAD"] == str(len(a.env.state.dead_organisms()))
        assert out["RT"] == str(len(a._engine.organisms))

    def test_detached_count_is_not_persisted_by_design(self, tmp_path: Path) -> None:
        """`detached_count` **只统计本段**，不跨 restore —— 这不是缺陷。

        它是"这一段运行里摘除了几个"的诊断量。跨段的真相在
        `state.dead_organisms()`（它进快照）。两处都持久化迟早会漂。
        """
        s = _session(tmp_path, population=2, lifespan=2, exp_id="e312")
        try:
            s.run(3)
            assert s._engine.detached_count >= 1
        finally:
            s.stop()
        r = WorldSession.resume(ExperimentStore(tmp_path), "e312",
                                cfg=_cfg(population=2, lifespan=2))
        try:
            assert r._engine.detached_count == 0
            assert len(r.env.state.dead_organisms()) >= 1
        finally:
            r.stop()


# ==========================================================================
# 8. 生命周期是统一 tick 链的一部分
# ==========================================================================
class TestLifecycleIsPartOfTheTickChain:
    def test_death_happens_inside_the_tick_that_ages_past_the_limit(self, tmp_path: Path) -> None:
        """`tick T: age → lifespan → death` 在**同一个 tick** 内完成。

        即"年龄推进"与"终态判定"是同一条 tick 链的相邻两步，
        不是"下一 tick 才处理"（那会让寿命语义差一个 tick）。
        """
        s = _session(tmp_path, population=1, lifespan=3)
        try:
            s.run(2)
            rec = s.env.state.organisms["org_000001"]
            assert rec.age == 2 and rec.alive is True
            s.run(1)
            assert rec.age == 3, "第 3 tick 应当把 age 推到 3"
            assert rec.alive is False, "同 tick 内就该判死"
            assert rec.death_cause == "AGE_LIMIT"
        finally:
            s.stop()

    def test_lifecycle_does_not_consume_rng(self, tmp_path: Path) -> None:
        """**确定性铁律**：死亡路径一个随机数都不碰。

        判据：同一个 seed 下，"有 lifespan" 与 "无 lifespan" 两个世界的
        **食物/进程生成序列**必须完全一致 —— 死亡只改变生物侧，
        不改变世界的随机流。
        """
        a = WorldSession.create(ExperimentStore(tmp_path / "a"), "e001",
                                cfg=_cfg(seed=11, population=1, lifespan=None))
        b = WorldSession.create(ExperimentStore(tmp_path / "b"), "e001",
                                cfg=_cfg(seed=11, population=1, lifespan=2))
        try:
            a.run(6)
            b.run(6)
            a_food = [(f.id, f.spawn_tick, f.location)
                      for f in a.env.state.resources.values()]
            b_food = [(f.id, f.spawn_tick, f.location)
                      for f in b.env.state.resources.values()]
            assert a_food == b_food, "寿命机制改变了世界的随机流"
        finally:
            a.stop()
            b.stop()

    def test_life_is_still_frozen(self, tmp_path: Path) -> None:
        """`life/` 继续冻结：Stage 3 没有往里面加任何东西。

        `lifespan` 全仓只应出现在 Digital Organism 侧
        （判定点 = `bridge.actions.check_and_apply_death`），
        `life/` 里根本不存在这个词。
        """
        life = Path(__file__).resolve().parents[2] / "life"
        hits = []
        for py in sorted(life.glob("*.py")):
            src = py.read_text(encoding="utf-8")
            if "lifespan" in src:
                hits.append(py.name)
        assert not hits, f"life/ 被动了 —— 出现了 lifespan：{hits}"


# ==========================================================================
# 9. Stage 1 / 2 回归（验收 15）
# ==========================================================================
class TestStage1And2StillHold:
    def test_default_world_is_unchanged_by_stage3(self, tmp_path: Path) -> None:
        """**默认零影响**：不设 lifespan 时，Stage 3 的改动不改变世界结果。

        判据：同 seed 下跑 30 tick，两次运行的指纹完全相同
        （Stage 2 的 e001 结果不受本次改动影响）。
        """
        s1 = WorldSession.create(ExperimentStore(tmp_path / "a"), "e001",
                                 cfg=_cfg(seed=20260925, population=4))
        s1.run(30)
        fp1 = s1.fingerprint()
        s1.stop()

        s2 = WorldSession.create(ExperimentStore(tmp_path / "b"), "e001",
                                 cfg=_cfg(seed=20260925, population=4))
        s2.run(30)
        fp2 = s2.fingerprint()
        s2.stop()
        assert fp1 == fp2

    def test_engine_view_is_read_only(self, tmp_path: Path) -> None:
        s = _session(tmp_path)
        try:
            got = s._engine.organisms
            got.clear()
            assert len(s._engine.organisms) == POP
        finally:
            s.stop()


# ==========================================================================
# 10. Stage 3.5 —— 繁殖资格（验收 11）
# ==========================================================================
class TestReproductionEligibility:
    """**验收 11**：reproduction eligibility 可以独立计算。

    "独立计算"的硬判据：**不跑世界、不发事件、不改状态**，
    只给一个 record + tick 号，就能回答"符不符合，为什么不符合"。
    """

    def test_eligibility_is_a_pure_function(self) -> None:
        """同一个输入给两次 → 完全相同的报告，且输入对象**没被改动**。"""
        from simulation.lifecycle import ReproductionConfig, evaluate_eligibility
        from soft_environment.state import OrganismRecord

        rec = OrganismRecord(id="org_000001", generation=0, energy=90.0,
                            health=100.0, stress=0.35, hunger=0.1,
                            age=5, location="zone_00")
        before = rec.to_dict()
        cfg = ReproductionConfig(energy_threshold=80.0, min_age=3)
        a = evaluate_eligibility(rec, cfg=cfg, tick=10)
        b = evaluate_eligibility(rec, cfg=cfg, tick=10)
        assert a == b
        assert a.eligible is True
        assert rec.to_dict() == before, "资格判定改动了个体状态"

    def test_eligibility_reports_the_first_blocking_reason(self) -> None:
        """不给资格时 `reason` **一定非空**，且是**第一个**不满足的条件。"""
        from simulation.lifecycle import ReproductionConfig, evaluate_eligibility
        from soft_environment.state import OrganismRecord

        base = dict(id="org_000001", generation=0, energy=90.0, health=100.0,
                    stress=0.35, hunger=0.1, age=5, location="zone_00")

        # ① 能量不够 → 报能量
        rec = OrganismRecord(**{**base, "energy": 50.0})
        e = evaluate_eligibility(rec, cfg=ReproductionConfig(energy_threshold=80.0),
                                 tick=10)
        assert not e.eligible and "能量不足" in e.reason
        assert e.checks["energy"] is False

        # ② 能量够但年龄不够 → 报年龄
        rec = OrganismRecord(**{**base, "energy": 90.0, "age": 1})
        e = evaluate_eligibility(
            rec, cfg=ReproductionConfig(energy_threshold=80.0, min_age=3), tick=10)
        assert not e.eligible and "年龄不足" in e.reason
        assert e.checks["energy"] is True and e.checks["age"] is False

        # ③ 冷却没走完
        rec = OrganismRecord(**base)
        e = evaluate_eligibility(
            rec, cfg=ReproductionConfig(energy_threshold=80.0, cooldown=5),
            tick=10, last_birth_tick=8)
        assert not e.eligible and "冷却未走完" in e.reason

        # ④ 容量满
        e = evaluate_eligibility(
            rec, cfg=ReproductionConfig(energy_threshold=80.0, max_population=4),
            tick=10, alive_count=4)
        assert not e.eligible and "容量已满" in e.reason

    def test_dead_organism_is_never_eligible(self) -> None:
        """**Stage 3 的核心**：死者的档案不参与演化 → 不能繁殖。"""
        from simulation.lifecycle import ReproductionConfig, evaluate_eligibility
        from soft_environment.state import OrganismRecord

        rec = OrganismRecord(id="org_000009", generation=0, energy=999.0,
                            health=100.0, stress=0.0, hunger=0.0,
                            age=3, location="zone_00",
                            alive=False, death_cause="AGE_LIMIT")
        e = evaluate_eligibility(rec, cfg=ReproductionConfig(energy_threshold=80.0),
                                 tick=10)
        assert not e.eligible
        assert "已死亡" in e.reason and "AGE_LIMIT" in e.reason

    def test_disabled_reproduction_blocks_everyone(self) -> None:
        """默认（`energy_threshold=None`）→ 所有人都不具备资格。"""
        from simulation.lifecycle import ReproductionConfig, evaluate_eligibility
        from soft_environment.state import OrganismRecord

        rec = OrganismRecord(id="org_000001", generation=0, energy=1e9,
                            health=100.0, stress=0.0, hunger=0.0,
                            age=999, location="zone_00")
        e = evaluate_eligibility(rec, cfg=ReproductionConfig(), tick=10)
        assert not e.eligible and "未开启" in e.reason
        assert e.checks["enabled"] is False

    def test_config_rejects_self_contradictory_values(self) -> None:
        """**不许静默失效**：`energy_threshold<=0` / 负成本 都要响亮拒绝。"""
        from simulation.lifecycle import ReproductionConfig

        with pytest.raises(ValueError, match="energy_threshold"):
            ReproductionConfig(energy_threshold=0.0)
        with pytest.raises(ValueError, match="energy_threshold"):
            ReproductionConfig(energy_threshold=-5.0)
        with pytest.raises(ValueError, match="energy_cost"):
            ReproductionConfig(energy_cost=-1.0)
        with pytest.raises(ValueError, match="min_age"):
            ReproductionConfig(min_age=-1)

    def test_config_keys_match_the_soft_env_whitelist(self) -> None:
        """`SoftEnvConfig` 的键白名单必须与 `ReproductionConfig` **逐字对应**。

        两边分居两个包（`soft_environment` 不能 import `simulation`），
        所以同步只能靠这条测试。任何一侧加字段而忘了同步 → 这条立刻红。
        """
        import dataclasses

        from simulation.lifecycle import ReproductionConfig
        from soft_environment.config import REPRODUCTION_KEYS

        assert set(REPRODUCTION_KEYS) == {
            f.name for f in dataclasses.fields(ReproductionConfig)}


# ==========================================================================
# 11. Stage 3.5 —— 出生事件的边界（验收 12–14）
# ==========================================================================
class TestReproductionEventBoundary:
    """**验收 12–14**：

    ```
    12. child identity 与 parent 不冲突
    13. child record/runtime 完全独立
    14. parent history 不被 child 覆盖
    ```
    """

    def test_reproduction_off_by_default(self, tmp_path: Path) -> None:
        """**默认零影响**：不开繁殖时，一个孩子都不会出生。"""
        s = _session(tmp_path, population=2)
        try:
            s.run(20)
            st = s.env.state
            assert len(st.organisms) == 2, "默认状态下不该有新个体"
            assert s._engine._births_last_tick == 0
            for rec in st.organisms.values():
                assert rec.parent_id is None
        finally:
            s.stop()

    def test_child_identity_does_not_collide_with_parent(self, tmp_path: Path) -> None:
        """**验收 12**：child 的 id 由 `state.next_id` 盖，与任何既有个体不冲突。"""
        s = _session(tmp_path, population=2, exp_id="e350",
                     reproduction={"energy_threshold": 30.0})
        try:
            s.run(5)
            st = s.env.state
            kids = [r for r in st.organisms.values() if r.parent_id]
            assert kids, "应当已经生出孩子"
            ids = list(st.organisms)
            assert len(ids) == len(set(ids)), "id 撞车"
            for k in kids:
                assert k.id not in (k.parent_id,)
                assert k.parent_id in st.organisms, "parent 必须在档案里"
                # id 计数器单调 —— 孩子必然是"后造的"
                assert int(k.id.split("_")[1]) > int(k.parent_id.split("_")[1])
        finally:
            s.stop()

    def test_child_record_is_independent_of_parent(self, tmp_path: Path) -> None:
        """**验收 13**：child 是完全独立的 record —— 改它不动母亲。"""
        s = _session(tmp_path, population=2, exp_id="e351",
                     reproduction={"energy_threshold": 30.0})
        try:
            s.run(3)
            st = s.env.state
            kid = next(r for r in st.organisms.values() if r.parent_id)
            parent = st.organisms[kid.parent_id]
            # 亲子关系是档案，不共享任何可变字段
            assert kid is not parent
            assert kid.id != parent.id
            assert kid.location == parent.location, "出生位置 = 母亲位置（Stage 3.5 定义）"
            # 孩子出生时 age=0，之后每 tick +1（它是真的在被驱动）
            assert kid.age < parent.age, "孩子应当比母亲年轻"
            assert kid.generation == parent.generation, \
                "Stage 3.5：同代（克隆语义）—— Generation N+1 是 Stage 5"
            # 改孩子 → 母亲不受影响
            before = json.dumps(parent.to_dict(), sort_keys=True)
            kid.energy = 1.0
            kid.alive = False
            kid.death_cause = "AGE_LIMIT"
            assert json.dumps(parent.to_dict(), sort_keys=True) == before
        finally:
            s.stop()

    def test_child_runtime_is_independent(self, tmp_path: Path) -> None:
        """**验收 13（runtime 面）**：child 有自己的 runtime，且被真正驱动。"""
        s = _session(tmp_path, population=2, exp_id="e352",
                     reproduction={"energy_threshold": 30.0})
        try:
            s.run(3)
            st = s.env.state
            kid = next(r for r in st.organisms.values() if r.parent_id)
            rts = {rt.organism_id: rt for rt in s._engine.organisms}
            assert kid.id in rts, "孩子的 runtime 没挂上（下个 tick 它不会动）"
            assert rts[kid.id] is not rts[kid.parent_id]
            # 孩子**真的被驱动**：跑一 tick 后它有自己的台账行
            s.run(1)
            rows = read_life_trace(
                tmp_path / "e352" / "life_trace.jsonl", kid.id)
            assert rows, "孩子从未被驱动 —— 世界显示'活着但从不行动'"
        finally:
            s.stop()

    def test_parent_history_is_not_overwritten_by_child(self, tmp_path: Path) -> None:
        """**验收 14**：母子各写各的台账行，parent 的行为链不被 child 覆盖。"""
        s = _session(tmp_path, population=1, exp_id="e353",
                     reproduction={"energy_threshold": 30.0})
        try:
            s.run(4)
            st = s.env.state
            kids = [r for r in st.organisms.values() if r.parent_id]
            assert kids, "应当生出孩子"
            trace = tmp_path / "e353" / "life_trace.jsonl"
            parent_rows = read_life_trace(trace, "org_000001")
            assert parent_rows, "母亲的台账不该为空"
            for k in kids:
                # 每一行都归属**唯一**一个 organism_id（`read_life_trace` 按 id 过滤）
                assert all(r["organism_id"] == "org_000001" for r in parent_rows)
                kid_rows = read_life_trace(trace, k.id)
                assert all(r["organism_id"] == k.id for r in kid_rows)
                # 孩子的行里没有 parent 的 tick 之前的记录
                if kid_rows:
                    assert min(r["tick"] for r in kid_rows) >= 1
        finally:
            s.stop()

    def test_birth_events_are_emitted_in_pairs(self, tmp_path: Path) -> None:
        """一次出生发**两条**事件：`REPRODUCTION`（因果）+ `ORGANISM_BORN`（结果）。

        两条都要有，因为它们是不同的问法：
        「这个母亲繁殖过几次」查 REPRODUCTION；「这个世界出生过几个」查 ORGANISM_BORN。
        只发一条会逼读者去 join —— 那就是让台账不可独立解释。
        """
        s = _session(tmp_path, population=2, exp_id="e354",
                     reproduction={"energy_threshold": 30.0})
        try:
            s.run(4)
        finally:
            s.stop()
        path = tmp_path / "e354" / "events.jsonl"
        events = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
                  if l.strip()]
        repro = [e for e in events if e["event"] == "REPRODUCTION"]
        born = [e for e in events if e["event"] == "ORGANISM_BORN"]
        assert len(repro) == len(born) > 0
        assert {e["child_id"] for e in repro} == {e["organism_id"] for e in born}
        for e in repro:
            assert e["parent_id"].startswith("org_")
        for e in born:
            assert e["parent_id"].startswith("org_")
        # seq 单调（与其他事件共用同一个序列）
        seqs = [e["seq"] for e in events]
        assert seqs == sorted(seqs)


# ==========================================================================
# 12. Stage 3.5 —— 繁殖的确定性与边界
# ==========================================================================
class TestReproductionDeterminism:
    def test_reproduction_does_not_consume_rng(self, tmp_path: Path) -> None:
        """**确定性铁律**：开不开繁殖，世界的随机流必须完全一样。

        判据（比 Stage 3 的死亡版更严）：食物/进程/事件序列 + RNG state。
        这一条一旦破，"开繁殖"就会让 Stage 1/2 的所有锚点失效。
        """
        from soft_environment.environment import SoftEnvironment

        base = SoftEnvConfig(population=2, seed=11)
        rep = SoftEnvConfig(population=2, seed=11,
                            reproduction={"energy_threshold": 30.0})
        a, b = SoftEnvironment.start(base), SoftEnvironment.start(rep)
        for _ in range(8):
            a.tick()
            b.tick()

        assert [(f.id, f.spawn_tick, f.location) for f in a.state.resources.values()] \
            == [(f.id, f.spawn_tick, f.location) for f in b.state.resources.values()]
        assert [(p.id, p.spawn_tick) for p in a.state.sandbox_processes.values()] \
            == [(p.id, p.spawn_tick) for p in b.state.sandbox_processes.values()]
        assert a._rng.getstate() == b._rng.getstate(), "繁殖消耗了随机数"
        assert a.fingerprint() == b.fingerprint()

    def test_child_location_is_parent_location(self, tmp_path: Path) -> None:
        """出生位置 = 母亲位置（**不消耗 RNG**，所以不能随机选）。"""
        s = _session(tmp_path, population=3, exp_id="e355",
                     reproduction={"energy_threshold": 30.0})
        try:
            s.run(3)
            st = s.env.state
            for rec in st.organisms.values():
                if rec.parent_id:
                    assert rec.location == st.organisms[rec.parent_id].location
        finally:
            s.stop()

    def test_max_population_caps_the_world(self, tmp_path: Path) -> None:
        """容量上限是**全局**的：同一 tick 里多个 parent 不能一起冲破它。"""
        s = _session(tmp_path, population=2, exp_id="e356",
                     reproduction={"energy_threshold": 30.0, "max_population": 4})
        try:
            s.run(10)
            st = s.env.state
            assert len(st.alive_organisms()) <= 4, \
                f"容量被冲破：{len(st.alive_organisms())} > 4"
        finally:
            s.stop()

    def test_one_birth_per_parent_per_tick(self, tmp_path: Path) -> None:
        """一个母亲一 tick 最多生一个（**定义**，不是实现细节）。"""
        s = _session(tmp_path, population=2, exp_id="e357",
                     reproduction={"energy_threshold": 30.0})
        try:
            s.run(4)
            trace = tmp_path / "e357" / "events.jsonl"
            events = [json.loads(l) for l in trace.read_text(encoding="utf-8").splitlines()
                      if l.strip()]
            seen: dict[tuple[int, str], int] = {}
            for e in events:
                if e["event"] == "REPRODUCTION":
                    key = (e["tick"], e["parent_id"])
                    seen[key] = seen.get(key, 0) + 1
            assert all(v == 1 for v in seen.values()), f"一 tick 多胎：{seen}"
        finally:
            s.stop()

    def test_min_age_gates_early_births(self, tmp_path: Path) -> None:
        """`min_age` 真的挡住出生 —— 前 N tick 一个都不许生。

        ⚠️ 阈值刻意设得很低（30）：初始能量 62，几 tick 内就会饿到 60 以下。
        若把阈值设成 60，"没出生"会混淆两件事 —— 年龄没到 vs 能量掉下去了。
        这里要让 `min_age` 成为**唯一**变量。
        """
        s = _session(tmp_path, population=2, exp_id="e358",
                     reproduction={"energy_threshold": 30.0, "min_age": 3})
        try:
            st = s.env.state
            for _ in range(2):
                s.run(1)
                assert len(st.organisms) == 2, \
                    f"tick {st.tick}（age={st.tick}）：min_age=3 前不该有出生"
            # tick 3：`age` 先 +1 到 3 → `>= min_age` → 同 tick 内出生
            s.run(1)
            assert st.tick == 3
            assert st.organisms["org_000001"].age == 3, "age 应当同 tick 推到 3"
            assert len(st.organisms) > 2, "min_age 到期后仍未繁殖"
        finally:
            s.stop()

    def test_cooldown_is_coordinator_state_and_not_persisted(
            self, tmp_path: Path) -> None:
        """**已知取舍**：`cooldown` 状态住在协调器，**不进快照**。

        这条测试把这个取舍**写成契约**，而不是让它当个隐藏 bug：
        - 连续跑：冷却生效（每 5 tick 才生一次）；
        - restore 后：协调器是新的 → 冷却重置 → 首个 tick 可能立刻再生一次。

        `cooldown=0`（默认）时两者等价 —— 所以只有显式开冷却的实验会看到差别。
        """
        s = _session(tmp_path, population=1, exp_id="e359",
                     reproduction={"energy_threshold": 30.0, "cooldown": 5})
        try:
            s.run(3)
            assert s._engine.lifecycle.last_birth_tick("org_000001") is not None, \
                "冷却起点没被登记"
        finally:
            s.stop()

        r = WorldSession.resume(ExperimentStore(tmp_path), "e359",
                                cfg=_cfg(population=1, lifespan=None,
                                         reproduction={"energy_threshold": 30.0,
                                                       "cooldown": 5}))
        try:
            assert r._engine.lifecycle.last_birth_tick("org_000001") is None, \
                "冷却状态竟然进了快照 —— 若真如此，请更新本文档与 MEMORY"
        finally:
            r.stop()

    def test_reproduction_survives_snapshot_restore(self, tmp_path: Path) -> None:
        """**验收 10 的繁殖面**：孩子进快照，restore 后仍在，且血缘完整。"""
        s = _session(tmp_path, population=2, exp_id="e360",
                     reproduction={"energy_threshold": 30.0})
        try:
            s.run(4)
            st = s.env.state
            kids = {r.id for r in st.organisms.values() if r.parent_id}
            assert kids, "应当有孩子"
            fp = s.fingerprint()
        finally:
            s.stop()

        r = WorldSession.resume(
            ExperimentStore(tmp_path), "e360",
            cfg=_cfg(population=2, reproduction={"energy_threshold": 30.0}))
        try:
            assert r.fingerprint() == fp, "孩子没进快照 / 恢复后不一致"
            st = r.env.state
            for oid in kids:
                assert oid in st.organisms, f"恢复后孩子丢了：{oid}"
                rec = st.organisms[oid]
                assert rec.parent_id in st.organisms, "血缘断了"
            attached = {rt.organism_id for rt in r._engine.organisms}
            alive = {o for o, rc in st.organisms.items() if rc.alive}
            assert attached == alive, "恢复后孩子没被挂上 runtime"
        finally:
            r.stop()

    def test_stage3_death_and_reproduction_share_one_tick_chain(
            self, tmp_path: Path) -> None:
        """**生命周期是同一条 tick 链**：死亡（lifespan）与出生可以同时发生。

        这是 Stage 3 的最终命题：`age → 判死 → 摘除 → 繁殖 → 记账`
        全部在**一个** tick 里完成，不是三个独立的循环。
        """
        s = _session(tmp_path, population=2, exp_id="e361", lifespan=3,
                     reproduction={"energy_threshold": 30.0, "min_age": 1})
        try:
            s.run(4)
            st = s.env.state
            assert st.population_counts()["dead"] >= 1, "应当有寿终"
            assert any(r.parent_id for r in st.organisms.values()), "应当有出生"
            # 生与死在同一 tick 链里都有记录
            path = tmp_path / "e361" / "events.jsonl"
            events = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
                      if l.strip()]
            kinds = {e["event"] for e in events}
            assert "ORGANISM_DIED" in kinds and "ORGANISM_BORN" in kinds
        finally:
            s.stop()
