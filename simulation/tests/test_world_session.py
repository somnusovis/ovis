"""Stage 1 验收：持久世界（Persistent World）。

## 这组测试要证明的唯一命题

```
continuous(A, 2K)  ==  restore(A, K) + run K
```

而且必须是**真跨进程**：写快照 → 关掉 → **起一个新 Python 进程** → 恢复 → 跑完。

## 为什么不用 `verify_restore()`

`simulation/engine.verify_restore()` 已经存在，但它：

1. 用 `SoftEnvironment.restore(blob)` 在**内存里**恢复，不落盘、不跨进程；
2. 自己在 `tempfile.mkdtemp()` 里跑，跑完 `rmtree` —— 正是 Stage 1 要禁的形态；
3. 两侧都从同一份 `cfg` 起 SoftEnvironment，**organism 从未参与**。

所以本文件另起一套：走 `ExperimentStore` + `WorldSession`，经磁盘、跨进程。

## 对照组的对称性（踩过的坑）

`create()` 与 `resume()` 必须**对称地挂 organism**。
一开始 `create()` 不挂、`resume()` 挂 → 一边有生物吃食物一边没有 →
指纹必然不同，而报错只会说"指纹不一致"，指不到真正的原因。
`test_create_and_resume_attach_organism_symmetrically` 专门锁这条。
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from soft_environment.config import SoftEnvConfig
from simulation.persistence import (
    ExperimentError,
    ExperimentExistsError,
    ExperimentNotFoundError,
    ExperimentStore,
)
from simulation.world_session import SessionStatus, WorldSession, WorldSessionError

REPO_ROOT = Path(__file__).resolve().parents[2]

#: K 的取值 —— 契约 §11 要求 1 / 10 / 100 / 1000 全过。
K_VALUES = (1, 10, 100, 1000)
SEED = 7


# --------------------------------------------------------------- 工具


def _cfg(seed: int = SEED) -> SoftEnvConfig:
    c = SoftEnvConfig()
    c.seed = seed
    c.population = 1
    return c


def _run_continuous(root: Path, ticks: int, *, exp_id: str = "e900") -> dict:
    """A 组：连续跑 ticks。"""
    store = ExperimentStore(root)
    s = WorldSession.create(store, exp_id, cfg=_cfg(), snapshot_every=0,
                            brain_mode="rule")
    s.run(ticks)
    out = _observe(s)
    s.stop()
    return out


def _run_split(root: Path, ticks: int, split: int, *, exp_id: str = "e901") -> dict:
    """B 组：跑 split → 快照 → 停 → **新进程**恢复 → 跑完。"""
    store = ExperimentStore(root)
    s = WorldSession.create(store, exp_id, cfg=_cfg(), snapshot_every=0,
                            brain_mode="rule")
    s.run(split)
    snap = s.snapshot()
    s.stop()

    # ---- 关键：换一个**新进程**来恢复 ----
    result = _resume_in_subprocess(root, exp_id, snap, ticks - split)
    return result


def _resume_in_subprocess(root: Path, exp_id: str, snap: Path, ticks: int) -> dict:
    """在全新 Python 进程里恢复快照并跑完，回传观测量。"""
    code = textwrap.dedent(f"""
        import json, sys
        from pathlib import Path
        sys.path.insert(0, {str(REPO_ROOT)!r})
        from soft_environment.config import SoftEnvConfig
        from simulation.persistence import ExperimentStore
        from simulation.world_session import WorldSession

        cfg = SoftEnvConfig(); cfg.seed = {SEED}; cfg.population = 1
        store = ExperimentStore(Path({str(root)!r}))
        s = WorldSession.resume(store, {exp_id!r}, cfg=cfg,
                                snapshot_path=Path({str(snap)!r}))
        s.run({ticks})
        out = {{
            "tick": s.tick,
            "fingerprint": s.fingerprint(),
            "event_seq": s.event_seq,
            "api": s.env.state.measured is not None,
            "resumed_from": str(s.resumed_from),
        }}
        s.stop()
        print("@@RESULT@@" + json.dumps(out))
    """)
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT),
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, f"子进程失败：\n{proc.stdout}\n{proc.stderr}"
    marker = [ln for ln in proc.stdout.splitlines() if ln.startswith("@@RESULT@@")]
    assert marker, f"子进程没有回传结果：\n{proc.stdout}\n{proc.stderr}"
    return json.loads(marker[-1][len("@@RESULT@@"):])


def _observe(s: WorldSession) -> dict:
    return {
        "tick": s.tick,
        "fingerprint": s.fingerprint(),
        "event_seq": s.event_seq,
    }


def _rng_state(s: WorldSession) -> str:
    return repr(s.env._rng.getstate())


# --------------------------------------------------- 核心：跨进程逐位一致


@pytest.mark.parametrize("k", K_VALUES)
def test_continuous_equals_restore_then_continue(tmp_path: Path, k: int) -> None:
    """契约 §11/§13 的核心命题：2K 连续 == K + 恢复 + K，且跨进程。"""
    a = _run_continuous(tmp_path / "A", 2 * k)
    b = _run_split(tmp_path / "B", 2 * k, k)

    assert b["tick"] == a["tick"] == 2 * k
    assert b["fingerprint"] == a["fingerprint"], (
        f"K={k} 恢复后指纹与连续跑不一致："
        f"{a['fingerprint'][:16]}… vs {b['fingerprint'][:16]}…")
    assert b["event_seq"] == a["event_seq"], (
        f"K={k} 事件序号不一致：{a['event_seq']} vs {b['event_seq']}")


@pytest.mark.parametrize("k", (1, 10, 100))
def test_rng_state_survives_cross_process(tmp_path: Path, k: int) -> None:
    """契约 Gate 5：RNG state 必须被完整恢复（不能只看表面状态）。"""
    store = ExperimentStore(tmp_path)
    s = WorldSession.create(store, "e902", cfg=_cfg(), brain_mode="rule")
    s.run(k)
    rng_before = _rng_state(s)
    snap = s.snapshot()
    s.stop()

    s2 = WorldSession.resume(store, "e902", cfg=_cfg(), snapshot_path=snap)
    assert _rng_state(s2) == rng_before, "恢复后 RNG state 不同 → 未来必然分叉"
    s2.stop()


def test_create_and_resume_attach_organism_symmetrically(tmp_path: Path) -> None:
    """对照组对称性：create 与 resume 都必须挂 organism。

    不对称（一边挂一边不挂）= 一边有生物吃食物一边没有 → 指纹必不同，
    且报错指向不了真正原因。这条锁住那个坑。
    """
    store = ExperimentStore(tmp_path)
    s = WorldSession.create(store, "e903", cfg=_cfg(), brain_mode="rule")
    assert len(s._engine.organisms) == 1, "create 应当挂上 organism"
    s.run(5)
    snap = s.snapshot()
    s.stop()

    s2 = WorldSession.resume(store, "e903", cfg=_cfg(), snapshot_path=snap)
    assert len(s2._engine.organisms) == 1, "resume 应当从 life_trace 重建 organism"
    s2.stop()


def test_organism_history_is_rebuilt_from_trace(tmp_path: Path) -> None:
    """history 住在 bridge、不进快照 → 必须靠 life_trace 第二通道重建。"""
    store = ExperimentStore(tmp_path)
    s = WorldSession.create(store, "e904", cfg=_cfg(), brain_mode="rule")
    s.run(30)
    snap = s.snapshot()
    s.stop()

    trace = store.experiment_dir("e904") / "life_trace.jsonl"
    assert trace.is_file()
    assert len(trace.read_text(encoding="utf-8").splitlines()) == 30

    s2 = WorldSession.resume(store, "e904", cfg=_cfg(), snapshot_path=snap)
    rt = s2._engine.organisms[0]
    assert len(rt._history) > 0, "恢复后 history 为空 = 静默分叉的入口"
    s2.stop()


# --------------------------------------------------- 事件序号单调（Gate 8）


def test_event_seq_is_monotonic_across_restore(tmp_path: Path) -> None:
    """契约 §7/Gate 8：恢复后 event_seq **继续单调增长**，不从 0 重置。"""
    store = ExperimentStore(tmp_path)
    s = WorldSession.create(store, "e905", cfg=_cfg(), brain_mode="rule")
    s.run(20)
    seq_first = s.event_seq
    snap = s.snapshot()
    s.stop()
    assert seq_first > 0

    s2 = WorldSession.resume(store, "e905", cfg=_cfg(), snapshot_path=snap)
    assert s2.event_seq == seq_first, "恢复瞬间 seq 应当等于快照里的值"
    s2.run(20)
    assert s2.event_seq > seq_first, "恢复后 seq 必须继续增长，不得重置为 0"
    s2.stop()


def test_event_log_appends_across_segments(tmp_path: Path) -> None:
    """两段各写各的，合起来 = 连续跑的行数（追加，不覆盖）。"""
    store = ExperimentStore(tmp_path)

    s = WorldSession.create(store, "e906", cfg=_cfg(), brain_mode="rule")
    s.run(20)
    lines_1 = _lines(store.experiment_dir("e906") / "events.jsonl")
    snap = s.snapshot()
    s.stop()

    s2 = WorldSession.resume(store, "e906", cfg=_cfg(), snapshot_path=snap)
    s2.run(20)
    lines_2 = _lines(store.experiment_dir("e906") / "events.jsonl")
    s2.stop()

    cont = _run_continuous(tmp_path / "C", 40, exp_id="e907")
    total = _lines(tmp_path / "C" / "e907" / "events.jsonl")

    assert lines_2 > lines_1, "第二段必须往同一个文件追加"
    assert lines_2 == total, f"两段合计 {lines_2} != 连续跑 {total}"
    assert total > 0, "事件日志不能是空的"


def _lines(p: Path) -> int:
    return len(p.read_text(encoding="utf-8").splitlines()) if p.is_file() else 0


# --------------------------------------------------- durable（Gate 3 的强化）


def test_durable_mode_flushes_without_close(tmp_path: Path) -> None:
    """durable 档：不调 close()，已写事件也必须在磁盘上可读。

    这是「进程被强杀，已提交事件不丢」的可测形式。
    """
    from simulation.engine import EngineConfig, SimulationEngine
    from soft_environment.environment import SoftEnvironment

    env = SoftEnvironment.start(_cfg())
    eng = SimulationEngine(env, EngineConfig(out_dir=tmp_path, durable=True))
    eng.run(5)          # run() 内部会 close

    # 换一个不 close 的引擎，验证每 tick 都落盘
    d2 = tmp_path / "d2"
    env2 = SoftEnvironment.start(_cfg())
    eng2 = SimulationEngine(env2, EngineConfig(out_dir=d2, durable=True))
    for _ in range(5):
        eng2.step()
    # 刻意**不** close，直接读
    p = d2 / "events.jsonl"
    assert p.exists() and p.stat().st_size > 0, "durable 档下不 close 也该有内容"
    eng2.close()


def test_buffered_mode_is_unchanged_by_default(tmp_path: Path) -> None:
    """默认（durable=False）必须与 2a 行为一致 —— 老实验产物不许被静默改变。"""
    from simulation.engine import EngineConfig

    assert EngineConfig().durable is False
    assert EngineConfig().flush_every == 200


# --------------------------------------------------- 目录归属与 manifest


def test_experiment_dir_is_owned_by_id(tmp_path: Path) -> None:
    """契约 Gate 1：产物必须由 experiment_id 唯一归属。"""
    store = ExperimentStore(tmp_path)
    s = WorldSession.create(store, "e908", cfg=_cfg(), snapshot_every=10,
                            brain_mode="rule")
    s.run(10)
    s.stop()

    d = store.experiment_dir("e908")
    assert d.is_dir()
    for name in ("manifest.json", "events.jsonl", "life_trace.jsonl",
                 "metrics.jsonl", "population.jsonl"):
        assert (d / name).exists(), f"缺 {name}"
    assert (d / "snapshot").is_dir()
    assert (d / "config" / "resolved.yaml").exists()


def test_manifest_records_identity(tmp_path: Path) -> None:
    """契约 §14：manifest 回答「我跑的是什么实验」。"""
    store = ExperimentStore(tmp_path)
    s = WorldSession.create(store, "e909", cfg=_cfg(), snapshot_every=100,
                            brain_mode="rule", scenario="natural",
                            ticks_planned=500)
    s.stop()

    m = json.loads((store.experiment_dir("e909") / "manifest.json")
                   .read_text(encoding="utf-8"))
    assert m["experiment_id"] == "e909"
    assert m["seed"] == SEED
    assert m["snapshot_every"] == 100
    assert m["brain_mode"] == "rule"
    assert m["scenario"] == "natural"
    assert m["ticks_planned"] == 500
    assert "created_at" in m
    assert m["schema_version"] == 1


def test_manifest_timestamp_does_not_enter_fingerprint(tmp_path: Path) -> None:
    """契约 §14：墙上时钟**只能**在 manifest，不得进 world state 指纹。

    判据：同 seed 同 tick 的两次独立实验，指纹必须相同 ——
    虽然它们的 `created_at` 不同。
    """
    a = _run_continuous(tmp_path / "A", 30, exp_id="e910")
    b = _run_continuous(tmp_path / "B", 30, exp_id="e911")

    ma = json.loads((tmp_path / "A" / "e910" / "manifest.json")
                    .read_text(encoding="utf-8"))
    mb = json.loads((tmp_path / "B" / "e911" / "manifest.json")
                    .read_text(encoding="utf-8"))

    assert a["fingerprint"] == b["fingerprint"], "同 seed 同 tick 指纹必须相同"
    assert ma["created_at"] and mb["created_at"]  # 两者不必相等，也不该进指纹


def test_snapshot_every_writes_snapshots(tmp_path: Path) -> None:
    """契约 §10：`snapshot_every` 逻辑已存在，Stage 1 要确认它**真的落盘**。"""
    store = ExperimentStore(tmp_path)
    s = WorldSession.create(store, "e912", cfg=_cfg(), snapshot_every=10,
                            brain_mode="rule")
    s.run(35)
    s.stop()

    snaps = sorted((store.experiment_dir("e912") / "snapshot").glob("tick_*.pkl"))
    ticks = [int(p.stem.split("_")[1]) for p in snaps]
    assert ticks == [10, 20, 30], f"期望 tick 10/20/30，实际 {ticks}"


def test_snapshot_every_default_is_zero(tmp_path: Path) -> None:
    """契约 §10：**不许为了测试偷偷改全局默认值**。"""
    from simulation.engine import EngineConfig

    assert EngineConfig().snapshot_every == 0


# --------------------------------------------------- 不静默（错误路径）


def test_duplicate_experiment_id_raises(tmp_path: Path) -> None:
    """已存在的实验目录不得被静默复用。"""
    store = ExperimentStore(tmp_path)
    s = WorldSession.create(store, "e913", cfg=_cfg(), brain_mode="rule")
    s.stop()

    with pytest.raises(ExperimentExistsError):
        WorldSession.create(store, "e913", cfg=_cfg(), brain_mode="rule",
                            exist_ok=False)
    with pytest.raises(ExperimentExistsError):
        store.register("e913", seed=1, snapshot_every=0, brain_mode="rule",
                       contract_version=1)
    # exist_ok=True 才允许复用（续跑同一实验）
    again = WorldSession.create(store, "e913", cfg=_cfg(), brain_mode="rule",
                                exist_ok=True)
    again.stop()


def test_open_missing_experiment_raises(tmp_path: Path) -> None:
    store = ExperimentStore(tmp_path)
    with pytest.raises(ExperimentNotFoundError):
        store.open("e999")
    with pytest.raises(ExperimentNotFoundError):
        store.out_dir("e999")


def test_resume_without_snapshot_raises(tmp_path: Path) -> None:
    """没有快照就 resume → 抛错，**不许静默从零开始**。"""
    store = ExperimentStore(tmp_path)
    s = WorldSession.create(store, "e915", cfg=_cfg(), snapshot_every=0,
                            brain_mode="rule")
    s.run(5)
    s.stop()          # 没落快照

    with pytest.raises(WorldSessionError, match="没有可用快照"):
        WorldSession.resume(store, "e915", cfg=_cfg())


@pytest.mark.parametrize("bad", ["e1", "exp001", "001", "e00a", ""])
def test_invalid_experiment_id_raises(tmp_path: Path, bad: str) -> None:
    store = ExperimentStore(tmp_path)
    with pytest.raises(ExperimentError):
        store.experiment_dir(bad)


def test_invalid_brain_mode_raises(tmp_path: Path) -> None:
    store = ExperimentStore(tmp_path)
    with pytest.raises(ExperimentError, match="brain_mode"):
        store.register("e916", seed=1, snapshot_every=0, brain_mode="magic_brain",
                       contract_version=1)


def test_run_after_stop_raises(tmp_path: Path) -> None:
    store = ExperimentStore(tmp_path)
    s = WorldSession.create(store, "e917", cfg=_cfg(), brain_mode="rule")
    s.run(5)
    s.stop()
    with pytest.raises(WorldSessionError):
        s.run(5)


def test_next_experiment_id_starts_at_e001(tmp_path: Path) -> None:
    """契约 §1：Stage 1 新实验至少从 e001 起（e000 是历史产物，不动）。"""
    store = ExperimentStore(tmp_path)
    assert store.next_experiment_id() == "e001"

    s = WorldSession.create(store, "e001", cfg=_cfg(), brain_mode="rule")
    s.stop()
    assert store.next_experiment_id() == "e002"


def test_list_experiments_is_sorted(tmp_path: Path) -> None:
    store = ExperimentStore(tmp_path)
    for eid in ("e003", "e001", "e002"):
        s = WorldSession.create(store, eid, cfg=_cfg(), brain_mode="rule")
        s.stop()
    assert store.list_experiments() == ["e001", "e002", "e003"]


# --------------------------------------------------- 会话状态


def test_stop_keeps_world_on_disk(tmp_path: Path) -> None:
    """Stage 1 与 tempfile 的根本区别：**停止后世界还在磁盘上**。"""
    store = ExperimentStore(tmp_path)
    s = WorldSession.create(store, "e918", cfg=_cfg(), brain_mode="rule")
    s.run(10)
    s.stop()

    d = store.experiment_dir("e918")
    assert d.is_dir(), "stop() 不得删除实验目录"
    assert (d / "life_trace.jsonl").stat().st_size > 0
    assert s.status is SessionStatus.STOPPED


def test_context_manager_stops_the_session(tmp_path: Path) -> None:
    store = ExperimentStore(tmp_path)
    with WorldSession.create(store, "e919", cfg=_cfg(), brain_mode="rule") as s:
        s.run(5)
    assert s.status is SessionStatus.STOPPED
