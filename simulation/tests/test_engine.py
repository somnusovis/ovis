"""simulation 层单测：引擎台账、快照存储、确定性恢复、CLI 端到端。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from simulation.cli import _parse_splits
from simulation.engine import EngineConfig, SimulationEngine, verify_restore
from simulation.snapshot import SnapshotStore, snapshot_bytes
from soft_environment.config import SoftEnvConfig
from soft_environment.environment import SoftEnvironment

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def cfg(**kw) -> SoftEnvConfig:
    base = dict(seed=3, population=2, initial_food=6, initial_processes=3)
    base.update(kw)
    return SoftEnvConfig(**base)


# --------------------------------------------------------------------------
# 引擎台账
# --------------------------------------------------------------------------
def test_engine_writes_all_files(tmp_path: Path) -> None:
    env = SoftEnvironment.start(cfg())
    with SimulationEngine(env, EngineConfig(out_dir=tmp_path)) as eng:
        eng.run(200)
    for name in ("events", "population", "metrics", "life_trace"):
        p = tmp_path / f"{name}.jsonl"
        assert p.exists(), f"缺少 {name}.jsonl"
        assert p.stat().st_size > 0


def test_population_and_metrics_have_one_line_per_tick(tmp_path: Path) -> None:
    env = SoftEnvironment.start(cfg())
    with SimulationEngine(env, EngineConfig(out_dir=tmp_path)) as eng:
        eng.run(150)
    for name in ("population", "metrics"):
        lines = (tmp_path / f"{name}.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 150


def test_life_trace_has_one_line_per_organism_per_tick(tmp_path: Path) -> None:
    env = SoftEnvironment.start(cfg(population=3))
    with SimulationEngine(env, EngineConfig(out_dir=tmp_path)) as eng:
        eng.run(50)
    lines = (tmp_path / "life_trace.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 50 * 3
    rec = json.loads(lines[0])
    assert set(rec) >= {"tick", "organism_id", "generation", "energy", "hunger"}


def test_metrics_contains_c6_triple(tmp_path: Path) -> None:
    """计划 §3 C6 要求生物看到的是三个抽象量，不是 free -m。"""
    env = SoftEnvironment.start(cfg())
    with SimulationEngine(env, EngineConfig(out_dir=tmp_path)) as eng:
        eng.run(20)
    rec = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
    for k in ("environment_pressure", "resource_scarcity", "compute_availability"):
        assert k in rec, f"metrics 缺少 C6 抽象量: {k}"


def test_events_written_without_duplicates(tmp_path: Path) -> None:
    env = SoftEnvironment.start(cfg())
    with SimulationEngine(env, EngineConfig(out_dir=tmp_path)) as eng:
        eng.run(400)
    lines = (tmp_path / "events.jsonl").read_text(encoding="utf-8").strip().splitlines()
    events = [json.loads(x) for x in lines]
    # 每条事件 (tick, event, 关键 id) 组合不应重复记录
    seen = [(e["tick"], e["event"], e.get("food_id") or e.get("process_id")) for e in events]
    assert len(seen) == len(set(seen)), "事件被重复写入了"


def test_no_logs_mode_writes_nothing(tmp_path: Path) -> None:
    env = SoftEnvironment.start(cfg())
    with SimulationEngine(env, EngineConfig(
            out_dir=tmp_path, write_events=False, write_population=False,
            write_metrics=False, write_trajectory=False)) as eng:
        eng.run(50)
    assert not (tmp_path / "events.jsonl").exists()


def test_file_stats(tmp_path: Path) -> None:
    env = SoftEnvironment.start(cfg())
    with SimulationEngine(env, EngineConfig(out_dir=tmp_path)) as eng:
        eng.run(100)
        fs = eng.file_stats()
    assert fs["metrics"]["lines"] == 100
    assert fs["metrics"]["bytes"] > 0


# --------------------------------------------------------------------------
# 快照存储
# --------------------------------------------------------------------------
def test_snapshot_save_and_load(tmp_path: Path) -> None:
    env = SoftEnvironment.start(cfg())
    env.run(120)
    store = SnapshotStore(tmp_path)
    p = store.save(env)
    assert p.exists()
    restored = store.load(p)
    assert restored.fingerprint() == env.fingerprint()


def test_snapshot_prune_respects_max(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path, max_snapshots=3)
    env = SoftEnvironment.start(cfg())
    for i in range(1, 8):
        env.run(10)
        store.save(env, tick=i * 10)
    assert len(store.list()) == 3
    # 保留的必须是最新的三个
    ticks = [int(p.stem.split("_")[1]) for p in store.list()]
    assert ticks == [50, 60, 70]


def test_snapshot_store_stats(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path)
    env = SoftEnvironment.start(cfg())
    env.run(50)
    store.save(env)
    s = store.stats()
    assert s["count"] == 1
    assert s["avg_bytes"] == snapshot_bytes(env)


def test_engine_snapshots_on_interval(tmp_path: Path) -> None:
    env = SoftEnvironment.start(cfg())
    with SimulationEngine(env, EngineConfig(
            out_dir=tmp_path, snapshot_every=50, max_snapshots=20)) as eng:
        eng.run(200)
    ticks = [int(p.stem.split("_")[1]) for p in eng.snapshots.list()]
    assert ticks == [50, 100, 150, 200]


# --------------------------------------------------------------------------
# 确定性恢复
# --------------------------------------------------------------------------
def test_verify_restore_matches() -> None:
    r = verify_restore(cfg(seed=11), ticks=300)
    assert r["match"] is True
    assert r["snapshot_bytes"] > 0


def test_restore_continues_without_restarting_tick(tmp_path: Path) -> None:
    env = SoftEnvironment.start(cfg())
    env.run(100)
    store = SnapshotStore(tmp_path)
    p = store.save(env)
    restored = store.load(p)
    assert restored.state.tick == 100
    restored.run(50)
    assert restored.state.tick == 150


def test_restore_determinism_holds_with_population(tmp_path: Path) -> None:
    for pop in (1, 4, 16):
        r = verify_restore(cfg(seed=pop, population=pop), ticks=200)
        assert r["match"] is True, f"population={pop} 时确定性被破坏"


# --------------------------------------------------------------------------
# CLI 端到端
# --------------------------------------------------------------------------
def _cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "simulation.cli", *args],
        capture_output=True, text=True, encoding="utf-8", cwd=str(PROJECT_ROOT),
    )


def test_cli_run_acceptance_command(tmp_path: Path) -> None:
    """Phase 2a 的验收命令：`run --population 1 --ticks 1000`。"""
    out = tmp_path / "e2a"
    r = _cli("run", "--population", "1", "--ticks", "1000",
             "--out", str(out), "--snapshot-every", "500")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "完成 1000 tick" in r.stdout
    assert (out / "events.jsonl").exists()
    assert (out / "metrics.jsonl").exists()
    assert (out / "life_trace.jsonl").exists()
    assert len(list((out / "snapshot").glob("*.pkl"))) == 2


def test_cli_verify_reports_match(tmp_path: Path) -> None:
    r = _cli("verify", "--ticks", "500", "--population", "2")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "MATCH" in r.stdout


def test_cli_inspect_reads_snapshot(tmp_path: Path) -> None:
    out = tmp_path / "e2a"
    _cli("run", "--population", "1", "--ticks", "200",
         "--out", str(out), "--snapshot-every", "100")
    r = _cli("inspect", "--out", str(out))
    assert r.returncode == 0, r.stderr[-2000:]
    assert '"tick"' in r.stdout


def test_cli_verify_refuses_governor_mode() -> None:
    """governor 模式**未接线**（历史遗留），必须拒绝做确定性验证。

    ⚠️ 拒绝的理由在 Phase 4-A 更新过。原注释写的是"读真机读数，天然不可复现"，
    但真正的问题更严重：`resources.pressure_multiplier` 会用 `pressure.cpu`
    **闸住生成率**，所以任何"实时、未记录"的读数都会让世界行为随开发机负载波动。
    可复现的真读数路径是 `--measured record/replay --pressure measured`。
    """
    r = _cli("verify", "--ticks", "50", "--pressure", "governor")
    assert r.returncode == 2
    assert "simulated" in r.stderr


def test_cli_run_refuses_governor_mode_too() -> None:
    """run 也必须拒绝 —— 否则会跑出一个"看起来读了真机、其实等于 simulated"的世界。"""
    r = _cli("run", "--ticks", "10", "--pressure", "governor")
    assert r.returncode == 2
    assert "measured" in r.stderr


def test_cli_rejects_measured_pressure_without_a_source() -> None:
    """配置层的交叉校验必须真的生效（`__post_init__` 不能被构造顺序绕过）。"""
    r = _cli("run", "--ticks", "10", "--pressure", "measured")
    assert r.returncode != 0
    assert "measured_source" in (r.stderr + r.stdout)


def test_cli_verify_accepts_measured_pressure() -> None:
    """measured 模式是确定性的（读数录进快照、可回放），所以必须能验证。

    这里跑 record：A 段采样的读数就是 B 段要回放的那一份 ——
    顺带证明"录下来的读数能无损重放"。
    """
    r = _cli("verify", "--ticks", "300", "--population", "0",
             "--pressure", "measured", "--measured", "record",
             "--measured-cpu-interval", "0")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "MATCH" in r.stdout


def test_cli_caps_are_honored(tmp_path: Path) -> None:
    out = tmp_path / "capped"
    r = _cli("run", "--population", "1", "--ticks", "800",
             "--max-food", "12", "--max-processes", "5",
             "--initial-food", "40", "--initial-processes", "40",
             "--out", str(out))
    assert r.returncode == 0, r.stderr[-2000:]
    lines = (out / "population.jsonl").read_text(encoding="utf-8").strip().splitlines()
    for line in lines:
        rec = json.loads(line)
        assert rec["food_alive"] <= 12
        assert rec["process_alive"] <= 5


# ---------------- --splits 解析 ----------------
def test_parse_splits_default_is_midpoint() -> None:
    assert _parse_splits("", 1000) == [500]
    assert _parse_splits("  ", 7) == [3]


def test_parse_splits_zero_means_auto() -> None:
    assert _parse_splits("0", 1000) == [500]


def test_parse_splits_list_dedupes_and_keeps_order() -> None:
    assert _parse_splits("1,37,100,37,999", 1000) == [1, 37, 100, 999]


def test_parse_splits_rejects_out_of_range() -> None:
    with pytest.raises(SystemExit):
        _parse_splits("0,1000", 1000)      # 上界必须是 ticks-1
    with pytest.raises(SystemExit):
        _parse_splits("-5", 1000)


def test_cli_verify_multi_split_all_match() -> None:
    """验收口径：多 split 点全绿才算确定性成立。"""
    r = _cli("verify", "--ticks", "400", "--population", "2",
             "--splits", "1,50,199,399")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "4 个 split 点全部逐位一致" in r.stdout
    assert r.stdout.count("✅") == 5          # 4 行 + 结论行


def test_cli_verify_multi_split_reports_each_fingerprint_identical() -> None:
    r = _cli("verify", "--ticks", "300", "--splits", "1,150,299")
    assert r.returncode == 0, r.stderr[-2000:]
    fps = {
        line.split("fingerprint")[1].split()[0]
        for line in r.stdout.splitlines()
        if "fingerprint" in line and "split=" in line
    }
    assert len(fps) == 1, f"不同 split 点 fingerprint 不一致：{fps}"


def test_cli_same_seed_same_fingerprint(tmp_path: Path) -> None:
    a = _cli("run", "--population", "1", "--ticks", "300", "--seed", "77",
             "--out", str(tmp_path / "a"), "--no-logs")
    b = _cli("run", "--population", "1", "--ticks", "300", "--seed", "77",
             "--out", str(tmp_path / "b"), "--no-logs")
    fa = [l for l in a.stdout.splitlines() if "fingerprint" in l]
    fb = [l for l in b.stdout.splitlines() if "fingerprint" in l]
    assert fa and fb and fa[0] == fb[0]
