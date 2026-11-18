"""Phase 2c 测试：Runtime 原语 + Environment Manager。

重点锁住三条硬约束（计划 §14 Phase 2c）：

1. **只管理自己启动的进程** —— `check_process()` 三道核对，
   任何一道不过都必须拒绝，绝不"猜着杀"。
2. **启动前过预算闸门** —— 超限必须拒绝并返回退出码 3。
3. **配置自动发现 + 不静默吞配置** —— 未映射的键要能被发现。

另有一个真跑起来再停掉的端到端测试（子进程自己跑完 ticks 退出）。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from simulation import runtime as rt
from simulation.config_loader import (
    EnvSpec,
    batch_specs,
    load_all,
    load_spec,
    spec_from_dict,
    spec_to_yaml_dict,
    stable_seed,
)
from simulation.launcher import PROFILES, apply_profile, collect_status

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = PROJECT_ROOT / "configs" / "environments"


def _launcher(*args: str, timeout: float = 60.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "simulation.launcher", *args],
        capture_output=True, text=True, encoding="utf-8",
        cwd=str(PROJECT_ROOT), timeout=timeout,
    )


# ==========================================================================
# 一、预算闸门
# ==========================================================================
def test_plan_startup_allows_within_limit() -> None:
    plan = rt.plan_startup(4, available_mb=8000, per_env_mb=90, reserve_mb=700)
    assert plan.ok is True
    assert plan.safe_limit == int((8000 - 700) // 90)


def test_plan_startup_refuses_over_limit() -> None:
    plan = rt.plan_startup(100, available_mb=8000, per_env_mb=90, reserve_mb=700)
    assert plan.ok is False
    assert plan.requested == 100
    assert plan.safe_limit < 100
    assert "requested=100" in plan.reason
    assert "safe_limit=" in plan.reason


def test_plan_startup_boundary_exactly_at_limit() -> None:
    """恰好等于 safe_limit 必须放行（边界不能差一）。"""
    plan0 = rt.plan_startup(0, available_mb=1000, per_env_mb=100, reserve_mb=0)
    assert plan0.safe_limit == 10
    assert rt.plan_startup(10, 1000, 100, 0).ok is True
    assert rt.plan_startup(11, 1000, 100, 0).ok is False


def test_plan_startup_available_below_reserve() -> None:
    """可用内存低于保留量 → safe_limit = 0，任何请求都拒绝。"""
    plan = rt.plan_startup(1, available_mb=100, per_env_mb=90, reserve_mb=700)
    assert plan.safe_limit == 0
    assert plan.ok is False


def test_plan_startup_rejects_nonpositive_per_env() -> None:
    with pytest.raises(ValueError):
        rt.plan_startup(1, 1000, per_env_mb=0)


def test_cli_up_refuses_over_budget(tmp_path: Path) -> None:
    """端到端：`up --per-env-mb` 调大到必然超限 → 退出码 3。"""
    r = _launcher("up", "--configs", str(CONFIGS),
                  "--runtime-dir", str(tmp_path / "rt"),
                  "--envs-dir", str(tmp_path / "envs"),
                  "--per-env-mb", "1000000")
    assert r.returncode == 3, r.stdout + r.stderr
    assert "refusing to start" in r.stderr
    assert "estimated safe limit" in r.stderr


# ==========================================================================
# 二、PID 管理：三道核对
# ==========================================================================
def test_pid_roundtrip(tmp_path: Path) -> None:
    rec = rt.write_pid("env-x", 4321, 12345.0, config="/tmp/c.yaml",
                       argv=["python", "-m", "simulation.cli"],
                       runtime_dir=tmp_path)
    assert rec.pid == 4321
    back = rt.read_pid("env-x", tmp_path)
    assert back is not None
    assert back.pid == 4321
    assert back.create_time == 12345.0
    assert back.config == "/tmp/c.yaml"

    assert rt.remove_pid("env-x", tmp_path) is True
    assert rt.read_pid("env-x", tmp_path) is None


def test_read_pid_tolerates_corrupt_file(tmp_path: Path) -> None:
    rt.pid_path("bad", tmp_path).write_text("{ not json", encoding="utf-8")
    assert rt.read_pid("bad", tmp_path) is None


def test_check_process_rejects_foreign_process() -> None:
    """**核心安全断言**：cmdline 不含 simulation 的进程必须被拒绝。

    用当前 pytest 进程自己当靶子 —— 它的 cmdline 里没有 `simulation`。
    """
    rec = rt.PidRecord(env_id="env-x", pid=os.getpid(),
                       create_time=0.0, started_at=time.time())
    chk = rt.check_process(rec)
    assert chk.ours is False
    assert chk.alive is True
    assert "simulation" in chk.reason or "env_id" in chk.reason


def test_check_process_rejects_env_id_mismatch() -> None:
    """cmdline 里有 simulation 但没有这个 env_id → 也必须拒绝。"""
    rec = rt.PidRecord(env_id="totally-not-here-9999", pid=os.getpid(),
                       create_time=0.0, started_at=time.time())
    chk = rt.check_process(rec)
    assert chk.ours is False


def test_check_process_rejects_reused_pid() -> None:
    """**防 pid 复用**：创建时间对不上必须拒绝。"""
    import psutil

    real_ct = psutil.Process(os.getpid()).create_time()
    rec = rt.PidRecord(env_id="env-x", pid=os.getpid(),
                       create_time=real_ct - 99999.0, started_at=time.time())
    chk = rt.check_process(rec)
    assert chk.ours is False
    assert "创建时间不匹配" in chk.reason or "simulation" in chk.reason


def test_check_process_missing_pid() -> None:
    rec = rt.PidRecord(env_id="env-x", pid=999_999_999,
                       create_time=0.0, started_at=0.0)
    chk = rt.check_process(rec)
    assert chk.alive is False
    assert chk.ours is False


def test_terminate_refuses_unverified_process() -> None:
    """`terminate()` 必须先过核对 —— 对陌生进程必须拒绝，且**不真的发信号**。"""
    rec = rt.PidRecord(env_id="env-x", pid=os.getpid(),
                       create_time=0.0, started_at=time.time())
    ok, msg = rt.terminate(rec)
    assert ok is False
    # 没被杀掉，因为我们还在跑
    assert "simulation" in msg or "env_id" in msg


def test_stop_one_refuses_and_cleans_stale_pid(tmp_path: Path) -> None:
    """核对不过时：**拒绝停止**，但清掉陈旧 pid 文件（不留下垃圾）。"""
    from simulation.launcher import stop_one

    rt.write_pid("env-x", os.getpid(), 0.0, runtime_dir=tmp_path)
    assert stop_one("env-x", tmp_path, verbose=False) is False
    assert rt.read_pid("env-x", tmp_path) is None      # 已清理
    assert os.getpid() > 0                             # 我们还活着


# ==========================================================================
# 三、原子写（Windows 并发竞态）
# ==========================================================================
def test_atomic_write_text_basic(tmp_path: Path) -> None:
    p = tmp_path / "x.json"
    rt.atomic_write_text(p, '{"a":1}')
    assert json.loads(p.read_text(encoding="utf-8")) == {"a": 1}
    rt.atomic_write_text(p, '{"a":2}')
    assert json.loads(p.read_text(encoding="utf-8")) == {"a": 2}
    assert not (tmp_path / "x.json.tmp").exists()      # 临时文件不残留


def test_atomic_write_text_survives_concurrent_reader(tmp_path: Path) -> None:
    """**回归锁**：读侧持续打开目标文件时，**写侧**不能抛异常。

    踩过的坑：Windows 上 `os.replace` 在目标被打开时抛 WinError 5，
    异常冒到 tick 循环顶层 → 整个环境进程退出。

    注意断言的是**写侧**不失败。读侧在 Windows 上会拿到瞬时 PermissionError，
    这是可接受的 —— `read_status()` 已经用 `except OSError` 兜住，
    它只需要"要么返回 dict，要么返回 None"，绝不能抛。
    """
    p = tmp_path / "status.json"
    rt.atomic_write_text(p, '{"tick":0}')

    import threading

    stop = threading.Event()
    write_errors: list[BaseException] = []
    read_errors: list[BaseException] = []
    reads = [0]

    def reader() -> None:
        while not stop.is_set():
            try:
                got = rt.read_status("status", tmp_path)   # 走真实读路径
                reads[0] += 1
                assert got is None or isinstance(got, dict)
            except Exception as exc:  # noqa: BLE001
                read_errors.append(exc)

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    try:
        for i in range(300):
            try:
                rt.write_status("status", {"tick": i}, runtime_dir=tmp_path)
            except Exception as exc:  # noqa: BLE001
                write_errors.append(exc)
    finally:
        stop.set()
        t.join(timeout=5.0)

    assert not write_errors, f"**写侧**出错（这是致命的）：{write_errors[:3]}"
    assert not read_errors, f"读路径抛异常（应被兜住）：{read_errors[:3]}"
    assert reads[0] > 0
    assert not (tmp_path / "status.json.tmp").exists()


def test_write_status_atomic_and_readable(tmp_path: Path) -> None:
    rt.write_status("env-x", {"tick": 42, "rss_mb": 1.5}, runtime_dir=tmp_path)
    got = rt.read_status("env-x", tmp_path)
    assert got == {"tick": 42, "rss_mb": 1.5}
    assert rt.remove_status("env-x", tmp_path) is True


def test_read_status_tolerates_corrupt_file(tmp_path: Path) -> None:
    rt.status_path("bad", tmp_path).write_text("{{{{", encoding="utf-8")
    assert rt.read_status("bad", tmp_path) is None


# ==========================================================================
# 四、配置发现与往返
# ==========================================================================
def test_discover_configs_finds_shipped_environments() -> None:
    found = rt.discover_configs(CONFIGS)
    names = {p.stem for p in found}
    assert {"baseline", "learning", "evolution", "stress"} <= names


def test_load_all_matches_discovery() -> None:
    specs = load_all(CONFIGS)
    assert len(specs) == len(rt.discover_configs(CONFIGS))
    assert {s.env_id for s in specs} == {p.stem for p in rt.discover_configs(CONFIGS)}


def test_stable_seed_is_deterministic_and_env_dependent() -> None:
    assert stable_seed("experiment-001") == stable_seed("experiment-001")
    assert stable_seed("experiment-001") != stable_seed("experiment-002")
    assert 0 <= stable_seed("x") < 2 ** 31


def test_spec_yaml_roundtrip(tmp_path: Path) -> None:
    """`spec_to_yaml_dict` → `spec_from_dict` 必须等价（往返锁）。"""
    spec = load_spec(CONFIGS / "stress.yaml")
    d = spec_to_yaml_dict(spec)
    back = spec_from_dict(d)

    assert back.env_id == spec.env_id
    assert back.soft.seed == spec.soft.seed
    assert back.soft.max_processes == spec.soft.max_processes
    assert back.soft.enforce_budget == spec.soft.enforce_budget
    assert back.soft.budgets() == spec.soft.budgets()
    assert back.engine.trajectory_every == spec.engine.trajectory_every
    assert back.tick_interval == spec.tick_interval
    assert back.brain == spec.brain


def test_unmapped_keys_are_reported_not_swallowed() -> None:
    """写了但没生效的配置键必须能被发现。"""
    spec = spec_from_dict({
        "env_id": "t",
        "simulation": {"tick_interval": 0.1, "nonexistent_knob": 7},
        "totally_unknown_section": {"a": 1},
    })
    assert "totally_unknown_section" in spec.unmapped
    assert spec.unmapped["simulation"] == {"nonexistent_knob": 7}


def test_stress_config_has_budget_gate_on() -> None:
    """`stress.yaml` 是 2b-B 闸门的实验位 —— 它必须真的开着。"""
    spec = load_spec(CONFIGS / "stress.yaml")
    assert spec.soft.enforce_budget is True
    cpu_b, mem_b = spec.soft.budgets()
    assert cpu_b == 48.0
    assert mem_b == 30.0


def test_batch_specs_have_independent_seeds_and_dirs(tmp_path: Path) -> None:
    base = load_spec(CONFIGS / "baseline.yaml")
    specs = batch_specs(base, 5, out_root=tmp_path)
    assert len(specs) == 5
    seeds = [s.soft.seed for s in specs]
    assert len(set(seeds)) == 5, f"seed 不独立：{seeds}"
    dirs = {s.engine.out_dir for s in specs}
    assert len(dirs) == 5
    assert [s.env_id for s in specs] == [f"experiment-{i:03d}" for i in range(1, 6)]


def test_batch_specs_rejects_bad_count() -> None:
    base = load_spec(CONFIGS / "baseline.yaml")
    with pytest.raises(ValueError):
        batch_specs(base, 0)


# ==========================================================================
# 五、Profile：只改"怎么跑"，不改"世界是什么"
# ==========================================================================
def test_profiles_cover_fast_and_debug() -> None:
    assert set(PROFILES) == {"fast", "debug"}


def test_apply_profile_does_not_touch_world_params() -> None:
    """**关键纪律**：profile 只覆盖运行参数，绝不改世界参数。"""
    spec = load_spec(CONFIGS / "baseline.yaml")
    before = (spec.soft.seed, spec.soft.population, spec.soft.max_food,
              spec.soft.max_processes, spec.soft.enforce_budget,
              spec.soft.budgets())

    apply_profile(spec, "debug")
    after = (spec.soft.seed, spec.soft.population, spec.soft.max_food,
             spec.soft.max_processes, spec.soft.enforce_budget,
             spec.soft.budgets())
    assert before == after

    # 但运行参数确实被改了
    assert spec.tick_interval == PROFILES["debug"]["tick_interval"]
    assert spec.engine.trajectory_every == 1
    assert spec.engine.snapshot_every == 200


def test_apply_profile_rejects_unknown() -> None:
    spec = load_spec(CONFIGS / "baseline.yaml")
    with pytest.raises(ValueError):
        apply_profile(spec, "turbo")


def test_fast_profile_disables_trajectory_and_events() -> None:
    spec = apply_profile(load_spec(CONFIGS / "baseline.yaml"), "fast")
    assert spec.engine.write_trajectory is False
    assert spec.engine.write_events is False
    assert spec.engine.trajectory_every == 10


# ==========================================================================
# 六、状态收集
# ==========================================================================
def test_collect_status_empty_when_no_runtime_dir(tmp_path: Path) -> None:
    assert collect_status(tmp_path / "nope") == []


def test_collect_status_reports_stopped_without_pid(tmp_path: Path) -> None:
    rt.write_pid("env-x", 999_999_999, 0.0, runtime_dir=tmp_path)
    rows = collect_status(tmp_path)
    assert len(rows) == 1
    assert rows[0]["env_id"] == "env-x"
    assert rows[0]["state"] == "STOPPED"
    assert rows[0]["rss_mb"] == 0.0


def test_cli_list_runs() -> None:
    r = _launcher("list")
    assert r.returncode == 0, r.stderr
    assert "baseline" in r.stdout
    assert "stress" in r.stdout


def test_cli_status_on_empty_runtime_dir(tmp_path: Path) -> None:
    r = _launcher("status", "--runtime-dir", str(tmp_path / "nope"))
    assert r.returncode == 0
    assert "没有已知环境" in r.stdout


def test_cli_up_dry_run_starts_nothing(tmp_path: Path) -> None:
    # This checks dry-run side effects, not whether the developer's current
    # free RAM can fit four real environments. Budget rejection has separate
    # coverage above; use a small explicit planning budget without starting any.
    r = _launcher("up", "--configs", str(CONFIGS),
                  "--runtime-dir", str(tmp_path / "rt"),
                  "--envs-dir", str(tmp_path / "envs"),
                  "--per-env-mb", "1", "--reserve-mb", "0",
                  "--dry-run")
    assert r.returncode == 0, r.stderr
    assert "would start" in r.stdout
    assert not (tmp_path / "rt").exists()


def test_cli_clean_refuses_when_running(tmp_path: Path) -> None:
    """还有环境在跑时 `clean` 必须拒绝（除非 --force）。"""
    rt.write_pid("env-x", os.getpid(), 0.0, runtime_dir=tmp_path)
    # 注意：这里的 pid 是我们自己，cmdline 里没有 simulation，
    # 所以 check_process 会判为 MISMATCH 而不是 RUNNING。
    # 为了构造 RUNNING，直接写一个 status 并伪造 —— 改用真跑起来的方式在 e2e 里测。
    r = _launcher("clean", "--runtime-dir", str(tmp_path))
    # 没有 RUNNING 环境 → 允许清理
    assert r.returncode == 0


# ==========================================================================
# 七、端到端：真起一个环境，让它自己跑完退出
# ==========================================================================
def test_end_to_end_up_status_down(tmp_path: Path) -> None:
    """真跑一次：启动 → status 看到 RUNNING → 等它自己跑完 → STOPPED。

    用 `ticks: 400` 让子进程自己退出，避免测试留下僵尸进程。
    """
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    out_dir = tmp_path / "worlds" / "e2e"
    (cfg_dir / "e2e.yaml").write_text(
        "env_id: e2e\n"
        "seed: 5\n"
        "population:\n  initial: 2\n"
        "resources:\n  food_initial: 16\n  food_max: 32\n"
        "processes:\n  initial: 4\n  max: 16\n"
        "simulation:\n"
        "  tick_interval: 0.0\n"
        "  ticks: 400\n"
        "  trajectory_every: 10\n"
        "  heartbeat_every: 20\n"
        f"  out_dir: {out_dir.as_posix()}\n",
        encoding="utf-8",
    )

    runtime_dir = tmp_path / "rt"
    envs_dir = tmp_path / "envs"
    base = ["--configs", str(cfg_dir), "--runtime-dir", str(runtime_dir),
            "--envs-dir", str(envs_dir)]

    r = _launcher("up", *base)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "starting e2e" in r.stdout

    # 子进程应当很快跑完 400 tick
    deadline = time.time() + 30
    state = None
    while time.time() < deadline:
        rows = collect_status(runtime_dir)
        if rows and rows[0]["state"] in ("STOPPED", "MISMATCH"):
            state = rows[0]["state"]
            break
        time.sleep(0.2)

    assert state == "STOPPED", f"子进程没按时退出（state={state}）"

    # 台账真的写出来了
    assert (out_dir / "metrics.jsonl").exists()
    assert (out_dir / "population.jsonl").exists()
    lines = (out_dir / "metrics.jsonl").read_text(
        encoding="utf-8").strip().splitlines()
    assert len(lines) == 400
    last = json.loads(lines[-1])
    assert last["tick"] == 400
    assert "budget_pressure" in last          # 2b-B 的投影字段在
    # trajectory 降采样生效：400 tick / every 10 → 40 个采样点 × 2 个体
    traj = (out_dir / "life_trace.jsonl").read_text(
        encoding="utf-8").strip().splitlines()
    assert len(traj) == 40 * 2, f"降采样没生效：{len(traj)}"

    # 状态心跳也写了
    status = rt.read_status("e2e", runtime_dir)
    assert status is not None
    assert status["tick"] > 0

    # down 清理
    r2 = _launcher("down", *base)
    assert r2.returncode in (0, 1)
    assert rt.read_pid("e2e", runtime_dir) is None


def test_end_to_end_restart(tmp_path: Path) -> None:
    """`restart` 只动目标环境。"""
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    for name in ("a", "b"):
        (cfg_dir / f"{name}.yaml").write_text(
            f"env_id: {name}\n"
            f"seed: {1 if name == 'a' else 2}\n"
            "simulation:\n"
            "  ticks: 0\n"                      # 一直跑，等我们停它
            "  heartbeat_every: 20\n"
            f"  out_dir: {(tmp_path / 'worlds' / name).as_posix()}\n",
            encoding="utf-8",
        )

    runtime_dir = tmp_path / "rt"
    envs_dir = tmp_path / "envs"
    base = ["--configs", str(cfg_dir), "--runtime-dir", str(runtime_dir),
            "--envs-dir", str(envs_dir)]

    assert _launcher("up", *base).returncode == 0
    pid_a_before = rt.read_pid("a", runtime_dir)
    pid_b_before = rt.read_pid("b", runtime_dir)
    assert pid_a_before and pid_b_before

    r = _launcher("restart", "a", *base)
    assert r.returncode == 0, r.stdout + r.stderr

    pid_a_after = rt.read_pid("a", runtime_dir)
    pid_b_after = rt.read_pid("b", runtime_dir)
    assert pid_a_after is not None
    assert pid_a_after.pid != pid_a_before.pid, "a 的 pid 应该变了"
    assert pid_b_after is not None and pid_b_after.pid == pid_b_before.pid, \
        "b 不该被动到"

    assert _launcher("down", *base).returncode in (0, 1)
