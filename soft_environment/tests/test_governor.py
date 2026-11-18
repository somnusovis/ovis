"""Resource Governor 单测。

两类断言：
  ① 分级逻辑正确（阈值边界、取最大值、原因可读）
  ② **红线守卫**：观察模式零副作用 + 模块内不存在"杀任意进程"的接口
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from soft_environment import governor as gov_mod
from soft_environment.governor import (
    POLICY_LADDER,
    Governor,
    GovernorConfig,
    Level,
    Snapshot,
    Thresholds,
)


def snap(**kw) -> Snapshot:
    """构造一个"完全正常"的快照，再按需覆盖字段。"""
    base = dict(
        tick=0, ts=0.0,
        cpu_pct=0.10, rss_mb=100.0, mem_available_mb=4000.0,
        swap_used_mb=0.0, process_count=100, disk_used_gb=10.0, disk_free_gb=90.0,
        ram_used_mb=2000.0, ram_total_mb=8192.0, ram_used_frac=0.24,
        disk_used_frac=0.10, swap_growth_mb_s=0.0, eco_budget_used_frac=0.05,
    )
    base.update(kw)
    return Snapshot(**base)


@pytest.fixture()
def gov() -> Governor:
    return Governor(GovernorConfig())


# --------------------------------------------------------------------------
# ① 分级逻辑
# --------------------------------------------------------------------------
def test_levels_are_ordered() -> None:
    assert Level.NORMAL < Level.WARNING < Level.CRITICAL < Level.EMERGENCY < Level.HARD_LIMIT
    assert Level.NORMAL.label == "NORMAL"


def test_policy_ladder_covers_every_level() -> None:
    """策略阶梯必须对每一级都有定义 —— 否则 EMERGENCY 时会没有下一步。"""
    assert set(POLICY_LADDER) == set(Level)


def test_normal_has_no_reasons(gov: Governor) -> None:
    level, reasons = gov.classify(snap())
    assert level is Level.NORMAL
    assert reasons == []


@pytest.mark.parametrize("cpu,expected", [
    (0.69, Level.NORMAL),
    (0.70, Level.WARNING),      # 阈值含等号
    (0.84, Level.WARNING),
    (0.85, Level.CRITICAL),
    (0.94, Level.CRITICAL),
    (0.95, Level.EMERGENCY),
])
def test_cpu_boundaries(gov: Governor, cpu: float, expected: Level) -> None:
    level, _ = gov.classify(snap(cpu_pct=cpu))
    assert level is expected


@pytest.mark.parametrize("ram,expected", [
    (0.69, Level.NORMAL),
    (0.70, Level.WARNING),
    (0.80, Level.CRITICAL),
    (0.90, Level.EMERGENCY),
    (0.95, Level.HARD_LIMIT),
])
def test_ram_boundaries(gov: Governor, ram: float, expected: Level) -> None:
    level, _ = gov.classify(snap(ram_used_frac=ram))
    assert level is expected


def test_swap_growth_is_treated_as_pressure(gov: Governor) -> None:
    """swap 绝对量不吓人，**增长速度**才说明正在崩。"""
    assert gov.classify(snap(swap_used_mb=2000.0, swap_growth_mb_s=0.0))[0] is Level.NORMAL
    assert gov.classify(snap(swap_growth_mb_s=2.0))[0] is Level.WARNING
    assert gov.classify(snap(swap_growth_mb_s=9.0))[0] is Level.CRITICAL


def test_disk_boundaries(gov: Governor) -> None:
    assert gov.classify(snap(disk_used_frac=0.70))[0] is Level.WARNING
    assert gov.classify(snap(disk_used_frac=0.85))[0] is Level.CRITICAL
    assert gov.classify(snap(disk_used_frac=0.95))[0] is Level.HARD_LIMIT


def test_process_count_boundaries(gov: Governor) -> None:
    assert gov.classify(snap(process_count=400))[0] is Level.WARNING
    assert gov.classify(snap(process_count=700))[0] is Level.CRITICAL


def test_ecosystem_budget_is_the_direct_lever(gov: Governor) -> None:
    """生态自身 RSS / budget —— 8 GB 下最该盯的一条。

    整机还有余量、但生态自己吃满了预算，也必须报出来：
    这两件事不是一回事，后者才是我们要控制的。
    """
    assert gov.classify(snap(eco_budget_used_frac=0.59))[0] is Level.NORMAL
    assert gov.classify(snap(eco_budget_used_frac=0.60))[0] is Level.WARNING
    assert gov.classify(snap(eco_budget_used_frac=0.80))[0] is Level.CRITICAL
    assert gov.classify(snap(eco_budget_used_frac=0.95))[0] is Level.HARD_LIMIT


def test_overall_level_is_the_max(gov: Governor) -> None:
    """多维度同时告警时，总体等级取最高，且原因全部保留。"""
    level, reasons = gov.classify(snap(cpu_pct=0.72, ram_used_frac=0.82,
                                       disk_used_frac=0.96))
    assert level is Level.HARD_LIMIT          # 磁盘是最高
    assert len(reasons) == 3                  # 三条原因都留着，不吞掉
    assert any("cpu" in r for r in reasons)
    assert any("ram" in r for r in reasons)
    assert any("disk" in r for r in reasons)


def test_custom_thresholds_are_honored() -> None:
    cfg = GovernorConfig(thresholds=Thresholds(cpu_warn=0.10, cpu_crit=0.20,
                                              cpu_emergency=0.30))
    g = Governor(cfg)
    assert g.classify(snap(cpu_pct=0.15))[0] is Level.WARNING
    assert g.classify(snap(cpu_pct=0.25))[0] is Level.CRITICAL


# --------------------------------------------------------------------------
# ② 红线守卫
# --------------------------------------------------------------------------
def test_observe_mode_never_enforces() -> None:
    """第一阶段：enforce=False 时 reading 必须声明未执行策略。"""
    g = Governor(GovernorConfig(disk_path=".", log_path=tempfile.mktemp(suffix=".jsonl")))
    r = g.step()
    assert r["enforced"] is False
    assert r["policy"] == POLICY_LADDER[Level(r["level_value"])]


def test_no_process_killing_api_exists() -> None:
    """**结构性红线**：模块内不存在任何"杀任意进程"的接口。

    这不是靠自觉 —— 一旦有人加了 kill/terminate 之类的方法，这个测试就红。
    Governor 未来要清理进程，必须走软环境自己的 Process Pool，
    而不是拿到一个"按 pid 杀"的通用后门。
    """
    forbidden = ("kill", "terminate", "killpg", "killall", "pkill", "sigsend")
    names = [n for n in dir(gov_mod) if not n.startswith("__")]
    for n in names:
        assert not any(f in n.lower() for f in forbidden), f"模块级出现了疑似杀进程接口: {n}"

    obj = gov_mod.Governor
    for n in dir(obj):
        if n.startswith("__"):
            continue
        assert not any(f in n.lower() for f in forbidden), \
            f"Governor 上出现了疑似杀进程接口: {n}"

    # 也不允许通过 os / psutil 直接杀
    src = Path(gov_mod.__file__).read_text(encoding="utf-8")
    for pat in ("os.kill", "psutil.Process(...).kill", ".terminate()", ".kill()"):
        assert pat not in src, f"源码中出现直接杀进程调用: {pat}"


def test_does_not_import_life_or_ldm() -> None:
    """边界纪律：软环境层不依赖 life/ 也不依赖 ldm/。"""
    src = Path(gov_mod.__file__).read_text(encoding="utf-8")
    for line in src.splitlines():
        s = line.strip()
        if s.startswith(("import ", "from ")) and not s.startswith("from __future__"):
            assert not s.startswith("import life"), f"软环境层不应导入 life: {s}"
            assert not s.startswith("from life"), f"软环境层不应导入 life: {s}"
            assert not s.startswith("import ldm"), f"软环境层不应导入 ldm: {s}"
            assert not s.startswith("from ldm"), f"软环境层不应导入 ldm: {s}"


# --------------------------------------------------------------------------
# ③ 真实采样（集成）
# --------------------------------------------------------------------------
def test_real_sampling_is_sane() -> None:
    g = Governor(GovernorConfig(disk_path=".", log_path=tempfile.mktemp(suffix=".jsonl")))
    s = g.sample()
    assert 0.0 <= s.cpu_pct <= 1.0
    assert s.ram_total_mb > 0
    assert 0.0 <= s.ram_used_frac <= 1.0
    assert s.mem_available_mb > 0
    assert s.process_count > 0
    assert s.disk_used_gb > 0
    assert s.disk_free_gb > 0
    assert 0.0 <= s.disk_used_frac <= 1.0
    assert s.rss_mb > 0, "自己进程的 RSS 必须能读到"
    assert s.eco_budget_used_frac > 0


def test_log_is_appended_as_jsonl() -> None:
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "gov.jsonl"
        g = Governor(GovernorConfig(disk_path=".", log_path=str(log)))
        g.step()
        g.step()
        lines = log.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        for line in lines:
            rec = json.loads(line)
            # 裁定要求记录的 7 项
            for key in ("cpu_pct", "rss_mb", "mem_available_mb", "swap_used_mb",
                        "process_count", "disk_used_gb", "disk_free_gb"):
                assert key in rec, f"日志缺少裁定要求的字段: {key}"


def test_summary_shape() -> None:
    with tempfile.TemporaryDirectory() as d:
        g = Governor(GovernorConfig(disk_path=".",
                                    log_path=str(Path(d) / "g.jsonl")))
        assert g.summary() == {"samples": 0}
        g.step()
        s = g.summary()
        assert s["samples"] == 1
        assert s["enforce"] is False
        assert s["peak_rss_mb"] > 0
