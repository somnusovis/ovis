"""Q10 测试：事件日志脱离快照主体。

裁定（计划 §17.3，2026-09-21）：

```
snapshot      = {世界状态, RNG state, tick, event_seq}
events.jsonl  = 事件的唯一完整记录（独立文件，不进快照）
restore       = snapshot + 事件游标；窗口内容按需 replay
```

验收口径（用户原话）：**不改变行为、不改变 RNG、只降低 snapshot 体积**。

⚠️ 指纹**值**确实变了，这是表示层的必然结果：2a 的 `to_dict()` 里含事件窗口，
而 `fingerprint()` 建在它上面。行为中立性由
`soft_environment/tests/test_budget.py::test_q10_does_not_change_the_simulation`
证明（把窗口按 2a 形状放回去，指纹精确回到 `363c64f3d668156d`；
该证据在**无 organism 场景**下验证，所以对 Phase 3+ 的生物状态演化免疫）。

本文件锁住另外一半：**事件窗口确实离开了快照，而且日志一条不少**。
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

from simulation.engine import (
    EngineConfig,
    SimulationEngine,
    _same_bytes,
    replay_events,
    verify_restore,
)
from soft_environment.config import SoftEnvConfig
from soft_environment.environment import SoftEnvironment
from soft_environment.events import append_event
from soft_environment.state import SoftWorldState


def cfg(**kw) -> SoftEnvConfig:
    base = dict(seed=3, population=2, initial_food=6, initial_processes=3)
    base.update(kw)
    return SoftEnvConfig(**base)


def event_only(out: Path) -> EngineConfig:
    """只写事件日志的引擎配置 —— Q10 的比对只需要这一份。"""
    return EngineConfig(out_dir=out, snapshot_every=0, write_events=True,
                        write_population=False, write_metrics=False,
                        write_trajectory=False)


def read_events(p: Path) -> list[dict]:
    text = p.read_text(encoding="utf-8").strip()
    return [json.loads(x) for x in text.splitlines() if x.strip()]


# ==========================================================================
# 一、事件窗口真的不在快照里
# ==========================================================================
def test_event_window_is_not_pickled() -> None:
    """快照必须不含事件窗口，但必须含 `event_seq`（否则恢复后无法定位）。"""
    env = SoftEnvironment.start(cfg())
    env.run(200)
    assert env.state.events, "本测试需要事件窗口非空"
    seq_at_snapshot = env.state.event_seq

    restored = SoftEnvironment.restore(env.snapshot())

    assert restored.state.events == []
    assert restored.state.event_seq == seq_at_snapshot
    assert restored.state.tick == env.state.tick


def test_clearing_the_window_does_not_change_snapshot_bytes() -> None:
    """**Q10 的量化证明**：窗口填满与否，快照字节数完全一样。

    如果事件还在快照里，清空窗口必然让快照变小 —— 这个断言就会挂。
    """
    env = SoftEnvironment.start(cfg(max_events=300))
    env.run(3000)
    assert len(env.state.events) == 300, "窗口应已被填满（否则本测试无意义）"

    with_window = len(env.snapshot())
    env.state.events.clear()
    without_window = len(env.snapshot())

    assert with_window == without_window


def test_event_window_dominates_the_old_snapshot() -> None:
    """留个数量级证据：把窗口放回去，快照明显变大。

    实测（`max_events=300`、3000 tick）：不含事件 11.5 KB，含事件 21.0 KB，
    即 300 条事件约 9.5 KB ≈ **32 B/条**。默认 `max_events=10000` 时
    事件窗口就是 ~320 KB 量级 —— 这正是"事件窗口占旧快照约 90%"的来源。

    这不是精确复现旧格式（旧格式 pickle 的是对象而非 `__dict__`），
    只用于说明"事件窗口是快照体积的大头"。
    """
    env = SoftEnvironment.start(cfg(max_events=300))
    env.run(3000)

    without_window = len(env.snapshot())
    with_window = len(pickle.dumps(env.state.__dict__))

    assert with_window > 1.5 * without_window, (
        f"事件窗口占比低于预期：{with_window} vs {without_window}")


def test_world_fingerprint_survives_the_window_being_dropped() -> None:
    """恢复后窗口是空的，但世界指纹必须与连续运行一致 —— Q10 的前提。"""
    env = SoftEnvironment.start(cfg())
    env.run(400)
    restored = SoftEnvironment.restore(env.snapshot())
    assert restored.fingerprint() == env.fingerprint()


# ==========================================================================
# 二、`to_dict()` 不带遥测
# ==========================================================================
def test_to_dict_excludes_telemetry_but_summary_reports_it() -> None:
    env = SoftEnvironment.start(cfg())
    env.run(100)

    d = env.state.to_dict()
    assert "events" not in d, "to_dict() 是世界状态的规范化形式，不该含事件窗口"
    assert "event_seq" not in d, "event_seq 是遥测记账，不参与等价判定"

    s = env.state.summary()
    assert "event_seq" in s and s["event_seq"] > 0
    assert "events" in s


# ==========================================================================
# 三、`seq` 是可靠的游标
# ==========================================================================
def test_append_event_stamps_monotonic_seq() -> None:
    st = SoftWorldState()
    for i in range(3):
        append_event(st, {"tick": i, "event": "X"}, 10)
    assert st.event_seq == 3
    assert [e["seq"] for e in st.events] == [1, 2, 3]


def test_fifo_drop_does_not_rewind_seq() -> None:
    """**队列有界，游标必须无界** —— 这正是旧代码静默丢日志的根因。"""
    st = SoftWorldState()
    for i in range(25):
        append_event(st, {"tick": i, "event": "X"}, 10)

    assert st.event_seq == 25, "event_seq 必须累计，不能随 FIFO 丢弃回退"
    assert len(st.events) == 10
    assert [e["seq"] for e in st.events] == list(range(16, 26))


def test_make_event_does_not_stamp_seq() -> None:
    """`seq` 由 `append_event` 在入队时盖 —— `make_event` 不写。"""
    from soft_environment.events import make_event
    assert "seq" not in make_event(1, "RESOURCE_SHORTAGE")


# ==========================================================================
# 四、日志完整性（真 bug 回归测试）
# ==========================================================================
def test_event_log_is_complete_past_max_events(tmp_path: Path) -> None:
    """**回归测试**：队列填满后日志不许静默停止。

    旧实现用 `len(state.events)` 当落盘游标，队列是**有界 FIFO**，
    填满后长度恒为 `max_events`，于是 `state.events[cursor:]` 永远为空 ——
    实测 `max_events=200` 跑 3000 tick 只写了 200 行，之后 2600 tick 全丢。
    """
    env = SoftEnvironment.start(cfg(max_events=200))
    with SimulationEngine(env, event_only(tmp_path)) as eng:
        eng.run(3000)

    events = read_events(tmp_path / "events.jsonl")
    seqs = [e["seq"] for e in events]

    assert env.state.event_seq > 200, "本测试需要事件数超过队列容量"
    assert len(env.state.events) == 200, "内存窗口应当仍是满的（有界）"
    assert len(events) == env.state.event_seq, (
        f"日志丢了事件：日志 {len(events)} 行 vs 累计 {env.state.event_seq} 条")
    assert seqs == list(range(1, len(seqs) + 1)), "seq 必须连续无缺口、无重复"


def test_resumed_engine_appends_instead_of_rewriting(tmp_path: Path) -> None:
    """断点续跑：第二段引擎必须**追加**，不能从 0 重写日志。"""
    env = SoftEnvironment.start(cfg())
    with SimulationEngine(env, event_only(tmp_path)) as eng:
        eng.run(200)

    restored = SoftEnvironment.restore(env.snapshot())
    with SimulationEngine(restored, event_only(tmp_path)) as eng2:
        eng2.run(200)

    seqs = [e["seq"] for e in read_events(tmp_path / "events.jsonl")]
    assert seqs == list(range(1, len(seqs) + 1)), "续跑后出现重复或缺口"
    assert len(seqs) == restored.state.event_seq


# ==========================================================================
# 五、replay：把窗口按需填回来
# ==========================================================================
def test_replay_events_refills_the_window(tmp_path: Path) -> None:
    env = SoftEnvironment.start(cfg())
    with SimulationEngine(env, event_only(tmp_path)) as eng:
        eng.run(300)

    restored = SoftEnvironment.restore(env.snapshot())
    assert restored.state.events == []

    n = replay_events(restored, tmp_path / "events.jsonl")

    assert n == len(restored.state.events) > 0
    seqs = [e["seq"] for e in restored.state.events]
    assert seqs == list(range(restored.state.event_seq - n + 1,
                              restored.state.event_seq + 1))
    assert restored.fingerprint() == env.fingerprint(), "重放不得改变世界状态"


def test_replay_events_respects_upto(tmp_path: Path) -> None:
    env = SoftEnvironment.start(cfg())
    with SimulationEngine(env, event_only(tmp_path)) as eng:
        eng.run(300)

    restored = SoftEnvironment.restore(env.snapshot())
    replay_events(restored, tmp_path / "events.jsonl", upto=50)

    assert restored.state.events, "应当重放出了内容"
    assert max(e["seq"] for e in restored.state.events) <= 50


def test_replay_events_honours_the_window_cap(tmp_path: Path) -> None:
    env = SoftEnvironment.start(cfg())
    with SimulationEngine(env, event_only(tmp_path)) as eng:
        eng.run(300)

    restored = SoftEnvironment.restore(env.snapshot())
    n = replay_events(restored, tmp_path / "events.jsonl", max_events=7)
    assert n == 7


def test_replay_events_missing_file_is_a_noop(tmp_path: Path) -> None:
    """日志不存在时**原样返回 0，不动内存窗口**。

    语义是"把窗口对齐到日志"。对齐不了时宁可什么都不做 ——
    清空窗口会**销毁**一份还没落盘的数据，那比不做事糟得多。
    """
    env = SoftEnvironment.start(cfg())
    env.run(50)
    before = list(env.state.events)
    assert before, "本测试需要窗口非空"

    assert replay_events(env, tmp_path / "nope.jsonl") == 0
    assert env.state.events == before


# ==========================================================================
# 六、verify_restore 的双重判据
# ==========================================================================
def test_verify_restore_reports_both_criteria() -> None:
    r = verify_restore(cfg(seed=5), ticks=400)
    assert r["match"] is True
    assert r["event_log_match"] is True
    assert r["fingerprint_continuous"] == r["fingerprint_restored"]
    assert r["event_seq_continuous"] == r["event_seq_restored"]
    assert r["event_log_lines"] > 0


def test_verify_restore_can_skip_the_log_check() -> None:
    r = verify_restore(cfg(seed=5), ticks=200, check_event_log=False)
    assert r["match"] is True
    assert "event_log_match" in r


def test_same_bytes_detects_divergence(tmp_path: Path) -> None:
    """**防止双重判据是空转**：逐行比对必须真的能发现差异。"""
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    a.write_text('{"seq":1}\n{"seq":2}\n', encoding="utf-8")
    b.write_text('{"seq":1}\n{"seq":2}\n', encoding="utf-8")
    assert _same_bytes(a, b) is True

    b.write_text('{"seq":1}\n{"seq":9}\n', encoding="utf-8")
    assert _same_bytes(a, b) is False

    assert _same_bytes(a, tmp_path / "missing.jsonl") is False
