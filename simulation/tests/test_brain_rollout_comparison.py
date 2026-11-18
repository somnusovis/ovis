"""`runs/compare_brain_rollouts.py` 的口径锁（Phase 4-④-2）。

**为什么值得单独测**：④-2 的闭环证据（2 场景 × 2 臂 × 2 策略 = 12 行）全部由它产出；
③-3 的那张表是**手抄**的。而它最容易抄错的地方正好有一个**诱饵**：

★ `move` 的**唯一**正确读法是 `life_behavior_histogram["hide"]`，
**不是** `brain_action_histogram`（action 直方图只统计 4 个 tool，`move` 在里面
根本不出现）。本文件往报告里塞一个 `brain_action_histogram["organism.move"] = 99`
的诱饵，证明工具读的是 life 侧。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from runs.compare_brain_rollouts import build, main


def _block(*, alive, total, ticks, hide, behaviors, fdiv=None, rejected=0.0):
    return {
        "seeds_alive_at_end": alive,
        "seeds_total": 8,
        "total_ticks_survived": total,
        "total_ticks_possible": ticks,
        "distinct_life_behaviors": behaviors,
        "life_behavior_histogram": {"adapt": 100, "consume": 10, "idle": 20, "hide": hide},
        "validator_rejected_rate": rejected,
        "fallback_rate": 0.0,
        "first_divergence_median": fdiv,
        "death_causes": {},
        "seeds": [3000],
    }


def _report(*, scenario, teacher, brain, action_histogram=None):
    return {
        "rollout_scenario": scenario,
        "ticks": 1000,
        "eval_seeds": [3000],
        "ckpt": "runs/x/checkpoints/best.pt",
        "brain_calls": 500,
        "brain_invalid_outputs": 0,
        "brain_action_histogram": action_histogram or {},
        "teacher": teacher,
        "brain": brain,
    }


def _write(tmp_path: Path, name: str, payload: dict, *, labelled: bool = True) -> Path:
    """写一个临时 rollout 报告。

    ★ `labelled=True`（默认）会给名字**补上协议段** `__ticks<N>__seeds<A>-<B>` ——
    因为 `main()` 默认拒绝无协议段的路径（第四道守卫）。这样各用例只需关心
    **被测的那件事**，不必每个都手写协议段。
    需要测"无协议段"这一路径时传 `labelled=False`。
    """
    if labelled and "__ticks" not in name:
        stem, _, suffix = name.partition(".")
        ticks = payload.get("ticks", 1000)
        seeds = list(payload.get("eval_seeds") or ())
        seg = (f"__ticks{ticks}__seeds{seeds[0]}-{seeds[-1]}" if seeds else f"__ticks{ticks}")
        name = f"{stem}{seg}.{suffix}" if suffix else f"{stem}{seg}"
    p = tmp_path / name
    p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return p


# --------------------------------------------------------------------------
# 1. ★ 核心：move 读 life 侧，不读 action 直方图
# --------------------------------------------------------------------------
def test_move_is_read_from_life_behaviors_not_from_the_action_histogram(tmp_path):
    """★ 诱饵测试：`brain_action_histogram` 里的 `organism.move` 必须被**无视**。

    实测事实（③-3）：教师 `low_food` 的 `brain_action_histogram` 只有
    `eat`/`rest`/`search` 三个键 —— `move` 在 action 侧根本不出现，
    它经 `ACTION_TO_LIFE_BEHAVIOR` 变成 life behavior `hide`。
    所以这里塞一个 99 的诱饵：读错口径就会报 99。
    """
    rep = _report(
        scenario="pressure_low_food",
        teacher=_block(alive=8, total=8000, ticks=8000, hide=9, behaviors=4),
        brain=_block(alive=7, total=7144, ticks=8000, hide=9, behaviors=4, fdiv=0),
        action_histogram={"organism.eat": 350, "organism.rest": 1740,
                          "organism.search": 5045, "organism.move": 99},   # ← 诱饵
    )
    p = _write(tmp_path, "r.json", rep)
    row = build([("A", p)])["table"]["A @ pressure_low_food / brain"]
    assert row["move_as_hide"] == 9, "move 读错了口径（读成 action 直方图了）"
    assert row["move_delta_vs_teacher"] == 0


def test_missing_hide_behavior_is_zero_not_missing(tmp_path):
    rep = _report(scenario="s",
                  teacher=_block(alive=8, total=8000, ticks=8000, hide=9, behaviors=4),
                  brain=_block(alive=5, total=5923, ticks=8000, hide=0, behaviors=3))
    rep["brain"]["life_behavior_histogram"] = {"adapt": 1, "consume": 1, "idle": 1}
    p = _write(tmp_path, "r.json", rep)
    row = build([("A", p)])["table"]["A @ s / brain"]
    assert row["move_as_hide"] == 0
    assert row["move_delta_vs_teacher"] == -9


# --------------------------------------------------------------------------
# 2. 教师的 fdiv 是 None，不能被当成 0
# --------------------------------------------------------------------------
def test_teacher_first_divergence_none_is_preserved(tmp_path):
    """教师与自己比 → `first_divergence_median = None`，**不是** 0。

    把它读成 0 会得出"教师立刻分叉"的荒谬结论。
    """
    rep = _report(scenario="s",
                  teacher=_block(alive=8, total=8000, ticks=8000, hide=9, behaviors=4, fdiv=None),
                  brain=_block(alive=7, total=7144, ticks=8000, hide=9, behaviors=4, fdiv=6))
    p = _write(tmp_path, "r.json", rep)
    table = build([("A", p)])["table"]
    assert table["A @ s / teacher"]["first_divergence_median"] is None
    assert table["A @ s / brain"]["first_divergence_median"] == 6


# --------------------------------------------------------------------------
# 3. 与教师的增量按场景对齐
# --------------------------------------------------------------------------
def test_deltas_are_computed_against_the_teacher_of_the_same_scenario(tmp_path):
    """多臂多场景时，Δ 必须对齐**同场景**的教师，不能串台。"""
    a = _write(tmp_path, "a.json", _report(
        scenario="low_food",
        teacher=_block(alive=8, total=8000, ticks=8000, hide=9, behaviors=4),
        brain=_block(alive=5, total=5923, ticks=8000, hide=0, behaviors=3)))
    b = _write(tmp_path, "b.json", _report(
        scenario="depleting",
        teacher=_block(alive=0, total=1629, ticks=8000, hide=10, behaviors=4),
        brain=_block(alive=0, total=1507, ticks=8000, hide=0, behaviors=3)))
    result = build([("A", a), ("B", b)])
    assert set(result["teacher_by_scenario"]) == {"low_food", "depleting"}
    assert result["table"]["A @ low_food / brain"]["tick_delta_vs_teacher"] == 5923 - 8000
    assert result["table"]["B @ depleting / brain"]["tick_delta_vs_teacher"] == 1507 - 1629
    assert result["table"]["B @ depleting / brain"]["move_delta_vs_teacher"] == -10


def test_arms_sharing_a_scenario_agree_on_the_teacher_baseline(tmp_path):
    """同场景两臂 → 教师只记一份，且两臂的 Δ 用同一个基线。"""
    same_teacher = _block(alive=8, total=8000, ticks=8000, hide=9, behaviors=4)
    a = _write(tmp_path, "a.json", _report(scenario="low_food", teacher=same_teacher,
                                           brain=_block(alive=5, total=5923, ticks=8000, hide=0, behaviors=3)))
    b = _write(tmp_path, "b.json", _report(scenario="low_food", teacher=same_teacher,
                                           brain=_block(alive=7, total=7144, ticks=8000, hide=9, behaviors=4)))
    result = build([("A", a), ("B", b)])
    assert len(result["teacher_by_scenario"]) == 1
    assert result["table"]["A @ low_food / brain"]["move_delta_vs_teacher"] == -9
    assert result["table"]["B @ low_food / brain"]["move_delta_vs_teacher"] == 0


# --------------------------------------------------------------------------
# 4. ★ 同名不同场景必须**响亮失败**，不能静默覆盖
# --------------------------------------------------------------------------
def test_duplicate_name_and_scenario_fails_loudly(tmp_path):
    """★ 实测踩过的坑：同一名字喂两个场景 → 后者静默覆盖前者。

    ④-2 第一次跑 `--arm` 时 8 个臂只出了 4 行（`low_food` 整半被吞），
    因为 `arms` 曾以**名字**为键。这类"静默丢一半"的失败正是本项目最忌讳的
    （③-3 的 `action_histogram` 就是同类）。现在必须抛错。
    """
    a = _write(tmp_path, "a.json", _report(
        scenario="low_food",
        teacher=_block(alive=8, total=8000, ticks=8000, hide=9, behaviors=4),
        brain=_block(alive=5, total=5923, ticks=8000, hide=0, behaviors=3)))
    b = _write(tmp_path, "b.json", _report(
        scenario="depleting",
        teacher=_block(alive=0, total=1629, ticks=8000, hide=10, behaviors=4),
        brain=_block(alive=0, total=1507, ticks=8000, hide=0, behaviors=3)))
    # 同名不同场景：合法，两条都要在（键带场景）
    ok = build([("A", a), ("A", b)])
    assert set(ok["arms"]) == {"A @ low_food", "A @ depleting"}
    assert len(ok["table"]) == 4
    # 同名同场景：必须抛错，不许静默覆盖
    with pytest.raises(SystemExit, match="--arm 重复"):
        build([("A", a), ("A", a)])


# --------------------------------------------------------------------------
# 5. ★ 缺 `rollout_scenario` / 同场景混两套 seed —— 都必须响亮失败
# --------------------------------------------------------------------------
def test_missing_rollout_scenario_fails_loudly(tmp_path):
    """★ 旧报告没有 `rollout_scenario` 字段。

    静默 `.get()` 会让场景变成 `None`，表里出现 `A @ None` 这种**假场景**，
    而且它看起来完全正常。实测踩过：Phase 4-A 的 `report_rollout.json`
    就没有这个字段（它其实是 CLI 默认 `natural`）。
    """
    rep = _report(scenario="low_food",
                  teacher=_block(alive=8, total=8000, ticks=8000, hide=9, behaviors=4),
                  brain=_block(alive=7, total=7144, ticks=8000, hide=9, behaviors=4))
    del rep["rollout_scenario"]
    p = _write(tmp_path, "r.json", rep)
    with pytest.raises(SystemExit, match="rollout_scenario"):
        build([("A", p)])


def test_mixed_seed_sets_within_a_scenario_fail_loudly(tmp_path):
    """★ 同一场景的两个臂必须跑同一套 seed，否则表里是**两套不可比的实验**。

    实测踩过（#35）：产物文件名不含 seed 集 → "文件已存在就跳过"
    静默返回了另一套 seed（3000–3007）的数据，差点当成 held-out 200–207 的证据。
    更隐蔽的是：两套 seed 的数字**看起来都很合理**。
    """
    a = _report(scenario="low_food",
                teacher=_block(alive=8, total=8000, ticks=8000, hide=9, behaviors=4),
                brain=_block(alive=7, total=7144, ticks=8000, hide=9, behaviors=4))
    b = _report(scenario="low_food",
                teacher=_block(alive=8, total=8000, ticks=8000, hide=9, behaviors=4),
                brain=_block(alive=6, total=6273, ticks=8000, hide=0, behaviors=3))
    b["eval_seeds"] = [200, 201, 202, 203, 204, 205, 206, 207]      # ← 换了一套 seed
    pa, pb = _write(tmp_path, "a.json", a), _write(tmp_path, "b.json", b)
    with pytest.raises(SystemExit, match="协议不一致"):
        build([("A", pa), ("B", pb)])
    # 同 seed 集则必须放行（守卫不能误伤正常用法）
    b["eval_seeds"] = list(a["eval_seeds"])
    pb2 = _write(tmp_path, "b2.json", b)
    assert len(build([("A", pa), ("B", pb2)])["table"]) == 4


def test_mixed_ticks_within_a_scenario_fail_loudly(tmp_path):
    """tick 数不同同理：`total_ticks_survived` 不可比。"""
    a = _report(scenario="s",
                teacher=_block(alive=8, total=8000, ticks=8000, hide=9, behaviors=4),
                brain=_block(alive=7, total=7144, ticks=8000, hide=9, behaviors=4))
    b = _report(scenario="s",
                teacher=_block(alive=8, total=8000, ticks=8000, hide=9, behaviors=4),
                brain=_block(alive=7, total=7144, ticks=8000, hide=9, behaviors=4))
    b["ticks"] = 2000
    pa, pb = _write(tmp_path, "a.json", a), _write(tmp_path, "b.json", b)
    with pytest.raises(SystemExit, match="协议不一致"):
        build([("A", pa), ("B", pb)])


# --------------------------------------------------------------------------
# 5. ★ 实验身份必须显式：`--expect-seeds` / `--expect-ticks`
# --------------------------------------------------------------------------
# 背景：本仓库同一目录下同时存在**同场景、不同 seed 集**的产物
#   `runs/eval_organism_p4d_*/rollout_pressure_low_food.json`            → seeds 3000–3007（④-2）
#   `runs/eval_organism_p4d_*/rollout_pressure_low_food__ticks1000__seeds200-207.json` → seeds 200–207（⑤）
# 所以"扫描目录自动收集 / 按场景合并"**不再可信** —— 目录里有结果 ≠ 那就是要复现的实验。
# 新纪律：身份写进**文件名或显式参数**，`--arm` 必须逐条列出，想锁协议就传 expect 参数。


def test_expect_seeds_mismatch_fails_loudly(tmp_path):
    """声明 `--expect-seeds 200-207` 而产物是 3000–3007 → 必须响亮失败。

    这正是 #35 差点犯的错：拿 ④-2 的 seed 集冒充 held-out。
    两套 seed 的**数字看起来都很合理**，不靠断言根本看不出来。
    """
    rep = _report(scenario="low_food",
                  teacher=_block(alive=8, total=8000, ticks=8000, hide=9, behaviors=4),
                  brain=_block(alive=7, total=7144, ticks=8000, hide=9, behaviors=4))
    rep["eval_seeds"] = [3000, 3001]                      # ← 不是 200–207
    p = _write(tmp_path, "r.json", rep)
    with pytest.raises(SystemExit, match="不属于本次要复现的实验"):
        main(["--arm", f"A={p}", "--expect-seeds", "200-207"])
    # 不传 expect 参数时不能误伤（只打印协议，不校验）
    assert len(build([("A", p)])["table"]) == 2


def test_expect_seeds_accepts_the_declared_range(tmp_path):
    """声明与产物一致时必须放行 —— 守卫不能把正常用法也拦掉。"""
    rep = _report(scenario="low_food",
                  teacher=_block(alive=8, total=8000, ticks=8000, hide=9, behaviors=4),
                  brain=_block(alive=8, total=8000, ticks=8000, hide=0, behaviors=3))
    rep["eval_seeds"] = [200, 201, 202, 203, 204, 205, 206, 207]
    p = _write(tmp_path, "r.json", rep)
    assert main(["--arm", f"A={p}", "--expect-seeds", "200-207",
                 "--expect-ticks", "1000"]) == 0


def test_expect_ticks_mismatch_fails_loudly(tmp_path):
    """tick 数不符同理：`total_ticks_survived` 直接不可比。"""
    rep = _report(scenario="s",
                  teacher=_block(alive=8, total=8000, ticks=8000, hide=9, behaviors=4),
                  brain=_block(alive=7, total=7144, ticks=8000, hide=9, behaviors=4))
    rep["ticks"] = 2000
    p = _write(tmp_path, "r.json", rep)
    with pytest.raises(SystemExit, match="不属于本次要复现的实验"):
        main(["--arm", f"A={p}", "--expect-ticks", "1000"])


def test_arm_is_required_and_there_is_no_directory_scan_mode(tmp_path):
    """`--arm` 必须显式给出：**不提供**"扫目录自动收集"的入口。

    这是刻意的设计选择。自动发现会在同场景收到多套 seed/编码/训练臂的产物，
    而"哪个才是目标"目录本身**无法自证**。
    """
    with pytest.raises(SystemExit):
        main([])


# --------------------------------------------------------------------------
# 6. ★ 第四道守卫：**默认要求文件名自带协议段**
# --------------------------------------------------------------------------
# 为什么还需要这一道（前三道都拦不住）：
#   `--arm` 是显式的、`--expect-*` 是可选的。所以**不带 `--expect-*`** 时，
#   拿旧名字的产物（seeds 3000–3007）能**照常出表**，用户看不出任何异常。
#   实测：那两套数字完全不同（`6/8·6273` vs `8/8·8000`），但都"看起来合理"。
#   → 所以默认要求路径含 `__ticks<N>__seeds<A>-<B>`；无协议段的历史产物
#     必须显式 `--allow-unlabelled` 表示"我确认这就是历史产物"。


def test_unlabelled_arm_path_is_rejected_by_default(tmp_path):
    """无协议段的路径默认拒绝 —— 防止把旧 seed 集当成目标实验。"""
    rep = _report(scenario="low_food",
                  teacher=_block(alive=8, total=8000, ticks=8000, hide=9, behaviors=4),
                  brain=_block(alive=6, total=6273, ticks=8000, hide=0, behaviors=3))
    p = _write(tmp_path, "rollout_pressure_low_food.json", rep, labelled=False)  # ← 无协议段
    with pytest.raises(SystemExit, match="不含协议段"):
        main(["--arm", f"A={p}"])


def test_unlabelled_arm_path_allowed_only_with_explicit_flag(tmp_path):
    """显式 `--allow-unlabelled` 才放行（历史产物专用）—— 守卫不能把老复现彻底堵死。"""
    rep = _report(scenario="low_food",
                  teacher=_block(alive=8, total=8000, ticks=8000, hide=9, behaviors=4),
                  brain=_block(alive=6, total=6273, ticks=8000, hide=0, behaviors=3))
    p = _write(tmp_path, "rollout_pressure_low_food.json", rep)
    assert main(["--arm", f"A={p}", "--allow-unlabelled"]) == 0


def test_labelled_arm_path_passes_without_flag(tmp_path):
    """带协议段的路径**不需要**豁免 —— 新产物是默认路径，不能有额外摩擦。"""
    rep = _report(scenario="low_food",
                  teacher=_block(alive=8, total=8000, ticks=8000, hide=9, behaviors=4),
                  brain=_block(alive=8, total=8000, ticks=8000, hide=0, behaviors=3))
    rep["eval_seeds"] = [200, 201, 202, 203, 204, 205, 206, 207]
    p = _write(tmp_path, "rollout_pressure_low_food__ticks1000__seeds200-207.json", rep)
    assert main(["--arm", f"A={p}"]) == 0

