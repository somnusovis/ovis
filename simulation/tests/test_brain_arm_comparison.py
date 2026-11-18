"""`runs/compare_brain_arms.py` 的 target 口径锁（Phase 4-④）。

**为什么值得单独测**：它是 ④-2 的 **2×2 矩阵的唯一产出工具**，而它原先
**只抽 action 指标、不抽 target 指标** —— 于是"两臂 target 差多少"根本没进对照表
（③-3 的 target 数字是**手抄**的）。同 ③-3 那个「派生摘要少一层」的教训：
**派生摘要有几层，校验就要写到几层。**

★ 本文件的核心是第一条：证明「联合」口径会把"工具选错"混成"目标选错"，
而条件口径 `exact / tool` 能把它拆开。
"""

from __future__ import annotations

import json
from pathlib import Path

from runs.compare_brain_arms import build


def _write(tmp_path: Path, name: str, payload: dict) -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return p


def _block(*, eat_rows: int, tool_ok: int, both_ok: int,
           move_cell: dict | None = None) -> dict:
    """一个只含关键字段的评估块（形状与 `--mode static` 一致）。

    `move_cell` 必须**显式给**：`_norm` 的 recall 是从 `per_class` 里读的，
    不给的话 recall 恒为 `None` —— 那样写出来的"零 support → N/A"断言是**空过**的
    （它通过是因为没数据，不是因为口径对）。
    """
    labels = {"organism.eat": eat_rows}
    per_class: dict = {}
    if move_cell is not None:
        labels["organism.move"] = move_cell["support"]
        per_class["organism.move"] = move_cell
    return {
        "examples": 100,
        "action_accuracy": 0.9,
        "majority_baseline": 0.6,
        "label_histogram": labels,
        "prediction_histogram": {"organism.eat": eat_rows},
        "per_class": per_class,
        "target_required_support": eat_rows,
        "target_required_tool_accuracy": round(tool_ok / eat_rows, 4),
        "target_required_exact_accuracy": round(both_ok / eat_rows, 4),
        "target_required_pred_target_histogram": {
            "food:000001": both_ok, "None": eat_rows - both_ok,
        },
    }


# --------------------------------------------------------------------------
# 1. ★ 核心：联合口径会骗人，条件口径不会
# --------------------------------------------------------------------------
def test_conditional_target_accuracy_separates_tool_errors_from_target_errors(tmp_path):
    """★ 同样的「联合」读数，target 头的好坏可能差一倍。

    `target_required_exact_accuracy` = 「tool 对 **且** target 对」→ 工具选错会被
    算成目标选错。构造两个世界，**联合都是 0.40**：

    - A：工具全对（tool=1.00）→ 工具对的行里 target 只对 40%；
    - B：工具只对一半（tool=0.50）→ 但工具对的行里 target **全对**（100%）。

    只看联合会得出"两个 target 头一样差"的**错误**结论；
    条件口径 `exact / tool` 把它拆开：A = 0.40、B = 0.80。
    """
    a = _write(tmp_path, "a.json",
               {"static": {"d": _block(eat_rows=100, tool_ok=100, both_ok=40)}})
    b = _write(tmp_path, "b.json",
               {"static": {"d": _block(eat_rows=100, tool_ok=50, both_ok=40)}})

    table = build([("A", a), ("B", b)])["table"]
    ra, rb = table["A @ d"], table["B @ d"]

    assert ra["target_required_exact_accuracy"] == 0.4
    assert rb["target_required_exact_accuracy"] == 0.4, "前提：两者联合读数相同"
    assert ra["target_required_accuracy_given_tool"] == 0.4
    assert rb["target_required_accuracy_given_tool"] == 0.8, \
        "条件口径没有把『工具选错』从『目标选错』里拆出来"


def test_target_metrics_survive_the_other_report_shape(tmp_path):
    """`train_organism_brain.py` 产的是 `eval_by_dir` 形状，target 也要抽得到。"""
    p = _write(tmp_path, "t.json",
               {"eval_by_dir": {"d": _block(eat_rows=50, tool_ok=40, both_ok=20)}})
    row = build([("T", p)])["table"]["T @ d"]
    assert row["target_required_support"] == 50
    assert row["target_required_tool_accuracy"] == 0.8
    assert row["target_required_exact_accuracy"] == 0.4
    assert row["target_required_accuracy_given_tool"] == 0.5


# --------------------------------------------------------------------------
# 2. 旧报告（没有 target 字段）不能炸
# --------------------------------------------------------------------------
def test_reports_without_target_fields_yield_none_not_crash(tmp_path):
    block = _block(eat_rows=10, tool_ok=10, both_ok=5)
    for key in ("target_required_support", "target_required_tool_accuracy",
                "target_required_exact_accuracy",
                "target_required_pred_target_histogram"):
        block.pop(key)
    p = _write(tmp_path, "legacy.json", {"static": {"d": block}})

    row = build([("L", p)])["table"]["L @ d"]
    assert row["target_required_exact_accuracy"] is None
    assert row["target_required_accuracy_given_tool"] is None
    assert row["target_required_support"] is None


def test_tool_accuracy_zero_does_not_divide_by_zero(tmp_path):
    p = _write(tmp_path, "z.json",
               {"static": {"d": _block(eat_rows=100, tool_ok=0, both_ok=0)}})
    row = build([("Z", p)])["table"]["Z @ d"]
    assert row["target_required_accuracy_given_tool"] is None


# --------------------------------------------------------------------------
# 3. `move` 的 support=0 口径（用户 ③-1 定过）不能被这次改动碰坏
# --------------------------------------------------------------------------
def test_move_with_zero_support_is_na_not_zero(tmp_path):
    """★ 输入里 recall 明明是 `0.0`，输出必须被强制成 `None`。

    这样写才有区分度：如果 `_norm` 不做 `support == 0 → N/A` 的归一，
    这条会拿到 `0.0` 而**红**。（早先版本传 `per_class={}`，
    recall 恒为 `None` → 断言**空过**，什么都不锁。）
    """
    block = _block(eat_rows=10, tool_ok=10, both_ok=5,
                   move_cell={"support": 0, "predicted": 0,
                              "recall": 0.0, "precision": None})
    p = _write(tmp_path, "m.json", {"static": {"d": block}})
    row = build([("M", p)])["table"]["M @ d"]
    assert row["move_support"] == 0
    assert row["move_recall"] is None, "support=0 时 recall 必须归一成 N/A，不是 0.0"
    assert row["move_verdict"] == "N/A（无正样本）"


def test_move_with_support_but_no_hits_is_zero_not_na(tmp_path):
    block = _block(eat_rows=10, tool_ok=10, both_ok=5,
                   move_cell={"support": 7, "predicted": 0,
                              "recall": 0.0, "precision": None})
    p = _write(tmp_path, "m2.json", {"static": {"d": block}})
    row = build([("M2", p)])["table"]["M2 @ d"]
    assert row["move_support"] == 7
    assert row["move_recall"] == 0.0
    assert row["move_verdict"] == "0.0（有正样本但全错）"
