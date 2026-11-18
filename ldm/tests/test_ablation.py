"""Phase 10 §十八 Ablation 报告渲染的离线测试(不加载 torch / 不跑模型)。"""

from __future__ import annotations

import json

import pytest

from ldm.evaluation.ablation import (
    delta_vs_baseline,
    exclusive_goals,
    parse_pairs,
    render_markdown,
    goals_in_test_set,
    write_ablation_report,
)


def _report() -> dict:
    def cell(exact: float, goals: dict[str, float]):
        return {
            "checkpoint": "best.pt",
            "test_file": "x.jsonl",
            "overall": {"steps": 100, "action_accuracy": 0.95, "target_accuracy": 0.83,
                        "argument_accuracy": 0.99, "exact_decision_accuracy": exact,
                        "invalid_action_rate": 0.0},
            "by_task": {g: {"exact_decision_accuracy": v, "steps": 10} for g, v in goals.items()},
            "by_difficulty": {},
            "error_counts": {"wrong_target": 5, "premature_finish": 2},
        }

    return {
        "experiments": {"EXP-A": "runs/a", "EXP-B": "runs/b"},
        "test_sets": {"v1": "data/test.jsonl", "v2": "data_v2/test.jsonl"},
        "test_set_goals": {"v1": ["READ_FILE", "FIND_FILE"], "v2": ["READ_FILE", "FIND_FILE", "LIST_DIRECTORY"]},
        "grid": {
            "EXP-A": {
                "v1": cell(0.8257, {"READ_FILE": 0.9, "FIND_FILE": 0.8}),
                "v2": cell(0.79, {"READ_FILE": 0.88, "FIND_FILE": 0.8, "LIST_DIRECTORY": 0.0}),
            },
            "EXP-B": {
                "v1": cell(0.84, {"READ_FILE": 0.9, "FIND_FILE": 0.85}),
                "v2": cell(0.87, {"READ_FILE": 0.92, "FIND_FILE": 0.88, "LIST_DIRECTORY": 0.71}),
            },
        },
    }


def test_render_markdown_contains_grid_and_new_goal():
    md = render_markdown(_report())
    assert "# Phase 10 §十八 Ablation" in md
    assert "LIST_DIRECTORY" in md                  # v2 新增 goal 必须出现
    assert "0.8257" in md and "0.8700" in md       # A/B 的 exact 都渲染出来
    assert "n/a" not in md                         # 两个实验两个测试集都有数据


def test_render_markdown_marks_missing_cell_as_na():
    rep = _report()
    rep["grid"]["EXP-B"]["v2"] = {}                # 缺一格
    md = render_markdown(rep)
    assert "n/a" in md


def test_render_marks_test_set_goal_coverage():
    """测试集覆盖面必须写进报告 —— 这是"可比性"的依据。"""
    md = render_markdown(_report())
    assert "覆盖 goal" in md
    assert "data_v2/test.jsonl" in md


def test_write_ablation_report_creates_both_files(tmp_path):
    jp, mp = write_ablation_report(_report(), tmp_path)
    assert jp.exists() and mp.exists()
    data = json.loads(jp.read_text(encoding="utf-8"))
    assert data["experiments"]["EXP-A"] == "runs/a"


def test_goals_in_test_set_reads_episode_records(tmp_path):
    p = tmp_path / "t.jsonl"
    rows = [
        {"task": {"goal": "READ_FILE"}, "episode_id": "E1"},
        {"task": {"goal": "LIST_DIRECTORY"}, "episode_id": "E2"},
        {"task": {"goal": "READ_FILE"}, "episode_id": "E3"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert goals_in_test_set(p) == ["LIST_DIRECTORY", "READ_FILE"]


def test_parse_pairs_and_rejects_bad_spec():
    assert parse_pairs(["A=runs/a", "B=runs/b"], "--experiments") == {"A": "runs/a", "B": "runs/b"}
    with pytest.raises(SystemExit):
        parse_pairs(["runs/a"], "--experiments")


def test_exclusive_goals_marks_new_coverage():
    """v2 独有的 LIST_DIRECTORY 必须被标出,否则读者会把"基线 0 分"误读成"退化"。"""
    assert exclusive_goals(_report()) == {"v2": ["LIST_DIRECTORY"]}


def test_exclusive_goals_empty_when_single_test_set():
    """只有一个测试集时不存在"独有"概念,不能把所有 goal 都标成新增覆盖。"""
    rep = _report()
    rep["test_sets"] = {"v2": rep["test_sets"]["v2"]}
    rep["test_set_goals"] = {"v2": rep["test_set_goals"]["v2"]}
    rep["grid"] = {e: {"v2": cells["v2"]} for e, cells in rep["grid"].items()}
    assert exclusive_goals(rep) == {}
    assert "新增覆盖提示" not in render_markdown(rep)


def test_delta_vs_baseline_computes_overall_and_per_task():
    d = delta_vs_baseline(_report())
    assert d["baseline"] == "EXP-A"
    v2 = d["by_test"]["v2"]["EXP-B"]
    assert v2["overall"] == 0.87 and v2["overall_delta"] == round(0.87 - 0.79, 4)
    assert v2["by_task_delta"]["LIST_DIRECTORY"] == round(0.71 - 0.0, 4)
    assert v2["by_task_delta"]["READ_FILE"] == round(0.92 - 0.88, 4)


def test_delta_missing_cell_yields_none_not_crash():
    rep = _report()
    rep["grid"]["EXP-B"]["v2"] = {}                # 缺一格
    d = delta_vs_baseline(rep)
    assert d["by_test"]["v2"]["EXP-B"]["overall_delta"] is None


def test_render_includes_delta_section_and_new_coverage_note():
    md = render_markdown(_report())
    assert "相对基线" in md and "Δ exact_decision_accuracy" in md
    assert "新增覆盖提示" in md
    assert "+0.0800" in md                         # EXP-B 在 v2 上 overall +0.08
