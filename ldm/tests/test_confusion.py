"""Phase 10.6 混淆矩阵测试:纯函数,不加载 torch、不依赖网络。"""

from __future__ import annotations

import json

from ldm.evaluation.confusion import (
    build_confusion,
    render_markdown,
    write_confusion_report,
)


def _call(tool: str, target=None, args=None) -> dict:
    return {"action_type": "tool_call", "tool_id": tool, "target_id": target, "arguments": args or {}}


def _finish() -> dict:
    return {"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}}


def _step(expected: dict, predicted: dict, task: str = "READ_FILE", exact_ok: bool | None = None) -> dict:
    if exact_ok is None:
        exact_ok = expected == predicted
    return {"expected": expected, "predicted": predicted, "task": task, "exact_ok": exact_ok}


# -- action / tool 矩阵 -------------------------------------------------------

def test_action_matrix_counts_finish_vs_tool_call():
    steps = [
        _step(_call("filesystem.list", "dir:1"), _call("filesystem.list", "dir:1")),
        _step(_call("filesystem.list", "dir:1"), _finish()),          # premature finish
        _step(_finish(), _call("filesystem.list", "dir:1")),          # unnecessary call
    ]
    r = build_confusion(steps)
    m = r["action"]["matrix"]
    assert m["tool_call"]["tool_call"] == 1
    assert m["tool_call"]["finish"] == 1
    assert m["finish"]["tool_call"] == 1
    assert r["action"]["accuracy"] == round(1 / 3, 4)


def test_finish_folds_into_tool_matrix():
    """提前 finish 必须落在 tool 矩阵的 `finish` 列,不能被拆到别处。"""
    steps = [_step(_call("process.inspect", "proc:1"), _finish())]
    r = build_confusion(steps)
    assert r["tool"]["matrix"]["process.inspect"]["finish"] == 1
    assert r["tool"]["top_confusions"] == [
        {"true": "process.inspect", "predicted": "finish", "count": 1}]


def test_top_confusions_excludes_diagonal_and_sorts():
    steps = [
        _step(_call("filesystem.list", "dir:1"), _call("filesystem.list", "dir:1")),
        _step(_call("a.b", None), _call("c.d", None)),
        _step(_call("a.b", None), _call("c.d", None)),
        _step(_call("a.b", None), _call("e.f", None)),
    ]
    top = build_confusion(steps)["tool"]["top_confusions"]
    assert top[0] == {"true": "a.b", "predicted": "c.d", "count": 2}
    assert all(c["true"] != c["predicted"] for c in top)


# -- target 层 ----------------------------------------------------------------

def test_target_breakdown_separates_three_failure_modes():
    steps = [
        _step(_call("filesystem.list", "dir:1"), _call("filesystem.list", "dir:1")),   # correct
        _step(_call("filesystem.list", "dir:1"), _call("filesystem.list", "dir:2")),   # wrong_entity
        _step(_call("filesystem.list", "dir:1"), _call("filesystem.list", None)),      # predicted_none
        _step(_call("process.list", None), _call("process.list", "machine:1")),        # spurious
    ]
    t = build_confusion(steps)["target"]
    assert t == {"correct": 1, "wrong_entity": 1, "predicted_none": 1, "spurious_target": 1}


def test_target_ignores_steps_with_wrong_tool():
    """工具选错的步不进 target 统计,否则归因串味(键仍在,但全 0)。"""
    steps = [_step(_call("filesystem.list", "dir:1"), _call("filesystem.read", "file:9"))]
    assert build_confusion(steps)["target"] == {
        "correct": 0, "wrong_entity": 0, "predicted_none": 0, "spurious_target": 0}


# -- arguments 层 -------------------------------------------------------------

def test_args_semantic_only_not_counted_as_wrong():
    """显式写出默认值 -> 归一化后相同 -> semantic_only,不是 wrong。"""
    steps = [_step(_call("filesystem.read", "file:1"),
                   _call("filesystem.read", "file:1", {"offset": 0, "limit": 4096}))]
    a = build_confusion(steps)["arguments"]
    assert a["semantic_only"] == 1 and a["wrong"] == 0 and a["correct"] == 0


def test_args_non_default_difference_is_wrong():
    steps = [_step(_call("filesystem.read", "file:1", {"offset": 0, "limit": 4096}),
                   _call("filesystem.read", "file:1", {"offset": 0, "limit": 2048}))]
    a = build_confusion(steps)["arguments"]
    assert a["wrong"] == 1 and a["semantic_only"] == 0


def test_read_offset_split_first_vs_continuation():
    steps = [
        _step(_call("filesystem.read", "file:1", {"offset": 0, "limit": 4096}),
              _call("filesystem.read", "file:1", {"offset": 0, "limit": 4096})),
        _step(_call("filesystem.read", "file:1", {"offset": 4096, "limit": 4096}),
              _call("filesystem.read", "file:1", {"offset": 0, "limit": 4096})),   # 续读失败
    ]
    ro = build_confusion(steps)["arguments"]["read_offset"]
    assert ro["first_read"] == {"correct_offset": 1, "total": 1, "rate": 1.0}
    assert ro["continuation"] == {"correct_offset": 0, "total": 1, "rate": 0.0}


def test_args_ignores_steps_with_wrong_target():
    steps = [_step(_call("filesystem.list", "dir:1"), _call("filesystem.list", "dir:2"))]
    a = build_confusion(steps)["arguments"]
    assert a["correct"] == 0 and a["wrong"] == 0


# -- finish / contract --------------------------------------------------------

def test_finish_breakdown():
    steps = [
        _step(_finish(), _finish()),
        _step(_call("filesystem.list", "dir:1"), _finish()),
        _step(_finish(), _call("filesystem.list", "dir:1")),
    ]
    f = build_confusion(steps)["finish"]
    assert f == {"both_finish": 1, "premature_finish": 1, "unnecessary_call": 1}


def test_contract_breakdown_flags_predicted_violations_only():
    steps = [
        _step(_call("network.sockets"), _call("network.sockets", args={"port": 4000})),
    ]
    c = build_confusion(steps)["contract"]
    assert c["predicted"] == {"pred:invalid_arguments": 1}
    assert c["label"] == {}


# -- 渲染 / 落盘 --------------------------------------------------------------

def test_render_markdown_has_all_sections_and_bold_diagonal():
    steps = [_step(_call("filesystem.list", "dir:1"), _call("filesystem.list", "dir:1")),
             _step(_call("filesystem.list", "dir:1"), _call("filesystem.read", "file:1"))]
    md = render_markdown(build_confusion(steps))
    for sec in ("## 1. action_type", "## 2. tool_id", "## 3. target_id",
                "## 4. arguments", "## 5. finish", "## 6. 工具契约违规", "## 7. 逐任务"):
        assert sec in md
    assert "**1**" in md          # 对角线加粗


def test_write_confusion_report_creates_both_files(tmp_path):
    steps = [_step(_call("filesystem.list", "dir:1"), _call("filesystem.list", "dir:1"))]
    jp, mp = write_confusion_report(build_confusion(steps), tmp_path)
    assert jp.exists() and mp.exists()
    assert json.loads(jp.read_text(encoding="utf-8"))["n_steps"] == 1


def test_empty_steps_is_safe():
    r = build_confusion([])
    assert r["n_steps"] == 0 and r["action"]["accuracy"] is None
    assert render_markdown(r)          # 不抛异常
