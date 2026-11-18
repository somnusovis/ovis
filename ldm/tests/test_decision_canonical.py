"""Phase 10.5 Teacher Alignment 测试:契约校验、归一化、三层一致性。

全部离线,不加载 torch、不依赖网络。
"""

from __future__ import annotations

from ldm.evaluation.decision_canonical import (
    agreement_3way,
    canonicalize,
    contract_error,
    summarize_steps,
    deviation_taxonomy,
)


def _call(tool: str, target=None, args=None) -> dict:
    return {"action_type": "tool_call", "tool_id": tool, "target_id": target, "arguments": args or {}}


def _finish(target=None, args=None) -> dict:
    return {"action_type": "finish", "tool_id": None, "target_id": target, "arguments": args or {}}


# -- 契约校验(与 dataset_generator.tools.registry.execute 同序) ------------------

def test_gt_style_decisions_are_contract_clean():
    assert contract_error(_call("network.sockets")) is None
    assert contract_error(_call("filesystem.list", target="dir:1")) is None
    assert contract_error(_call("process.inspect", target="proc:1")) is None
    assert contract_error(_call("filesystem.read", target="file:1", args={"offset": 0, "limit": 4096})) is None
    assert contract_error(_finish()) is None


def test_undeclared_argument_is_rejected():
    """只有 filesystem.read 声明了参数;给 network.sockets 带 port 会被直接拒绝。"""
    assert contract_error(_call("network.sockets", args={"port": 4000})) == "invalid_arguments"
    assert contract_error(_call("filesystem.list", target="dir:1", args={"path": "/x"})) == "invalid_arguments"
    assert contract_error(_call("process.inspect", target="proc:1", args={"pid": 9})) == "invalid_arguments"


def test_target_on_global_tool_is_rejected():
    """全局观察工具没有 target 类型,传 target_id -> invalid_target。"""
    assert contract_error(_call("network.sockets", target="machine:1")) == "invalid_target"
    assert contract_error(_call("process.list", target="machine:1")) == "invalid_target"


def test_unknown_tool_is_rejected():
    assert contract_error(_call("filesystem.delete", target="file:1")) == "tool_not_found"


def test_finish_is_not_contract_checked():
    assert contract_error(_finish(target="proc:1", args={"port": 80})) is None


# -- 归一化 -------------------------------------------------------------------

def test_canonicalize_drops_default_read_args():
    a = canonicalize(_call("filesystem.read", target="file:1", args={"offset": 0, "limit": 4096}))
    b = canonicalize(_call("filesystem.read", target="file:1"))
    assert a == b and a["arguments"] == {}


def test_canonicalize_keeps_non_default_read_args():
    a = canonicalize(_call("filesystem.read", target="file:1", args={"offset": 4096}))
    assert a["arguments"] == {"offset": 4096}          # 非默认,不能丢


def test_canonicalize_clears_target_on_global_tool():
    assert canonicalize(_call("network.sockets", target="machine:1"))["target_id"] is None


def test_canonicalize_does_not_launder_illegal_arguments():
    """归一化**不能**把非法参数洗白 —— 否则会把执行失败伪装成等价。"""
    c = canonicalize(_call("network.sockets", args={"port": 4000}))
    assert c["arguments"] == {"port": 4000}
    assert contract_error(c) == "invalid_arguments"


# -- finish 的执行等价性(Phase 10.8 修正) -------------------------------------
#
# execute() L132 的短路条件是 `action_type == "finish" or tool_id == "finish"`,
# 该分支**先于**参数/目标校验,所以 finish 上的 target_id 与 arguments 根本不被读取。
# 实测三种 finish 变体产出的 Observation 完全相同 —— 因此把它们归一化是**可证**的,
# 不是"洗白"。修正前 canonicalize 只清 tool_id 不清 target_id,导致 `finish + target_id`
# 被判 wrong,把 2 条本该等价的对错记成了 LLM 的错。

def test_canonicalize_clears_finish_target_and_args():
    c = canonicalize(_finish(target="proc:5682", args={"port": 80}))
    assert c == {"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}}


def test_finish_target_is_execution_equivalent():
    assert agreement_3way(_finish(), _finish(target="proc:5682")) == "semantic"


def test_finish_via_tool_id_is_execution_equivalent():
    """`tool_call` + `tool_id="finish"` 与 `action_type="finish"` 走同一短路分支。"""
    via_tool = {"action_type": "tool_call", "tool_id": "finish",
                "target_id": "dir:1", "arguments": {}}
    assert contract_error(via_tool) is None
    assert agreement_3way(via_tool, _finish()) == "semantic"


def test_finish_equivalence_reaches_summary():
    """端到端:`finish + target_id` 在汇总里应计为 semantic,而不是 wrong。"""
    r = summarize_steps([
        {"goal": "G", "degraded": False, "a": _finish(), "b": _finish(target="proc:1")},
    ])
    assert r["exact"] == 0 and r["semantic"] == 1 and r["wrong"] == 0
    assert r["acceptable_rate"] == 1.0
    assert r["deviation_taxonomy"] == {}          # 执行等价 -> 不产生归因
    assert r["contract_violations"] == {}         # finish 不受契约校验


# -- 三层一致性 ---------------------------------------------------------------

def test_agreement_exact():
    d = _call("filesystem.list", target="dir:1")
    assert agreement_3way(d, dict(d)) == "exact"


def test_agreement_semantic_on_equivalent_defaults():
    a = _call("filesystem.read", target="file:1")
    b = _call("filesystem.read", target="file:1", args={"offset": 0, "limit": 4096})
    assert agreement_3way(a, b) == "semantic"


def test_agreement_wrong_when_llm_violates_contract():
    """LLM 冗余复述参数 -> 契约拒绝 -> wrong,不是 semantic。"""
    gt = _call("network.sockets")
    llm = _call("network.sockets", target="machine:1", args={"port": 3000})
    assert agreement_3way(gt, llm) == "wrong"


def test_agreement_wrong_on_different_tool():
    assert agreement_3way(_call("process.inspect", target="proc:1"), _call("network.sockets")) == "wrong"


def test_agreement_exact_on_identical_finish():
    assert agreement_3way(_finish(), _finish()) == "exact"


# -- 违规归因(决定 LLM 示范能否入训练集) -------------------------------------

def test_taxonomy_none_when_decision_is_legal():
    assert deviation_taxonomy(_call("network.sockets"), _call("network.sockets")) is None


def test_taxonomy_args_only_when_tool_and_target_match():
    """工具+目标都对,只是多带未声明参数 -> 纯约定问题,提示词可修。"""
    gt = _call("network.sockets")
    llm = _call("network.sockets", args={"port": 4000})
    assert deviation_taxonomy(gt, llm) == "args_only"


def test_taxonomy_target_wrong_when_global_tool_carries_target():
    gt = _call("process.list")
    llm = _call("process.list", target="machine:1")
    assert deviation_taxonomy(gt, llm) == "target_wrong"


def test_taxonomy_target_wrong_when_target_dropped():
    """该有 target 却丢了(path 塞进 arguments 的典型后果)。"""
    gt = _call("filesystem.list", target="dir:1")
    llm = _call("filesystem.list", args={"path": "/data"})
    assert deviation_taxonomy(gt, llm) == "target_wrong"


def test_taxonomy_tool_wrong_when_target_matches():
    gt = _call("filesystem.list", target="dir:1")
    llm = _call("filesystem.read", target="dir:1", args={"path": "/x"})
    assert deviation_taxonomy(gt, llm) == "tool_wrong"


def test_taxonomy_tool_and_target_wrong():
    gt = _call("filesystem.list", target="dir:1")
    llm = _call("filesystem.read", target="file:9", args={"path": "/x"})
    assert deviation_taxonomy(gt, llm) == "tool_and_target_wrong"


def test_taxonomy_action_wrong():
    gt = _call("filesystem.list", target="dir:1")
    llm = _finish(args={"port": 1})
    assert deviation_taxonomy(gt, llm) == "action_wrong"


def test_taxonomy_baseline_invalid_short_circuits():
    """基准自身违规时归因无意义 -> baseline_invalid(应视为数据问题)。"""
    gt = _call("network.sockets", args={"port": 1})
    llm = _call("network.sockets", args={"port": 2})
    assert deviation_taxonomy(gt, llm) == "baseline_invalid"


# -- 汇总 ---------------------------------------------------------------------

def test_summarize_steps_skips_degraded_and_counts_violations():
    steps = [
        {"goal": "G", "degraded": False, "a": _call("network.sockets"), "b": _call("network.sockets")},
        {"goal": "G", "degraded": False, "a": _call("network.sockets"),
         "b": _call("network.sockets", args={"port": 1})},
        {"goal": "G", "degraded": True, "a": _call("runtime.list"), "b": _finish()},
    ]
    r = summarize_steps(steps)
    assert r["total"] == 2                       # 降级步不计
    assert r["exact"] == 1 and r["wrong"] == 1 and r["semantic"] == 0
    assert r["acceptable_rate"] == 0.5
    assert r["contract_violations"] == {"llm:invalid_arguments": 1}
    assert r["deviation_taxonomy"] == {"args_only": 1}   # 工具+目标都对,只是多带参数


def test_summarize_empty_is_safe():
    r = summarize_steps([])
    assert r["total"] == 0 and r["exact_agreement"] is None and r["acceptable_rate"] is None
