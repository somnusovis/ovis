"""Phase 10 §十四/§十五 单元测试:LLM Teacher 解析/重试/降级 + Teacher Agreement。

全部使用**注入的假传输层**,不依赖网络与外部 LLM 凭证。
"""

from __future__ import annotations

import json
import re

import pytest

from ldm.core.schemas.decision import Decision
from ldm.evaluation.teacher_agreement import (
    classify_disagreement,
    compare_decisions,
    run_teacher_agreement,
)
from ldm.training.dataset.dataset import DatasetExample
from ldm.training.teacher.llm import LLMRateLimited, LLMTeacher, LLMTeacherError
from ldm.training.teacher.teacher import Teacher


def _reply(content: str):
    def transport(url, body, headers, timeout):
        return {"choices": [{"message": {"content": content}}]}

    return transport


def _reply_anthropic(text: str, thinking: str = "let me think..."):
    """Anthropic Messages 形状的响应:thinking 块在前,text 块在后。"""

    def transport(url, body, headers, timeout):
        return {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "step-5-preview",
            "content": [
                {"type": "thinking", "thinking": thinking},
                {"type": "text", "text": text},
            ],
        }

    return transport


def _ctx(goal: str = "LIST_DIRECTORY", directory: str = "/app") -> dict:
    return {
        "task": {"goal": goal, "parameters": {"directory": directory}},
        "state": {
            "entities": [{"id": "dir:1", "type": "directory",
                          "attributes": {"path": directory, "name": directory.rsplit("/", 1)[-1]}}],
            "relations": [],
        },
        "tools": ["filesystem.list", "filesystem.stat"],
        "history": [],
    }


class _FixedTeacher(Teacher):
    """固定输出教师,用于一致性度量测试。"""

    name = "fixed"

    def __init__(self, decision: dict):
        self._decision = decision

    def decide(self, context):
        return Decision.model_validate(self._decision)


# -- §十四 LLM Teacher ---------------------------------------------------------

def test_parse_decision_accepts_bare_json():
    d = LLMTeacher.parse_decision(
        '{"action_type":"tool_call","tool_id":"filesystem.list","target_id":"dir:1","arguments":{}}'
    )
    assert d.action_type == "tool_call" and d.tool_id == "filesystem.list"


def test_parse_decision_strips_markdown_fence():
    text = 'Sure:\n```json\n{"action_type":"finish","tool_id":null,"target_id":null,"arguments":{}}\n```'
    assert LLMTeacher.parse_decision(text).action_type == "finish"


def test_parse_decision_rejects_free_text():
    with pytest.raises(LLMTeacherError):
        LLMTeacher.parse_decision("I would list the directory first.")


def test_parse_decision_rejects_tool_call_without_tool():
    with pytest.raises(LLMTeacherError):
        LLMTeacher.parse_decision('{"action_type":"tool_call","tool_id":null,"arguments":{}}')


# -- Phase 10.8:payload 必须携带真实工具契约 -----------------------------------
#
# 回归护栏。修前的系统提示硬编码了 [path,pid,port,command,suffix,filename,depth,
# max_entries] 这份**契约里不存在**的参数表(契约里只有 filesystem.read 的
# offset/limit),而 payload 里的 available_tools 只是裸 tool_id 字符串 ——
# LLM 无从知道真实约定,于是产出 15 条 invalid_arguments。

def test_build_prompt_expands_bare_tool_ids_into_specs():
    payload = json.loads(LLMTeacher.build_prompt(_ctx()))
    tools = {t["tool_id"]: t for t in payload["available_tools"]}
    assert set(tools) == {"filesystem.list", "filesystem.stat"}
    # 每个条目都带上了 target 契约与参数声明
    assert tools["filesystem.list"]["target_types"] == ["directory"]
    assert tools["filesystem.stat"]["target_types"] == ["file", "directory"]
    assert tools["filesystem.list"]["parameters"] == []


def test_build_prompt_expands_global_tool_with_empty_target_types():
    ctx = _ctx()
    ctx["tools"] = ["network.sockets", "filesystem.read"]
    tools = {t["tool_id"]: t for t in json.loads(LLMTeacher.build_prompt(ctx))["available_tools"]}
    assert tools["network.sockets"]["target_types"] == []          # 禁止带 target
    assert [p["name"] for p in tools["filesystem.read"]["parameters"]] == ["offset", "limit"]


def test_build_prompt_passes_through_dict_tools():
    """条目已是 dict 时原样透传(便于调用方自带 spec)。"""
    ctx = _ctx()
    ctx["tools"] = [{"tool_id": "custom.tool", "target_types": ["file"]}]
    assert json.loads(LLMTeacher.build_prompt(ctx))["available_tools"] == ctx["tools"]


def test_system_prompt_does_not_advertise_undeclared_arguments():
    """系统提示不得再**以参数名清单的形式**列出契约外的参数 —— 那是 15 条 invalid_arguments 的直接诱因。

    注意:判据不能用裸子串。修正后的提示里有 "never put a file path where an entity id
    is required" 这类**否定式**说明,其中同样出现 `path` 字样。要判的是"有没有把契约外
    的参数名当作**可传的键**列出来",即旧版那种 `[path,pid,port,...]` 方括号清单。
    """
    from ldm.training.teacher.llm import _SYSTEM_PROMPT
    # 旧的诱导句式必须消失
    assert "keys must come from" not in _SYSTEM_PROMPT
    # 不应再出现"多个小写参数名"的方括号清单(单下标如 available_tools[i] 不算)
    assert not re.findall(r"\[[a-z_]+,[a-z_,]+\]", _SYSTEM_PROMPT), "系统提示仍在列举参数名"
    # 约定必须来自 payload 而不是提示词里写死的名单
    assert "available_tools" in _SYSTEM_PROMPT and "parameters" in _SYSTEM_PROMPT
    assert "target_types" in _SYSTEM_PROMPT


def test_decide_returns_valid_decision():
    t = LLMTeacher(protocol="openai", min_interval=0,
                   transport=_reply('{"action_type":"tool_call","tool_id":"filesystem.list",'
                                    '"target_id":"dir:1","arguments":{}}'))
    d = t.decide(_ctx())
    assert d.tool_id == "filesystem.list" and d.target_id == "dir:1"
    assert t.last_degraded is False


def test_decide_retries_then_degrades_to_fallback():
    calls = {"n": 0}

    def transport(url, body, headers, timeout):
        calls["n"] += 1
        return {"choices": [{"message": {"content": "not json at all"}}]}

    fallback = _FixedTeacher({"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}})
    t = LLMTeacher(protocol="openai", min_interval=0, transport=transport, max_retries=1, fallback=fallback)
    d = t.decide(_ctx())
    assert calls["n"] == 2                      # 首次 + 1 次重试
    assert t.last_degraded is True
    assert d.action_type == "finish"            # 降级到 fallback


def test_decide_raises_without_fallback():
    t = LLMTeacher(protocol="openai", min_interval=0, transport=_reply("nope"), max_retries=0)
    with pytest.raises(LLMTeacherError):
        t.decide(_ctx())


def test_health_check_reports_error_on_bad_transport():
    def transport(url, body, headers, timeout):
        raise LLMTeacherError("HTTP 402: quota_exceeded")

    res = LLMTeacher(min_interval=0, transport=transport).health_check()
    assert res["ok"] is False and "402" in res["error"]


# -- §十四 Anthropic Messages 协议(StepFun /step_plan 实测可用路径) ----------------

def test_anthropic_extracts_text_block_ignoring_thinking():
    """Anthropic 响应含 thinking + text 两块,必须只取 text。"""
    t = LLMTeacher(protocol="anthropic", min_interval=0,
                   transport=_reply_anthropic(
                       '{"action_type":"tool_call","tool_id":"filesystem.list",'
                       '"target_id":"dir:1","arguments":{}}',
                       thinking='{"action_type":"finish"}  <- 这是思考,不能采信'))
    d = t.decide(_ctx())
    assert d.action_type == "tool_call" and d.tool_id == "filesystem.list"
    assert t.last_degraded is False


def test_anthropic_hits_messages_endpoint_with_x_api_key():
    """必须打 {base}/v1/messages,带 x-api-key 与 anthropic-version 头。"""
    seen: dict = {}

    def transport(url, body, headers, timeout):
        seen["url"] = url
        seen["headers"] = dict(headers)
        seen["body"] = body
        return {"content": [{"type": "text", "text": '{"action_type":"finish","tool_id":null,'
                                                     '"target_id":null,"arguments":{}}'}]}

    t = LLMTeacher(protocol="anthropic", base_url="https://api.stepfun.com/step_plan",
                   api_key="sk-test", model="step-5-preview", min_interval=0, transport=transport)
    t.decide(_ctx())
    assert seen["url"] == "https://api.stepfun.com/step_plan/v1/messages"
    assert seen["headers"]["x-api-key"] == "sk-test"
    assert "anthropic-version" in seen["headers"]
    assert "Authorization" not in seen["headers"]        # anthropic 协议不用 Bearer
    assert seen["body"]["system"] and seen["body"]["messages"][0]["role"] == "user"


def test_openai_protocol_still_hits_chat_completions():
    seen: dict = {}

    def transport(url, body, headers, timeout):
        seen["url"] = url
        seen["headers"] = dict(headers)
        return {"choices": [{"message": {"content": '{"action_type":"finish","tool_id":null,'
                                                '"target_id":null,"arguments":{}}'}}]}

    t = LLMTeacher(protocol="openai", base_url="https://api.example.com/v1",
                   api_key="sk-test", min_interval=0, transport=transport)
    t.decide(_ctx())
    assert seen["url"] == "https://api.example.com/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer sk-test"


def test_anthropic_rejects_response_without_text_block():
    def transport(url, body, headers, timeout):
        return {"content": [{"type": "thinking", "thinking": "..."}]}

    t = LLMTeacher(protocol="anthropic", min_interval=0, max_retries=0, transport=transport)
    with pytest.raises(LLMTeacherError):
        t.decide(_ctx())


def test_rate_limited_backs_off_and_recovers_without_degrading():
    """429 应退避重试(不降级);第 3 次成功即返回正常 Decision。"""
    calls = {"n": 0}

    def transport(url, body, headers, timeout):
        calls["n"] += 1
        if calls["n"] < 3:
            raise LLMRateLimited("HTTP 429: rate_limited")
        return {"content": [{"type": "text", "text": '{"action_type":"tool_call",'
                                                     '"tool_id":"filesystem.list",'
                                                     '"target_id":"dir:1","arguments":{}}'}]}

    fallback = _FixedTeacher({"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}})
    t = LLMTeacher(protocol="anthropic", min_interval=0, backoff=0.0,
                   max_retries=4, fallback=fallback, transport=transport)
    d = t.decide(_ctx())
    assert calls["n"] == 3
    assert d.tool_id == "filesystem.list"      # 用的是 LLM 结果,不是 fallback
    assert t.last_rate_limited is True
    assert t.last_degraded is False            # 限流恢复 ≠ 降级


def test_rate_limited_exhausted_falls_back_and_marks_degraded():
    def transport(url, body, headers, timeout):
        raise LLMRateLimited("HTTP 429: rate_limited")

    fallback = _FixedTeacher({"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}})
    t = LLMTeacher(protocol="anthropic", min_interval=0, backoff=0.0,
                   max_retries=1, fallback=fallback, transport=transport)
    d = t.decide(_ctx())
    assert d.action_type == "finish"
    assert t.last_degraded is True and t.last_rate_limited is True


def test_unsupported_protocol_rejected():
    with pytest.raises(ValueError):
        LLMTeacher(protocol="grpc")


# -- 响应缓存(避免重复花额度 / 支持离线重算) ---------------------------------

def test_cache_avoids_second_http_call(tmp_path):
    calls = {"n": 0}

    def transport(url, body, headers, timeout):
        calls["n"] += 1
        return {"content": [{"type": "text", "text": '{"action_type":"finish","tool_id":null,'
                                                     '"target_id":null,"arguments":{}}'}]}

    cache = tmp_path / "llm_cache.jsonl"
    t = LLMTeacher(protocol="anthropic", min_interval=0, cache_path=str(cache), transport=transport)
    t.decide(_ctx())
    assert t.last_cache_hit is False
    t.decide(_ctx())                       # 同一 context -> 命中缓存
    assert t.last_cache_hit is True
    assert calls["n"] == 1                 # 只打过一次 HTTP


def test_cache_persists_across_instances(tmp_path):
    calls = {"n": 0}

    def transport(url, body, headers, timeout):
        calls["n"] += 1
        return {"content": [{"type": "text", "text": '{"action_type":"finish","tool_id":null,'
                                                     '"target_id":null,"arguments":{}}'}]}

    cache = tmp_path / "llm_cache.jsonl"
    LLMTeacher(protocol="anthropic", min_interval=0, cache_path=str(cache),
               transport=transport).decide(_ctx())
    LLMTeacher(protocol="anthropic", min_interval=0, cache_path=str(cache),
               transport=transport).decide(_ctx())
    assert calls["n"] == 1                 # 第二个实例直接读盘上的缓存


def test_cache_key_differs_by_model(tmp_path):
    calls = {"n": 0}

    def transport(url, body, headers, timeout):
        calls["n"] += 1
        return {"content": [{"type": "text", "text": '{"action_type":"finish","tool_id":null,'
                                                     '"target_id":null,"arguments":{}}'}]}

    cache = tmp_path / "llm_cache.jsonl"
    LLMTeacher(protocol="anthropic", model="m1", min_interval=0, cache_path=str(cache),
               transport=transport).decide(_ctx())
    LLMTeacher(protocol="anthropic", model="m2", min_interval=0, cache_path=str(cache),
               transport=transport).decide(_ctx())
    assert calls["n"] == 2                 # 换模型必须重新调用


# -- §十五 Teacher Agreement ---------------------------------------------------

def test_compare_decisions_fieldwise():
    a = {"action_type": "tool_call", "tool_id": "filesystem.list", "target_id": "dir:1", "arguments": {}}
    b = {"action_type": "tool_call", "tool_id": "filesystem.list", "target_id": "dir:2", "arguments": {}}
    cmp = compare_decisions(a, b)
    assert cmp["action_ok"] and cmp["tool_ok"] and not cmp["target_ok"] and not cmp["exact_ok"]


def test_agreement_identical_teachers_is_one():
    dec = {"action_type": "tool_call", "tool_id": "filesystem.list", "target_id": "dir:1", "arguments": {}}
    examples = [DatasetExample(context=_ctx(), label=dec, scenario_id=f"E{i}") for i in range(10)]
    result = run_teacher_agreement(_FixedTeacher(dec), _FixedTeacher(dec), examples, limit=10)
    assert result["exact_agreement"] == 1.0 and result["total"] == 10
    assert result["disagreement_samples"] == []


def test_agreement_reports_disagreements():
    a = {"action_type": "tool_call", "tool_id": "filesystem.list", "target_id": "dir:1", "arguments": {}}
    b = {"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}}
    examples = [DatasetExample(context=_ctx(), label=a, scenario_id=f"E{i}") for i in range(4)]
    result = run_teacher_agreement(_FixedTeacher(a), _FixedTeacher(b), examples, limit=4)
    assert result["exact_agreement"] == 0.0
    assert result["action_agreement"] == 0.0
    assert len(result["disagreement_samples"]) == 4


def test_agreement_reference_from_label_uses_dataset_label():
    """reference 模式:基准 A 取样本 label,而不是调用 teacher_a(即使 teacher_a 是错的)。"""
    label = {"action_type": "tool_call", "tool_id": "filesystem.stat", "target_id": "file:9", "arguments": {}}
    examples = [DatasetExample(context=_ctx(), label=label, scenario_id=f"E{i}") for i in range(5)]
    # teacher_a 故意给错误答案;reference 模式必须忽略它
    wrong = _FixedTeacher({"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}})
    same = _FixedTeacher(label)
    result = run_teacher_agreement(wrong, same, examples, limit=5, reference_from_label=True)
    assert result["reference"] == "dataset_label"
    assert result["exact_agreement"] == 1.0          # 与 label 完全一致
    assert result["total"] == 5


def test_agreement_reference_skips_examples_without_label():
    examples = [
        DatasetExample(context=_ctx(), label={"action_type": "finish", "tool_id": None,
                                              "target_id": None, "arguments": {}}, scenario_id="E0"),
    ]
    examples[0].label = None
    result = run_teacher_agreement(_FixedTeacher({}), _FixedTeacher({}), examples,
                                   limit=5, reference_from_label=True)
    assert result["total"] == 0 and result["exact_agreement"] is None


class _DegradingTeacher(Teacher):
    """交替返回"正确决策"与"降级决策",并如实上报 last_degraded。"""

    name = "degrading"

    def __init__(self, good: dict, bad: dict, pattern: list[bool]):
        self._good, self._bad, self._pattern = good, bad, pattern
        self._i = 0
        self.last_degraded = False

    def decide(self, context):
        deg = self._pattern[self._i % len(self._pattern)]
        self._i += 1
        self.last_degraded = deg
        return Decision.model_validate(self._bad if deg else self._good)


def test_agreement_separates_degraded_steps_from_real_disagreement():
    """降级步的决策其实是 fallback 的,不能算作 LLM 的分歧 —— 两套口径必须给出不同数。"""
    good = {"action_type": "tool_call", "tool_id": "filesystem.list", "target_id": "dir:1", "arguments": {}}
    bad = {"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}}
    examples = [DatasetExample(context=_ctx(), label=good, scenario_id=f"E{i}") for i in range(10)]
    b = _DegradingTeacher(good, bad, [False, True])          # 每两步降级一次
    result = run_teacher_agreement(_FixedTeacher(good), b, examples, limit=10)

    assert result["llm_degraded_steps"] == 5 and result["llm_degraded_rate"] == 0.5
    assert result["exact_agreement"] == 0.5                  # 混入降级步:被拉低
    assert result["non_degraded_total"] == 5
    assert result["exact_agreement_non_degraded"] == 1.0     # 只看 LLM 真实决策:完全一致


def test_disagreement_samples_carry_degraded_flag():
    good = {"action_type": "tool_call", "tool_id": "filesystem.list", "target_id": "dir:1", "arguments": {}}
    bad = {"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}}
    examples = [DatasetExample(context=_ctx(), label=good, scenario_id=f"E{i}") for i in range(2)]
    result = run_teacher_agreement(_FixedTeacher(good), _DegradingTeacher(good, bad, [True, True]),
                                   examples, limit=2, sample_disagreements=2)
    assert all(s["degraded"] is True for s in result["disagreement_samples"])


def test_classify_disagreement_separates_tool_error_from_convention():
    base = {"action_type": "tool_call", "tool_id": "network.sockets", "target_id": None, "arguments": {}}
    assert classify_disagreement(base, base) == "none"
    # 同工具、LLM 冗余复述任务参数 -> 约定问题,不是选错工具
    assert classify_disagreement(base, {**base, "arguments": {"port": 4000}}) == "args_only"
    # 同工具、目标实体写法不同
    assert classify_disagreement(base, {**base, "target_id": "machine:1"}) == "target_only"
    # 目标与参数都不同
    assert classify_disagreement(base, {**base, "target_id": "machine:1",
                                        "arguments": {"port": 4000}}) == "target_and_args"
    # 真选错工具
    assert classify_disagreement(base, {**base, "tool_id": "process.inspect"}) == "tool_mismatch"
    # action 不同
    assert classify_disagreement(base, {"action_type": "finish", "tool_id": None,
                                        "target_id": None, "arguments": {}}) == "action_mismatch"


def test_classify_finish_exact_counts_as_none_not_other():
    """两个 finish 完全一致必须归为 none —— 否则 none 计数与 exact_agreement 对不上。"""
    fin = {"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}}
    assert classify_disagreement(fin, fin) == "none"
    assert classify_disagreement(fin, {**fin, "arguments": {"note": "x"}}) == "finish_field_mismatch"


def test_classify_none_count_matches_exact_agreement():
    """回归:归因里的 none 计数必须等于 exact 计数(同一判据的两个出口)。"""
    fin = {"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}}
    call = {"action_type": "tool_call", "tool_id": "filesystem.list", "target_id": "dir:1", "arguments": {}}
    examples = [DatasetExample(context=_ctx(), label=fin, scenario_id="E0"),
                DatasetExample(context=_ctx(), label=call, scenario_id="E1")]
    b = _FixedTeacher(fin)                 # 一半 finish(一致) 一半不一致
    result = run_teacher_agreement(_FixedTeacher(fin), b, examples, limit=2)
    assert result["disagreement_kinds_non_degraded"]["none"] == round(
        result["exact_agreement_non_degraded"] * result["non_degraded_total"])


def test_agreement_reports_disagreement_kinds_only_for_non_degraded():
    """降级步的分歧来自 fallback 教师,不应进入归因统计。"""
    good = {"action_type": "tool_call", "tool_id": "network.sockets", "target_id": None, "arguments": {}}
    conv = {**good, "arguments": {"port": 4000}}      # 约定不一致(非降级)
    examples = [DatasetExample(context=_ctx(), label=good, scenario_id=f"E{i}") for i in range(4)]
    b = _DegradingTeacher(conv, {"action_type": "finish", "tool_id": None,
                                 "target_id": None, "arguments": {}}, [False, True])
    result = run_teacher_agreement(_FixedTeacher(good), b, examples, limit=4)
    kinds = result["disagreement_kinds_non_degraded"]
    assert kinds.get("args_only") == 2 and kinds.get("none", 0) == 0
    assert "action_mismatch" not in kinds                # 降级步未计入
