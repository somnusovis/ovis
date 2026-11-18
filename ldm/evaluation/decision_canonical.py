"""Phase 10.5 Teacher Alignment:Decision 归一化与三层一致性判定。

## 要解决的问题

§十五 实测发现:LLM 教师与 ground-truth 教师的"分歧"里,大量是**形式差异** ——
LLM 会把任务参数冗余复述进 `arguments`(如 `network.sockets` 带 `port=4000`)、
给全局观察工具填 `target_id`、用 `arguments.path` 代替 `target_id`。
当时的结论是"这些是约定问题,不必换教师"。

## 但证据不支持那个结论

工具注册表(`dataset_generator/tools/registry.py`)是**权威契约**,
`execute()` 在调用 handler 之前先做两道校验:

1. `_validate_arguments`:参数名必须在 ToolSpec 里声明,否则
   `invalid_arguments: unknown argument: <name>`;
2. 目标校验:工具没有 target 类型却传了 `target_id` →
   `invalid_target: tool takes no target`。

而契约里**只有 `filesystem.read` 声明了参数**(`offset` / `limit`,均可选),
其余 8 个工具声明的是 `[]`。于是上面那些"约定差异"在本环境下等于**执行失败**,
不能当作语义等价。**这正是"约定不一致"必须与"真错误"分开统计、但不能被当成无害的原因。**

## 三层判定

| 判定 | 含义 |
|---|---|
| `exact` | 原样完全相同 |
| `semantic` | 两侧都通过契约校验,且**归一化后**相同(如显式写出等于默认值的 `offset`/`limit`) |
| `wrong` | 其余,含任一侧被契约拒绝 |

## 附:两个执行器的契约漂移(已在 `runs/finding_executor_contract.md` 记录)

`ldm/environment/adapters/real_tools.py` 的 docstring 声称"错误 taxonomy 与合成环境一致",
但它**不做参数校验**、对全局工具传 target 也静默忽略,且额外接受 `arguments.path`。
即同一个 Decision 在合成环境被拒绝、在真实环境成功 —— 这条差异会直接影响
"迁移落差"的归因,必须单独处理。
"""

from __future__ import annotations

from typing import Any

from dataset_generator.schema import TOOL_TARGET_TYPES
from dataset_generator.tools.filesystem import DEFAULT_LIMIT
from dataset_generator.tools.registry import _validate_arguments, build_default_registry

# 注册表只构建一次(纯声明,无副作用)
_REGISTRY = build_default_registry()

# 显式写出等于默认值的参数:省略与写出等价(仅 filesystem.read 有可选参数)
_DEFAULTS_BY_TOOL: dict[str, dict[str, Any]] = {
    "filesystem.read": {"offset": 0, "limit": DEFAULT_LIMIT},
}


def tool_spec(tool_id: str):
    entry = _REGISTRY.get(tool_id)
    return entry[0] if entry else None


def contract_error(decision: dict[str, Any]) -> str | None:
    """该决策是否会被**合成契约**拒绝?返回错误类型,合法则返回 None。

    与 `dataset_generator.tools.registry.execute()` 的校验顺序一致:
    先参数、后目标。finish 不校验(它没有工具契约)。
    """
    action = decision.get("action_type")
    tool_id = decision.get("tool_id")
    # 与 execute() L132 的短路条件**逐字对应**:`action_type == "finish"` 或
    # `tool_id == "finish"` 都直接返回 ok,不再校验参数与目标。
    # (曾漏掉 `tool_id == "finish"` 这一支,会把执行成功的决策误判为 invalid_target。)
    if action == "finish" or tool_id == "finish":
        return None
    spec = tool_spec(tool_id or "")
    if spec is None:
        return "tool_not_found"
    err = _validate_arguments(spec, decision.get("arguments") or {})
    if err is not None:
        return "invalid_arguments"
    allowed = TOOL_TARGET_TYPES.get(tool_id)
    if allowed is None and decision.get("target_id") is not None:
        return "invalid_target"
    return None


def canonicalize(decision: dict[str, Any]) -> dict[str, Any]:
    """把 Decision 归一化为工具契约下的**规范形式**。

    只做**可证**的变换(不猜测语义):
    - finish(`action_type=="finish"` 或 `tool_id=="finish"`)-> 统一为
      `{finish, tool_id=None, target_id=None, arguments={}}`;
    - 显式写出且等于默认值的参数 -> 省略;
    - 全局工具(无 target 类型)的 `target_id` -> None;
    - `arguments` 为 None -> `{}`。

    finish 分支的依据是 `execute()` 的短路(`registry.py` L132:
    `if action_type == "finish" or tool_id == "finish": return ok("finish", {})`)——
    该分支**先于**参数与目标校验,因此 finish 上的 `target_id`/`arguments` 一律不被读取,
    清空它们是**执行等价**的,不是"洗白"。实测三种 finish 变体产出的 Observation 完全相同。

    注意:本函数**不修复非法决策**。参数名未声明的键会被 `contract_error()` 判为
    `invalid_arguments`,不能靠归一化"洗白" —— 那是把执行失败伪装成等价。
    """
    out = {
        "action_type": decision.get("action_type"),
        "tool_id": decision.get("tool_id"),
        "target_id": decision.get("target_id") or None,
        "arguments": dict(decision.get("arguments") or {}),
    }
    if out["action_type"] == "finish" or out["tool_id"] == "finish":
        return {"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}}
    tool_id = out["tool_id"] or ""
    if TOOL_TARGET_TYPES.get(tool_id) is None:
        out["target_id"] = None
    defaults = _DEFAULTS_BY_TOOL.get(tool_id) or {}
    for key, default in defaults.items():
        if out["arguments"].get(key) == default:
            out["arguments"].pop(key, None)
    return out


def agreement_3way(a: dict[str, Any], b: dict[str, Any]) -> str:
    """三层一致性:`exact` / `semantic` / `wrong`。

    先判 exact(原样相同),再判**两侧都必须通过契约**,最后比归一化形式。
    任一侧被契约拒绝 -> `wrong`(它在环境里跑不通,不是"写法不同")。
    """
    if _norm(a) == _norm(b):
        return "exact"
    if contract_error(a) is not None or contract_error(b) is not None:
        return "wrong"
    if canonicalize(a) == canonicalize(b):
        return "semantic"
    return "wrong"


def deviation_taxonomy(a: dict[str, Any], b: dict[str, Any]) -> str | None:
    """`b` 相对基准 `a` 的**偏差归因**;两者执行等价(exact/semantic)则返回 None。

    范围刻意覆盖**所有 `wrong` 对**,而不只是被契约拒绝的那些。原因:`finish` 不受契约
    校验,所以"该调工具却提前 finish"是**契约合法但严重错误**,只盯着 `contract_error`
    会把它整类漏掉 —— 而这恰是决定"教师示范能否入训练集"的关键一档。

    分类(按处置方式分组):

    | 归因 | 处置 |
    |---|---|
    | `args_only` 工具与目标都对,仅参数不同(含多带未声明参数) | **纯约定**,提示词/后处理可修 |
    | `target_wrong` 工具对但目标不同(全局工具多带 target、或该有 target 却丢了) | 约定为主,需提示词约束 |
    | `action_wrong` action_type 不同(含提前 finish) | 语义错误,需训练 |
    | `tool_wrong` 工具选错(目标一致) | 能力缺失,需训练 |
    | `tool_and_target_wrong` 工具与目标都错 | 能力缺失,需训练 |
    | `baseline_invalid` 基准自身违规 | 归因无意义,应视为数据问题 |
    """
    if agreement_3way(a, b) != "wrong":
        return None
    if contract_error(a) is not None:
        return "baseline_invalid"
    if a.get("action_type") != b.get("action_type"):
        return "action_wrong"
    tool_ok = (a.get("tool_id") if a.get("action_type") == "tool_call" else None) == \
              (b.get("tool_id") if b.get("action_type") == "tool_call" else None)
    target_ok = (a.get("target_id") or None) == (b.get("target_id") or None)
    if tool_ok and target_ok:
        return "args_only"
    if tool_ok:
        return "target_wrong"
    if target_ok:
        return "tool_wrong"
    return "tool_and_target_wrong"


def _norm(d: dict[str, Any]) -> dict[str, Any]:
    return {
        "action_type": d.get("action_type"),
        "tool_id": d.get("tool_id"),
        "target_id": d.get("target_id") or None,
        "arguments": dict(d.get("arguments") or {}),
    }


def summarize_steps(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """对 §十五 报告里的 `steps`(每步含 a/b/degraded)重算三层一致性。

    只统计非降级步 —— 降级步的决策来自 fallback 教师,不是 LLM 的决策。
    """
    counts = {"exact": 0, "semantic": 0, "wrong": 0}
    by_task: dict[str, dict[str, int]] = {}
    contract_violations: dict[str, int] = {}
    taxonomy: dict[str, int] = {}
    total = 0
    for s in steps:
        if s.get("degraded"):
            continue
        a, b = s.get("a") or {}, s.get("b") or {}
        verdict = agreement_3way(a, b)
        counts[verdict] += 1
        total += 1
        for side, d in (("gt", a), ("llm", b)):
            err = contract_error(d)
            if err is not None:
                contract_violations[f"{side}:{err}"] = contract_violations.get(f"{side}:{err}", 0) + 1
        # 偏差归因:区分"纯约定"(可修)与"真选错"(要靠训练),这决定 LLM 示范能否入训练集
        kind = deviation_taxonomy(a, b)
        if kind is not None:
            taxonomy[kind] = taxonomy.get(kind, 0) + 1
        slot = by_task.setdefault(s.get("goal", ""), {"total": 0, "exact": 0, "semantic": 0, "wrong": 0})
        slot["total"] += 1
        slot[verdict] += 1

    def rate(k: str) -> float | None:
        return round(counts[k] / total, 4) if total else None

    return {
        "total": total,
        "exact": counts["exact"],
        "semantic": counts["semantic"],
        "wrong": counts["wrong"],
        "exact_agreement": rate("exact"),
        "semantic_agreement": rate("semantic"),
        "wrong_rate": rate("wrong"),
        # "可接受率" = 完全一致 + 语义等价(即:LLM 决策在环境里可跑且与 GT 同效)
        "acceptable_rate": round((counts["exact"] + counts["semantic"]) / total, 4) if total else None,
        "contract_violations": dict(sorted(contract_violations.items())),
        # 偏差归因分布(覆盖全部 wrong 步,含"契约合法但提前 finish"这类契约查不出的错)。
        # args_only / target_wrong 占比高 => 靠提示词/后处理可救;
        # action_wrong / tool_wrong / tool_and_target_wrong 占比高 => 靠约定救不了,只能靠训练。
        "deviation_taxonomy": dict(sorted(taxonomy.items())),
        "by_task": {
            t: {"total": v["total"], "exact": v["exact"], "semantic": v["semantic"], "wrong": v["wrong"],
                "acceptable_rate": round((v["exact"] + v["semantic"]) / v["total"], 4) if v["total"] else None}
            for t, v in sorted(by_task.items())
        },
    }
