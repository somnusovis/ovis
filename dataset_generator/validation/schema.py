"""结构校验(规范 21 节 #1-#6):JSONL 行的 schema 与决策字段检查。"""

from __future__ import annotations

from typing import Any

from dataset_generator.schema import TOOL_TARGET_TYPES, TrajectoryRecord

KNOWN_ERROR_TYPES = {
    "permission_denied", "file_not_found", "process_not_found", "not_found",
    "timeout", "invalid_target", "invalid_arguments", "tool_not_found",
}


def check_record_structure(rec: dict[str, Any]) -> list[str]:
    """规范 21 节 #1:JSON schema 正确性。返回问题列表(空 = 通过)。"""
    problems: list[str] = []
    try:
        TrajectoryRecord.model_validate(rec)
    except Exception as exc:  # noqa: BLE001 - 校验器必须吞掉一切格式错误
        return [f"schema: {str(exc)[:200]}"]

    step = rec["step"]
    if step < 0:
        problems.append("schema: negative step")

    task = rec["task"]
    if not isinstance(task, dict) or not task.get("goal"):
        problems.append("schema: task.goal missing")
    elif not isinstance(task.get("parameters"), dict):
        problems.append("schema: task.parameters must be object")

    state = rec["state"]
    ids = set()
    for e in state.get("entities", []):
        if not e.get("id") or not e.get("type"):
            problems.append("schema: state entity missing id/type")
        if e["id"] in ids:
            problems.append(f"schema: duplicate entity id in state: {e['id']}")
        ids.add(e["id"])
    for r in state.get("relations", []):
        if not (isinstance(r, list) and len(r) == 3 and all(isinstance(x, str) for x in r)):
            problems.append("schema: relation must be [source, relation, target]")

    ctx = rec["context"]
    if ctx.get("difficulty") not in ("easy", "medium", "hard"):
        problems.append("schema: context.difficulty invalid")
    if not isinstance(ctx.get("history"), list):
        problems.append("schema: context.history must be list")

    decision = rec["decision"]
    action = decision.get("action_type")
    if action == "finish":
        if decision.get("tool_id") is not None or decision.get("target_id") is not None:
            problems.append("schema: finish decision must have null tool_id/target_id")
    elif action == "tool_call":
        if not decision.get("tool_id"):
            problems.append("schema: tool_call missing tool_id")
        if not isinstance(decision.get("arguments"), dict):
            problems.append("schema: arguments must be object")
    else:
        problems.append(f"schema: bad action_type {action!r}")

    obs = rec["observation"]
    if obs.get("tool_id") != decision.get("tool_id") and action != "finish":
        problems.append("schema: observation.tool_id != decision.tool_id")
    if obs.get("success") is False:
        err = obs.get("error")
        if not isinstance(err, dict) or not err.get("type"):
            problems.append("schema: failed observation missing error.type")
        elif err.get("type") not in KNOWN_ERROR_TYPES:
            problems.append(f"schema: unknown error type {err.get('type')!r}")
        if obs.get("data") is not None:
            problems.append("schema: failed observation must have null data")
    elif obs.get("success") is True:
        if obs.get("error") is not None:
            problems.append("schema: success observation must have null error")
        if not isinstance(obs.get("data"), dict):
            problems.append("schema: success observation data must be object")

    nxt = rec["next_state"]
    if not isinstance(nxt.get("added_entities"), list) or not isinstance(nxt.get("added_relations"), list):
        problems.append("schema: next_state must contain added_entities/added_relations lists")
    return problems


def check_decision_semantics(rec: dict[str, Any], registry_tool_ids: set[str]) -> list[str]:
    """规范 21 节 #2-#6:target 存在、tool 存在、target 类型与参数匹配。"""
    problems: list[str] = []
    decision = rec["decision"]
    tool_id = decision.get("tool_id")
    state_ids = {e["id"] for e in rec["state"].get("entities", [])}
    state_types = {e["id"]: e["type"] for e in rec["state"].get("entities", [])}
    available = {t.get("tool_id") for t in rec.get("available_tools", [])}

    if decision.get("action_type") == "finish":
        if not rec.get("done"):
            problems.append("finish decision must end the episode (done=true)")
        return problems

    # #4 tool_id 是否存在
    if tool_id not in registry_tool_ids:
        problems.append(f"unknown tool_id: {tool_id}")
    if available and tool_id not in available:
        problems.append(f"tool not in available_tools: {tool_id}")

    target_id = decision.get("target_id")
    allowed_types = TOOL_TARGET_TYPES.get(tool_id, ())
    if allowed_types is None:
        if target_id is not None:
            problems.append(f"tool {tool_id} takes no target")
    else:
        # #2/#3 target 是否存在(必须在当前可见状态中)
        if target_id not in state_ids:
            problems.append(f"target not present in state: {target_id}")
        else:
            # #5 target 类型是否符合 tool
            if state_types.get(target_id) not in allowed_types:
                problems.append(
                    f"target type mismatch: {tool_id} expects {allowed_types}, got {state_types.get(target_id)}")

    # #6 arguments 是否符合 tool schema(工具声明的参数名与类型)
    spec = next((t for t in rec.get("available_tools", []) if t.get("tool_id") == tool_id), None)
    if spec is not None:
        declared = {p.get("name"): p.get("type") for p in spec.get("parameters", [])}
        type_map = {"int": int, "float": (int, float), "string": str, "bool": bool, "list": list}
        for k, v in (decision.get("arguments") or {}).items():
            if k not in declared:
                problems.append(f"unknown argument {k} for {tool_id}")
            else:
                expect = type_map.get(declared[k], str)
                if declared[k] == "bool":
                    if not isinstance(v, bool):
                        problems.append(f"argument {k} must be bool")
                elif not isinstance(v, expect):
                    problems.append(f"argument {k} must be {declared[k]}")
        for p in spec.get("parameters", []):
            name = p.get("name")
            if p.get("required") and name not in (decision.get("arguments") or {}):
                problems.append(f"missing required argument {name}")
    return problems
