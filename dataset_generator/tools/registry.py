"""模拟工具执行器(规范 6 节):Decision + SyntheticWorld -> Observation。

工具不依赖任何模型/教师:执行只看世界事实。错误语义:
permission_denied / file_not_found / process_not_found / invalid_target /
timeout / invalid_arguments / tool_not_found。
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from ldm.core.schemas.tool_spec import ToolParam, ToolSpec

from dataset_generator.schema import SimObservation, TOOL_TARGET_TYPES
from dataset_generator.world.state import KnownView, SyntheticWorld

Handler = Callable[[SyntheticWorld, KnownView, dict[str, Any], str], SimObservation]

# 观察不到的实体按类型映射 not-found 错误
_NOT_FOUND_BY_TYPE = {
    "process": "process_not_found",
    "file": "file_not_found",
    "directory": "file_not_found",
}


def _spec(tool_id: str, description: str, params: list[ToolParam], permissions: list[str], risk: str = "low") -> ToolSpec:
    return ToolSpec(tool_id=tool_id, description=description, parameters=params, permissions=permissions, risk_level=risk)


def build_default_registry() -> dict[str, tuple[ToolSpec, Handler]]:
    """全部模拟工具的注册表:tool_id -> (ToolSpec, handler)。"""
    from dataset_generator.tools import filesystem as fs
    from dataset_generator.tools import network as net
    from dataset_generator.tools import process as proc
    from dataset_generator.tools import runtime as rt

    registry: dict[str, tuple[ToolSpec, Handler]] = {
        "filesystem.list": (
            _spec("filesystem.list", "List entries of a directory with entity ids.", [], ["read"]),
            fs.tool_list,
        ),
        "filesystem.stat": (
            _spec("filesystem.stat", "Show file/dir attributes: size, mode, owner.", [], ["read"]),
            fs.tool_stat,
        ),
        "filesystem.read": (
            _spec(
                "filesystem.read",
                "Read file content slice by offset/limit.",
                [
                    ToolParam(name="offset", type="int", description="char offset to read from", required=False),
                    ToolParam(name="limit", type="int", description="max chars to read", required=False),
                ],
                ["read"],
            ),
            fs.tool_read,
        ),
        "process.list": (
            _spec("process.list", "List processes: pid, name, user, state.", [], ["read"]),
            proc.tool_list,
        ),
        "process.inspect": (
            _spec("process.inspect", "Inspect a process: exe, cwd, open files.", [], ["read"]),
            proc.tool_inspect,
        ),
        "network.sockets": (
            _spec("network.sockets", "List sockets with owning process ids.", [], ["read"]),
            net.tool_sockets,
        ),
        "network.interfaces": (
            _spec("network.interfaces", "List network interfaces and IPs.", [], ["read"]),
            net.tool_interfaces,
        ),
        "runtime.list": (
            _spec("runtime.list", "List runtimes: name, version, path.", [], ["read"]),
            rt.tool_runtime_list,
        ),
        "service.list": (
            _spec("service.list", "List services with owning process.", [], ["read"]),
            rt.tool_service_list,
        ),
        "finish": (
            _spec("finish", "Finish when the goal is achieved.", [], []),
            rt.tool_finish,
        ),
    }
    return registry


def spec_list(registry: dict[str, tuple[ToolSpec, Handler]]) -> list[dict[str, Any]]:
    """available_tools 序列化(规范 6 节格式 + **target 契约**)。

    `target_types` 是**执行器强制**的契约(`execute()` 用 `TOOL_TARGET_TYPES` 校验):
    非空 = 必须给 `target_id`,且目标实体的类型必须命中该元组;空列表 = 禁止带 `target_id`。

    加这一字段的原因(见 `runs/phase10_llm_teacher.md` §十五 关键更正):原格式只暴露
    `parameters`,**不暴露 target 要求**。LLM 教师因此无从得知哪些工具需要 target、
    需要什么类型,于是系统性地产出两类违约 —— 给全局观察工具臆造 `target_id`
    (`machine:1`),以及用 `arguments.path` 代替 `target_id`。字段**从注册表派生**,
    不会与 `TOOL_TARGET_TYPES` 漂移。

    兼容性:训练侧 `DatasetLoader` 只取 `tool_id`(`ldm/training/dataset/loader.py`),
    校验侧只读 `tool_id`/`parameters`,故本字段是**纯增量**,不影响模型输入维度。
    """
    return [
        {
            "tool_id": spec.tool_id,
            "description": spec.description,
            "parameters": [p.model_dump() for p in spec.parameters],
            "target_types": list(TOOL_TARGET_TYPES.get(spec.tool_id) or ()),
            "permissions": spec.permissions,
            "risk_level": spec.risk_level,
        }
        for spec, _ in registry.values()
    ]


def _validate_arguments(spec: ToolSpec, arguments: dict[str, Any]) -> Optional[SimObservation]:
    type_map = {"int": int, "float": (int, float), "string": str, "bool": bool, "list": list}
    declared = {p.name: p for p in spec.parameters}
    for name, value in (arguments or {}).items():
        p = declared.get(name)
        if p is None:
            return SimObservation.fail(spec.tool_id, "invalid_arguments", detail=f"unknown argument: {name}")
        expected = type_map.get(p.type, str)
        if p.type == "bool" and not isinstance(value, bool):
            return SimObservation.fail(spec.tool_id, "invalid_arguments", detail=f"{name} must be bool")
        if p.type != "bool" and not isinstance(value, expected):
            return SimObservation.fail(spec.tool_id, "invalid_arguments", detail=f"{name} must be {p.type}")
    for name, p in declared.items():
        if p.required and name not in (arguments or {}):
            return SimObservation.fail(spec.tool_id, "invalid_arguments", detail=f"missing argument: {name}")
    return None


def execute(
    registry: dict[str, tuple[ToolSpec, Handler]],
    world: SyntheticWorld,
    view: KnownView,
    decision: dict[str, Any],
    agent_user: str,
) -> SimObservation:
    """执行一个结构化 Decision,返回 Observation(规范 6/9 节)。"""
    tool_id = decision.get("tool_id")
    if decision.get("action_type") == "finish" or tool_id == "finish":
        return SimObservation.ok("finish", {})
    entry = registry.get(tool_id or "")
    if entry is None:
        return SimObservation.fail(tool_id or "", "tool_not_found", decision.get("target_id"), "unknown tool")
    spec, handler = entry

    args_err = _validate_arguments(spec, decision.get("arguments") or {})
    if args_err is not None:
        return args_err

    target_id = decision.get("target_id")
    allowed_types = TOOL_TARGET_TYPES.get(tool_id)
    if allowed_types is None:
        if target_id is not None:
            return SimObservation.fail(tool_id, "invalid_target", target_id, "tool takes no target")
    else:
        if not target_id:
            return SimObservation.fail(tool_id, "invalid_target", None, "missing target_id")
        entity = world.get(target_id)
        if entity is None:
            err_type = _NOT_FOUND_BY_TYPE.get(str(target_id).split(":", 1)[0], "not_found")
            return SimObservation.fail(tool_id, err_type, target_id, "no such entity")
        if entity.type not in allowed_types:
            return SimObservation.fail(tool_id, "invalid_target", target_id,
                                       f"{tool_id} expects {'/'.join(allowed_types)}, got {entity.type}")

    return handler(world, view, decision, agent_user)
