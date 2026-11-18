"""动作验证器(方案 3.6 / 8 节):校验 Decision 的合法性、参数、权限与目标。"""

from __future__ import annotations

from typing import Iterable

from ldm.core.schemas.decision import Decision, ValidationResult
from ldm.core.schemas.tool_spec import ToolSpec
from ldm.tools.capability import normalize_permissions
from ldm.tools.registry import ToolRegistry
from ldm.world.entity import entity_id_to_path
from ldm.world.manager import StateManager

# ToolParam.type -> 允许的 Python 类型
_TYPE_CHECKS: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "int": (int,),
    "float": (int, float),
    "bool": (bool,),
    "list": (list, tuple),
}

# 文件系统工具的 target/参数路径必须落在这些实体类型上
_FS_TOOL_IDS = ("filesystem.read", "filesystem.list")


class Validator:
    """按检查列表校验决策:工具存在 → 参数合法 → 权限满足 → 目标存在。

    失败时返回 ValidationResult(ok=False, code=..., reason=...),
    错误码:TOOL_NOT_FOUND / INVALID_PARAMS / PERMISSION_DENIED /
    INVALID_TARGET / PATH_FORBIDDEN / INVALID_ACTION。
    """

    def __init__(
        self,
        registry: ToolRegistry,
        granted_permissions: Iterable[str] = (),
        state_manager: StateManager | None = None,
    ):
        self.registry = registry
        self.granted = normalize_permissions(granted_permissions)
        self.state = state_manager

    def validate(self, decision: Decision) -> ValidationResult:
        if decision.action_type == "finish":
            return ValidationResult(ok=True)
        if decision.action_type != "tool_call":
            return ValidationResult(ok=False, code="INVALID_ACTION", reason=f"unknown action_type: {decision.action_type}")

        # 1. 工具合法性
        if not decision.tool_id:
            return ValidationResult(ok=False, code="INVALID_PARAMS", reason="tool_id is required for tool_call")
        if not self.registry.has_tool(decision.tool_id):
            return ValidationResult(ok=False, code="TOOL_NOT_FOUND", reason=f"tool not registered: {decision.tool_id}")

        spec: ToolSpec = self.registry.get_tool(decision.tool_id)

        # 2. 参数合法性(类型 + 必填)
        ok, reason = self._check_params(spec, decision.arguments or {})
        if not ok:
            return ValidationResult(ok=False, code="INVALID_PARAMS", reason=reason)

        # 3. 权限校验
        missing = set(spec.permissions) - self.granted
        if missing:
            return ValidationResult(
                ok=False,
                code="PERMISSION_DENIED",
                reason=f"tool '{spec.tool_id}' requires permissions {sorted(spec.permissions)}, missing {sorted(missing)}",
            )

        # 4. 目标合法性
        ok, reason = self._check_target(spec, decision)
        if not ok:
            return ValidationResult(ok=False, code=reason[0], reason=reason[1])

        return ValidationResult(ok=True)

    # -- 子检查 ---------------------------------------------------------------

    def _check_params(self, spec: ToolSpec, arguments: dict) -> tuple[bool, str | None]:
        for param in spec.parameters:
            if param.name not in arguments:
                if param.required:
                    return False, f"missing required argument '{param.name}' for {spec.tool_id}"
                continue
            expected = _TYPE_CHECKS.get(param.type)
            if expected is None:
                continue
            value = arguments[param.name]
            if isinstance(value, bool) and bool not in expected:
                # Python 中 bool 是 int 子类,显式排除
                return False, f"argument '{param.name}' expects {param.type}, got bool"
            if not isinstance(value, expected):
                return False, f"argument '{param.name}' expects {param.type}, got {type(value).__name__}"
        # 未声明的参数一律拒绝,防止越权注入
        declared = {p.name for p in spec.parameters}
        for name in arguments:
            if name not in declared:
                return False, f"undeclared argument '{name}' for {spec.tool_id}"
        return True, None

    def _check_target(self, spec: ToolSpec, decision: Decision) -> tuple[bool, tuple[str, str] | None]:
        target = decision.target_id
        if not target:
            return True, None
        if self.state is None:
            return True, None
        entity = self.state.get_entity(target)
        if entity is None:
            return False, ("INVALID_TARGET", f"target entity not found in world state: {target}")
        if spec.tool_id in _FS_TOOL_IDS and entity.type not in ("file", "directory"):
            return False, ("INVALID_TARGET", f"{spec.tool_id} expects a file/directory target, got type '{entity.type}'")
        # 通用目标类型约束（`ToolSpec.target_types`，空列表 = 不约束）。
        # 纯加法：现有工具没声明这个字段 → 行为一个字节不变。
        if spec.target_types and entity.type not in spec.target_types:
            return False, ("INVALID_TARGET",
                           f"{spec.tool_id} expects target type in {list(spec.target_types)}, "
                           f"got type '{entity.type}'")
        path = entity_id_to_path(target) or (decision.arguments or {}).get("path")
        if spec.tool_id in _FS_TOOL_IDS and path:
            from ldm.executor.sandbox import PathForbidden, check_path

            try:
                check_path(path)
            except PathForbidden as exc:
                return False, ("PATH_FORBIDDEN", str(exc))
        return True, None
