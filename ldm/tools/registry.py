"""ToolRegistry:扫描插件目录,加载 manifest.json,注册 ToolSpec + handler(方案 5 节)。

新增工具只需放入插件目录并声明 manifest,核心代码无须修改。
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from pathlib import Path
from typing import Any, Callable

from ldm.core.logging_utils import get_json_logger, log_json
from ldm.core.schemas.tool_spec import ToolParam, ToolSpec
from ldm.tools import capability

logger = get_json_logger("ldm.tools")

PLUGINS_DIR = Path(__file__).parent / "plugins"

# JSON Schema type -> ToolParam.type
_JSON_TYPE_MAP = {
    "string": "string",
    "integer": "int",
    "number": "float",
    "boolean": "bool",
    "array": "list",
}


def _params_from_json_schema(schema: dict[str, Any]) -> list[ToolParam]:
    properties = schema.get("properties", {}) or {}
    required = set(schema.get("required", []) or [])
    params: list[ToolParam] = []
    for name, prop in properties.items():
        params.append(
            ToolParam(
                name=name,
                type=_JSON_TYPE_MAP.get(prop.get("type", "string"), "string"),
                description=prop.get("description", ""),
                required=name in required,
            )
        )
    return params


class ToolRegistry:
    """统一工具目录:tool_id -> (ToolSpec, handler)。"""

    def __init__(self) -> None:
        self._tools: dict[str, tuple[ToolSpec, Callable[..., dict]]] = {}

    # -- 注册/注销(方案 5 节 API 示例) ------------------------------------
    def register(self, spec: ToolSpec, handler: Callable[..., dict], force: bool = False) -> None:
        """注册工具。force=True 用于场景模拟时覆盖已注册插件的 handler
        (训练数据生成器以假工具响应构造可控环境),不影响常规注册的防重保护。"""
        if spec.tool_id in self._tools and not force:
            raise ValueError(f"tool already registered: {spec.tool_id}")
        self._tools[spec.tool_id] = (spec, handler)
        log_json(logger, {"event": "tool_registered", "tool_id": spec.tool_id, "risk": spec.risk_level})

    def unregister(self, tool_id: str) -> None:
        self._tools.pop(tool_id, None)

    # -- 查询 ---------------------------------------------------------------
    def get_tool(self, tool_id: str) -> ToolSpec:
        if tool_id not in self._tools:
            raise KeyError(f"tool not found: {tool_id}")
        return self._tools[tool_id][0]

    def get_handler(self, tool_id: str) -> Callable[..., dict]:
        if tool_id not in self._tools:
            raise KeyError(f"tool not found: {tool_id}")
        return self._tools[tool_id][1]

    def has_tool(self, tool_id: str) -> bool:
        return tool_id in self._tools

    def list_tools(self) -> list[ToolSpec]:
        return [spec for spec, _ in self._tools.values()]

    # -- 插件加载 ------------------------------------------------------------
    def load_plugins(self, plugin_dirs: list[Path] | Path | None = None) -> int:
        """扫描插件目录,读取 manifest.json,动态导入 entry 并注册。返回加载的工具数。"""
        dirs = [Path(plugin_dirs)] if isinstance(plugin_dirs, (str, Path)) else list(plugin_dirs or [])
        if not dirs:
            dirs = [PLUGINS_DIR]
        count = 0
        for plugin_dir in dirs:
            if not plugin_dir.is_dir():
                continue
            for child in sorted(plugin_dir.iterdir()):
                manifest_path = child / "manifest.json"
                if not child.is_dir() or not manifest_path.exists():
                    continue
                try:
                    if self._load_plugin_dir(child, manifest_path):
                        count += 1
                except Exception as exc:
                    # 插件导入失败不应阻塞启动,但必须留痕(方案 5 节安全策略)
                    log_json(logger, {"event": "plugin_load_failed", "plugin": child.name, "error": str(exc)}, level=logging.ERROR)
        return count

    def _load_plugin_dir(self, plugin_dir: Path, manifest_path: Path) -> bool:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entry = manifest.get("entry")
        if not entry:
            return False
        module_name = f"ldm_plugin_{plugin_dir.name}"
        entry_path = plugin_dir / entry
        spec_module = importlib.util.spec_from_file_location(module_name, entry_path)
        if spec_module is None or spec_module.loader is None:
            return False
        module = importlib.util.module_from_spec(spec_module)
        # 插件模块注册到 sys.modules,便于其内部相对导入与调试
        sys.modules[module_name] = module
        spec_module.loader.exec_module(module)

        handler = getattr(module, "run", None)
        if not callable(handler):
            raise ValueError(f"plugin {plugin_dir.name}: entry 模块缺少 run() 函数")

        spec = ToolSpec(
            tool_id=manifest["tool_id"],
            description=manifest.get("description", ""),
            parameters=_params_from_json_schema(manifest.get("schema", {})),
            permissions=capability.normalize_permissions(manifest.get("permissions", [])),
            risk_level=manifest.get("risk_level", capability.RISK_LOW),
            version=manifest.get("version", "1.0"),
        )
        self.register(spec, handler)
        return True


def build_default_registry() -> ToolRegistry:
    """加载随包插件的默认注册表。"""
    registry = ToolRegistry()
    registry.load_plugins()
    return registry
