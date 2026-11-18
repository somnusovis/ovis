"""任务目标与工具 ID 常量(全系统统一使用,见方案 3.4 / 4 节示例)。"""

from __future__ import annotations

# -- 任务目标枚举 -----------------------------------------------------------
GOAL_READ_CONFIG = "READ_CONFIG"  # 读取配置文件
GOAL_READ_FILE = "READ_FILE"  # 读取指定文件
GOAL_FIND_FILE = "FIND_FILE"  # 按后缀/文件名查找文件
GOAL_LIST_DIRECTORY = "LIST_DIRECTORY"  # 列出目录内容
GOAL_IDENTIFY_PORT_OWNER = "IDENTIFY_PORT_OWNER"  # 查询端口占用进程
GOAL_INSPECT_PROCESS = "INSPECT_PROCESS"  # 查询进程详情
GOAL_PORT_OWNER_DETAILS = "PORT_OWNER_DETAILS"  # 组合任务:找到端口归属进程并查询其详情(L8)

KNOWN_GOALS = (
    GOAL_READ_CONFIG,
    GOAL_READ_FILE,
    GOAL_FIND_FILE,
    GOAL_LIST_DIRECTORY,
    GOAL_IDENTIFY_PORT_OWNER,
    GOAL_INSPECT_PROCESS,
    GOAL_PORT_OWNER_DETAILS,
)

# 配置类文件的后缀(READ_CONFIG 无明确参数时使用)
CONFIG_SUFFIXES = (".yaml", ".yml", ".json", ".toml", ".ini", ".cfg", ".conf", ".env")

# -- 工具 ID(与插件 manifest 对应) -----------------------------------------
TOOL_READ = "filesystem.read"
TOOL_LIST = "filesystem.list"
TOOL_COMMAND = "system.command"
TOOL_PROCESS = "process.inspect"
TOOL_NETWORK = "network.sockets"

DEFAULT_TOOLSET = (TOOL_READ, TOOL_LIST, TOOL_PROCESS, TOOL_NETWORK)
FULL_TOOLSET = (TOOL_READ, TOOL_LIST, TOOL_COMMAND, TOOL_PROCESS, TOOL_NETWORK)
