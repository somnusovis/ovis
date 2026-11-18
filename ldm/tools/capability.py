"""权限标签与风险分级定义(方案 3.3 / 5 节)。

每工具声明所需权限集合(如 read/write/execute/query),并分配风险级别
low/medium/high;决策执行前由 Validator 检查权限是否满足。
"""

from __future__ import annotations

PERM_READ = "read"
PERM_WRITE = "write"
PERM_EXECUTE = "execute"
PERM_QUERY = "query"
PERM_SYSTEM = "system"

# ---- Phase 3.4：Digital Organism 的动作权限（纯加法）----
#
# 为什么必须是一个**新标签**，而不是复用 `execute`：
#
#   1. 语义不同。`execute` 在本仓库里指"在宿主上运行程序"，是系统级能力；
#      生物动作（search/move/eat/rest）作用在**软环境**里，与宿主进程无关。
#      复用 `execute` 会让"生物能吃食物"看起来像"生物拿到了宿主执行权"。
#   2. 闸门要独立。授权开关必须能**单独**控制生物动作 ——
#      否则关掉生物动作就得连宿主执行权一起关。
#
# ⚠️ 这个常量**必须**出现在 `ALL_PERMISSIONS` 里：
# `normalize_permissions()` 会静默丢弃不在白名单里的标签，
# 于是 `Validator` 看到的 granted 是空集 → 所有 organism 动作
# 一律 `PERMISSION_DENIED`（静默失败，没有任何报错提示）。
PERM_ORGANISM_ACT = "organism.act"

ALL_PERMISSIONS = (PERM_READ, PERM_WRITE, PERM_EXECUTE, PERM_QUERY, PERM_SYSTEM,
                   PERM_ORGANISM_ACT)

RISK_LOW = "low"
RISK_MEDIUM = "medium"
RISK_HIGH = "high"
RISK_LEVELS = (RISK_LOW, RISK_MEDIUM, RISK_HIGH)

# 默认授予的权限:只读 + 只读查询。execute/system 需在配置中显式开启。
DEFAULT_GRANTED_PERMISSIONS = (PERM_READ, PERM_QUERY)


def normalize_permissions(perms) -> set[str]:
    """过滤未知权限标签,返回合法集合。"""
    return {p for p in perms or () if p in ALL_PERMISSIONS}
