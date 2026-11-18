"""soft_environment —— 软环境层（Digital Organism）。

Phase 1 只有 `governor`：8 GB / 80–100 GB 硬预算的守门人。
后续按计划补：environment / state / resources / processes / pressure /
events / monitor / adapters。

边界纪律（计划 §18）：
    Organism         ≠  Soft Environment
    Soft Environment ≠  Hard Environment

本层**不导入** `life/`，也**不导入** `ldm/` —— 它是两者之间的独立层。

注意：这里用 PEP 562 惰性导出，而不是顶层 `import`。
原因有二：
  1. 顶层导入子模块会让 `python -m soft_environment.governor` 报
     "found in sys.modules ... prior to execution" 警告（模块被加载两次）。
  2. 更实际的理由：**导入这个包本身不应该有任何内存/时间开销**。
     Governor 会拉起 psutil，而 psutil 只有在真正要采样时才该被加载。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # 只给类型检查器看，运行时不执行
    from soft_environment.governor import (
        POLICY_LADDER,
        Governor,
        GovernorConfig,
        Level,
        Snapshot,
        Thresholds,
    )

_EXPORTS = frozenset({
    "POLICY_LADDER", "Governor", "GovernorConfig", "Level", "Snapshot", "Thresholds",
})

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:  # PEP 562
    if name in _EXPORTS:
        from soft_environment import governor

        return getattr(governor, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(globals()))
