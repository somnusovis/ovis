"""架构锁：把依赖方向从「文档约定」变成「自动测试」（Stage 1 §17）。

## 为什么需要这组测试

契约 §8 与计划 §27 都写了依赖方向，但在此之前**只有约定、没有牙齿**：

```
soft_environment ─▶ bridge ─▶ life / ldm
```

反向 import 不会报错，只会在几个月后以「恢复后轨迹莫名不同」的形式爆出来。
`speed`（开发快）与 `correctness`（不静默分叉）在这里对冲，取后者：
**宁可让越界 import 当场红。**

## 允许的例外

`bridge/` 是**唯一适配层**，它为 `ldm` / `life` 提供 typed↔legacy 适配，
所以 `bridge` 可以同时依赖两侧 —— 这是设计，不是违规。
本文件只锁**禁止**的方向。

## 与 Stage 0 的关系

Stage 0 已证明**契约模块**可以独立加载（AST 锁 + 子进程锁）。
这里把同一种手法推广到四个包的整体依赖方向。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

#: 包 → 它**禁止** import 的顶层包。
FORBIDDEN_IMPORTS: dict[str, tuple[str, ...]] = {
    # ldm 是「大脑」，只依赖自己的 DecisionContext / model contract
    "ldm": ("bridge", "life", "soft_environment", "simulation"),
    # life 是「生命机制」，冻结复用，不认识脑与环境
    "life": ("ldm", "bridge", "simulation"),
    # soft_environment 是「世界规则」，不认识脑与生命实现
    "soft_environment": ("ldm", "bridge", "simulation"),
}

#: 明确豁免的**路径前缀**。每一条都要写清理由。
#: 判据：这条豁免是「设计如此」，还是「技术债」？只有前者能进这张表。
EXEMPT_PREFIXES: dict[str, str] = {
    # adapters/ 是软环境侧的「翻译层」，要把 ldm 的实体编解码成世界实体。
    # 它与 bridge/ 同性质（都是边界层），不是违规。
    "soft_environment/adapters/": "边界适配层：软环境 ↔ ldm 实体编解码，与 bridge 同性质",
    # tests/ 天然要跨包对照（比如用 simulation 的引擎测 soft_environment 的规则）。
    # 锁的目的是防**生产代码**的静默反向依赖，不是禁止测试跨界取证。
    "/tests/": "测试代码：跨包对照是取证需要，不是运行时依赖",
}


def _iter_python_files(pkg: str) -> list[Path]:
    d = REPO_ROOT / pkg
    if not d.is_dir():
        return []
    out: list[Path] = []
    for p in d.rglob("*.py"):
        if "__pycache__" in p.parts:
            continue
        out.append(p)
    return out


def _is_exempt(rel: str) -> bool:
    return any(rel.startswith(pref) or pref in f"/{rel}" for pref in EXEMPT_PREFIXES)


def _top_level_imports(path: Path) -> list[tuple[int, str]]:
    """返回 (行号, 被 import 的顶层包名)。

    覆盖两种形态：

    - `import a.b` / `import a.b as c`
    - `from a.b import x`（含函数内局部 import —— 这正是最容易被忽略的形态，
      `engine.resume_organism()` 里那句 `from bridge.loop import ...` 就是局部 import）
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                found.append((node.lineno, a.name.split(".")[0]))
        elif isinstance(node, ast.ImportFrom):
            if node.level:            # 相对 import（`from . import x`）不跨包
                continue
            if node.module:
                found.append((node.lineno, node.module.split(".")[0]))
    return found


@pytest.mark.parametrize("pkg", sorted(FORBIDDEN_IMPORTS))
def test_package_does_not_import_forbidden_packages(pkg: str) -> None:
    forbidden = set(FORBIDDEN_IMPORTS[pkg])
    violations: list[str] = []

    for path in _iter_python_files(pkg):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if _is_exempt(rel):
            continue
        for lineno, top in _top_level_imports(path):
            if top in forbidden:
                violations.append(f"{rel}:{lineno} imports {top}")

    assert not violations, (
        f"{pkg}/ 出现了禁止的跨层 import（契约 §8）：\n  " + "\n  ".join(violations))


def test_exempt_list_is_not_a_blanket_escape() -> None:
    """豁免表必须**有牙齿**：生产代码（非 adapters、非 tests）一条都不许豁免。

    否则这个文件会退化成「谁违规就把谁加进豁免表」。
    """
    for pref in EXEMPT_PREFIXES:
        assert pref.endswith("/"), f"豁免必须是目录前缀，收到 {pref!r}"
        assert "adapters" in pref or "tests" in pref, (
            f"豁免前缀 {pref!r} 只能用于 adapters/ 或 tests/ —— "
            f"生产模块目录不允许整目录豁免")


def test_ldm_does_not_import_simulation_population_or_persistence() -> None:
    """契约 §16 点名的两个：`simulation.population` / `simulation.persistence`。

    主链设计里 `ldm` 连 `simulation` 都不该碰，这条是更细的钉子。
    """
    violations: list[str] = []
    for path in _iter_python_files("ldm"):
        for lineno, top in _top_level_imports(path):
            if top == "simulation":
                violations.append(
                    f"{path.relative_to(REPO_ROOT).as_posix()}:{lineno}")
    assert not violations, f"ldm/ 不得 import simulation：{violations}"


def test_life_is_frozen_against_bridge() -> None:
    """`life/` 冻结复用：它是最底层，不该认识适配层。"""
    violations: list[str] = []
    for path in _iter_python_files("life"):
        for lineno, top in _top_level_imports(path):
            if top in ("bridge", "ldm", "soft_environment", "simulation"):
                violations.append(
                    f"{path.relative_to(REPO_ROOT).as_posix()}:{lineno} -> {top}")
    assert not violations, f"life/ 出现了跨层 import：{violations}"


def test_persistence_layer_does_not_depend_on_brain() -> None:
    """契约 §5：`ExperimentStore` 只做登记，**不得反向依赖 Brain**。"""
    path = REPO_ROOT / "simulation" / "persistence.py"
    tops = {t for _, t in _top_level_imports(path)}
    for banned in ("ldm", "bridge", "life"):
        assert banned not in tops, (
            f"persistence.py 不得 import {banned} —— 持久化层不认识脑与生命")


def test_persistence_layer_does_not_import_brain_from_ldm() -> None:
    """`--measured` 之类的脑相关逻辑不得渗进登记层。"""
    path = REPO_ROOT / "simulation" / "persistence.py"
    src = path.read_text(encoding="utf-8")
    for token in ("DecisionModel", "load_brain_policy", "torch"):
        assert token not in src, f"persistence.py 出现了脑相关符号：{token}"


def test_experiment_contract_still_imports_nothing_implementational() -> None:
    """Stage 0 的 AST 锁在这里复查一遍 —— 别被 Stage 1 的改动破坏。"""
    path = REPO_ROOT / "simulation" / "experiment_contract.py"
    tops = {t for _, t in _top_level_imports(path)}
    for banned in ("ldm", "bridge", "life", "soft_environment"):
        assert banned not in tops, f"experiment_contract.py 不得 import {banned}"
