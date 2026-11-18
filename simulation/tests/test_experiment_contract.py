"""Stage 0 契约测试。

## 这组测试在锁什么

1. **契约完整性** —— 顶层键、主因果链、tick 顺序、2×2 矩阵、闸门，缺一个就红。
2. **契约是协议而不是实现的自证** ——
   `experiment_contract.py` 不得 import `ldm / bridge / life / soft_environment`（AST 静态锁），
   且**加载契约不得拉起任何实现模块**（子进程 + `sys.modules` 动态锁）。
   这两条就是计划书 §5 的验收：「把 Brain 换成 Rule Brain、把 Soft Environment 换成
   Synthetic Environment，契约仍能原样加载」。
3. **不静默** —— 缺字段 / 版本不支持 / 文件不存在，一律 `ContractError`，不许降级。
"""

from __future__ import annotations

import ast
import copy
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from simulation.experiment_contract import (
    DEFAULT_CONTRACT_PATH,
    REQUIRED_CHAIN_NODES,
    REQUIRED_MUST_NOT_FAKE,
    REQUIRED_TICK_STEPS,
    REQUIRED_TOP_LEVEL,
    ContractError,
    ExperimentContract,
    load_contract,
    load_default_contract,
    parse_contract,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "simulation" / "experiment_contract.py"
CONTRACT_PATH = REPO_ROOT / DEFAULT_CONTRACT_PATH

IMPLEMENTATION_MODULES = ("ldm", "bridge", "life", "soft_environment")


def _raw() -> dict:
    return yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))


def _write(tmp_path: Path, raw: dict) -> Path:
    p = tmp_path / "contract.yaml"
    p.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


# ------------------------------------------------------------- 正常路径


def test_default_contract_loads():
    c = load_default_contract()
    assert isinstance(c, ExperimentContract)
    assert c.schema_version == 1


def test_contract_is_frozen_and_identified():
    c = load_default_contract()
    assert c.status == "frozen"
    assert c.contract_id == "digital-organism-main"


def test_stages_cover_0_through_10_contiguously():
    c = load_default_contract()
    assert c.stage_ids == tuple(range(11)), c.stage_ids


def test_gates_a_through_f_defined():
    c = load_default_contract()
    ids = tuple(g.id for g in c.acceptance_gates)
    assert ids == ("A", "B", "C", "D", "E", "F"), ids
    assert c.gate("F").result == "EVOLUTION_SUCCESS"


def test_root_obtained_precedes_evolution_success():
    """root ≠ 成功：ROOT_OBTAINED 必须排在 EVOLUTION_SUCCESS 之前。"""
    c = load_default_contract()
    chain = tuple(c.evolution_success["chain"])
    assert chain.index("ROOT_OBTAINED") < chain.index("EVOLUTION_SUCCESS")
    assert "ROOT_OBTAINED" in tuple(c.evolution_success["not_sufficient_alone"])


def test_organism_cannot_self_declare_evolution():
    c = load_default_contract()
    assert c.evolution_success["organism_cannot_self_declare"] is True
    assert c.evolution_success["referee_must_be_independent"] is True


def test_tick_order_matches_protocol():
    c = load_default_contract()
    assert c.tick_order == REQUIRED_TICK_STEPS, c.tick_order


def test_scientific_matrix_is_2x2():
    c = load_default_contract()
    assert c.scientific_matrix_ids == ("L0M0", "L1M0", "L0M1", "L1M1")
    factors = c.switches["scientific_factors"]
    assert set(factors) >= {"learning", "mutation"}
    # 另两个变量层级不同，不能混进科学主矩阵
    assert "disturbance" in c.switches["environmental_factors"]
    assert "brain_mode" in c.switches["controller_factors"]
    assert "disturbance" not in factors
    assert "brain_mode" not in factors


def test_must_not_fake_covers_required_items():
    c = load_default_contract()
    for item in REQUIRED_MUST_NOT_FAKE:
        assert item in c.must_not_fake, item


def test_type_contract_scope_is_new_modules_only():
    """§29 只约束新增模块：旧 LDM 接口与 ④-2 checkpoint 保持兼容。"""
    c = load_default_contract()
    assert c.type_contract["scope"] == "new_modules_only"
    assert c.type_contract["migration_deferred_until_stage"] == 7
    legacy = " ".join(c.type_contract["legacy_interfaces_unchanged"])
    assert "DecisionContext" in legacy
    assert "checkpoint" in legacy


def test_checkpoint_compatibility_forbids_retrain():
    c = load_default_contract()
    must_not = " ".join(c.checkpoint_compatibility["must_not"])
    assert "重新训练" in must_not or "retrain" in must_not


def test_baseline_anchors_recorded():
    c = load_default_contract()
    anchors = c.raw["baseline_anchors"]
    assert anchors["world_state_fingerprint"]["value"].startswith("1e235c28")
    assert anchors["life_freeze_manifest"]["expected_result"] == "[CLEAN]"


def test_locked_decisions_recorded():
    c = load_default_contract()
    assert set(c.locked_decisions) >= {
        "root_boundary",
        "type_contract",
        "start_stage",
        "switch_model",
    }
    assert c.locked_decisions["start_stage"] == 0


# ------------------------------------------------------------- 不静默


@pytest.mark.parametrize("key", REQUIRED_TOP_LEVEL)
def test_missing_top_level_key_raises(tmp_path: Path, key: str):
    raw = _raw()
    del raw[key]
    with pytest.raises(ContractError, match="缺顶层键"):
        load_contract(_write(tmp_path, raw))


def test_unsupported_schema_version_raises(tmp_path: Path):
    raw = _raw()
    raw["schema_version"] = 999
    with pytest.raises(ContractError, match="schema_version"):
        load_contract(_write(tmp_path, raw))


@pytest.mark.parametrize("node", REQUIRED_CHAIN_NODES)
def test_missing_chain_node_raises(tmp_path: Path, node: str):
    raw = _raw()
    raw["main_causal_chain"] = [x for x in raw["main_causal_chain"] if x != node]
    with pytest.raises(ContractError, match="main_causal_chain"):
        load_contract(_write(tmp_path, raw))


@pytest.mark.parametrize("step", REQUIRED_TICK_STEPS)
def test_missing_tick_step_raises(tmp_path: Path, step: str):
    raw = _raw()
    raw["lifecycle"]["tick_order"] = [x for x in raw["lifecycle"]["tick_order"] if x != step]
    with pytest.raises(ContractError, match="tick_order"):
        load_contract(_write(tmp_path, raw))


def test_tick_order_change_must_be_protocol(tmp_path: Path):
    raw = _raw()
    raw["lifecycle"]["order_change_requires_protocol_change"] = False
    with pytest.raises(ContractError, match="order_change_requires_protocol_change"):
        load_contract(_write(tmp_path, raw))


def test_matrix_must_be_four_rows(tmp_path: Path):
    raw = _raw()
    raw["switches"]["scientific_matrix"] = raw["switches"]["scientific_matrix"][:3]
    with pytest.raises(ContractError, match="2×2"):
        load_contract(_write(tmp_path, raw))


def test_root_after_success_is_rejected(tmp_path: Path):
    raw = _raw()
    chain = list(raw["evolution_success"]["chain"])
    chain.reverse()
    raw["evolution_success"]["chain"] = chain
    with pytest.raises(ContractError, match="ROOT_OBTAINED"):
        load_contract(_write(tmp_path, raw))


def test_type_contract_scope_cannot_be_widened(tmp_path: Path):
    raw = _raw()
    raw["type_contract"]["scope"] = "entire_repo"
    with pytest.raises(ContractError, match="new_modules_only"):
        load_contract(_write(tmp_path, raw))


def test_duplicate_stage_id_raises(tmp_path: Path):
    raw = _raw()
    raw["stages"][1]["id"] = 0
    with pytest.raises(ContractError, match="stages"):
        load_contract(_write(tmp_path, raw))


def test_missing_file_raises(tmp_path: Path):
    with pytest.raises(ContractError, match="不存在"):
        load_contract(tmp_path / "nope.yaml")


def test_empty_required_conditions_raises(tmp_path: Path):
    raw = _raw()
    raw["definition"]["required_conditions"] = []
    with pytest.raises(ContractError, match="required_conditions"):
        load_contract(_write(tmp_path, raw))


# ------------------------------------------------- 契约与实现解耦（两道硬锁）


def test_module_has_no_implementation_imports():
    """静态锁：`experiment_contract.py` 不得 import 任何实现层模块。"""
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name.split(".")[0] in IMPLEMENTATION_MODULES]
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in IMPLEMENTATION_MODULES:
                found.append(node.module)
    assert not found, f"experiment_contract.py 不得 import 实现层：{found}"


def test_loading_contract_pulls_no_implementation_module():
    """动态锁：在干净子进程里加载契约，`sys.modules` 里不得出现实现模块。

    这就是「把 Brain 换成 Rule Brain / 把 Soft Environment 换成 Synthetic Environment
    仍能加载」的可执行版本 —— 加载路径根本碰不到实现。
    """
    code = (
        "import sys\n"
        "from simulation.experiment_contract import load_default_contract\n"
        "load_default_contract()\n"
        "impl = {'ldm', 'bridge', 'life', 'soft_environment'}\n"
        "pulled = sorted({k.split('.')[0] for k in sys.modules if k.split('.')[0] in impl})\n"
        "print('|'.join(pulled))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "", f"加载契约拉起了实现模块：{proc.stdout.strip()}"


def test_structured_fields_are_implementation_agnostic():
    """结构化字段里不得出现**模块路径引用**（实现绑定）。

    ⚠️ `soft_environment` 作为**领域概念**（契约里的一层）是允许的 ——
    例如 Gate F 的 `actual_soft_environment_modification` 描述的是「修改正在运行的
    Soft Environment 程序」这个现象，不是 `import soft_environment`。
    真正禁止的是模块路径引用。硬判据在 AST 锁与子进程锁，这条是补充。
    """
    c = load_default_contract()
    parts: list[str] = [
        *c.main_causal_chain,
        *c.must_observe,
        *c.must_not_fake,
        *c.tick_order,
        *c.scientific_matrix_ids,
    ]
    for s in c.stages:
        parts += [s.name, *s.delivers, *s.forbids]
    for g in c.acceptance_gates:
        parts += [g.id, g.name, *g.requires]
    blob = " ".join(parts).lower()
    for token in IMPLEMENTATION_MODULES:
        assert f"{token}." not in blob, f"结构化字段里出现了模块路径引用：{token}."
    for token in ("torch", "pytorch"):
        assert token not in blob, f"结构化字段里出现了实现专有名词：{token}"


# ------------------------------------------------------------- 纯函数性质


def test_parse_contract_does_not_mutate_input():
    raw = _raw()
    snapshot = copy.deepcopy(raw)
    parse_contract(raw)
    assert raw == snapshot


def test_stage_lookup_raises_for_unknown():
    c = load_default_contract()
    with pytest.raises(ContractError, match="Stage"):
        c.stage(99)


def test_gate_lookup_raises_for_unknown():
    c = load_default_contract()
    with pytest.raises(ContractError, match="Gate"):
        c.gate("Z")
