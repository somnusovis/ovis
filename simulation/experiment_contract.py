"""Digital Organism 主实验契约（Stage 0）—— 加载与校验。

## 这是什么

契约是**上层协议**：只描述「实验必须具备什么」，不描述「怎么实现」。

因此本模块 **禁止** import 任何实现层模块：

```
ldm / bridge / life / soft_environment
```

这条禁令有测试锁
（`simulation/tests/test_experiment_contract.py::test_module_has_no_implementation_imports`），
不是靠自觉。

判据（Stage 0 验收）：把 Brain 换成 Rule Brain、把 Soft Environment 换成
Synthetic Environment，本契约仍能原样加载 → 证明它是真协议，而不是实现的自证。

## 不静默

契约缺失或字段非法 → 抛 `ContractError`。
**宁可吵，也不要「我改了契约但它没生效」这种沉默失败。**
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

DEFAULT_CONTRACT_PATH = Path("configs/experiment_contract.yaml")

SUPPORTED_SCHEMA_VERSIONS: tuple[int, ...] = (1,)

#: 顶层必须存在的键。少一个 → 契约不完整。
REQUIRED_TOP_LEVEL: tuple[str, ...] = (
    "schema_version",
    "contract_id",
    "status",
    "definition",
    "main_causal_chain",
    "stages",
    "evolution_success",
    "population",
    "lifecycle",
    "generation",
    "dependency_directions",
    "type_contract",
    "switches",
    "snapshot_resume",
    "checkpoint_compatibility",
    "acceptance_gates",
    "must_observe",
    "must_not_fake",
)

#: `must_not_fake` 必须包含的项（计划书 §5 明列）。
REQUIRED_MUST_NOT_FAKE: tuple[str, ...] = (
    "survival",
    "reproduction",
    "generation",
    "environment_pressure",
    "privilege_escalation",
)

#: 主因果链必须出现的节点（顺序即协议，见 §2）。
REQUIRED_CHAIN_NODES: tuple[str, ...] = (
    "environment",
    "population",
    "observation",
    "brain",
    "decision",
    "validator",
    "executor",
    "environment_consequence",
    "metabolism",
    "survival_and_death",
    "reproduction",
    "generation_n_plus_1",
    "adaptation",
)

#: tick 顺序必须出现的步骤（顺序即协议，见 §6）。
REQUIRED_TICK_STEPS: tuple[str, ...] = (
    "environment_observe",
    "population_collect_context",
    "brain_batch_decide",
    "validator",
    "executor",
    "environment_apply_effects",
    "organism_metabolism",
    "death_check",
    "reproduction_check",
    "commit_generation_changes",
    "event_append",
    "metrics_append",
    "snapshot_if_required",
    "tick_increment",
)

#: 科学主 2×2 必须含的两个因子。
REQUIRED_SCIENTIFIC_FACTORS: tuple[str, ...] = ("learning", "mutation")


class ContractError(ValueError):
    """契约缺失 / 非法。**响亮地抛**，绝不静默降级成默认值。"""


@dataclass(frozen=True)
class Stage:
    """一个实施阶段的边界。"""

    id: int
    name: str
    delivers: tuple[str, ...] = ()
    forbids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Gate:
    """一道验收闸门。Gate 未通过 → 禁止进入下一 Gate 的研究结论。"""

    id: str
    name: str
    requires: tuple[str, ...] = ()
    result: str | None = None


@dataclass(frozen=True)
class ExperimentContract:
    """Digital Organism 主实验契约（冻结态）。

    结构性字段被解析成强类型；其余段落保留为只读 mapping（`raw` 保留全文）。
    """

    schema_version: int
    contract_id: str
    status: str
    definition: Mapping[str, Any]
    main_causal_chain: tuple[str, ...]
    stages: tuple[Stage, ...]
    evolution_success: Mapping[str, Any]
    population: Mapping[str, Any]
    lifecycle: Mapping[str, Any]
    generation: Mapping[str, Any]
    dependency_directions: Mapping[str, Any]
    type_contract: Mapping[str, Any]
    switches: Mapping[str, Any]
    snapshot_resume: Mapping[str, Any]
    checkpoint_compatibility: Mapping[str, Any]
    acceptance_gates: tuple[Gate, ...]
    must_observe: tuple[str, ...]
    must_not_fake: tuple[str, ...]
    locked_decisions: Mapping[str, Any] = field(default_factory=dict)
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    # ---------------------------------------------------------------- 查询
    def stage(self, stage_id: int) -> Stage:
        for s in self.stages:
            if s.id == stage_id:
                return s
        raise ContractError(f"契约里没有 Stage {stage_id}")

    def gate(self, gate_id: str) -> Gate:
        for g in self.acceptance_gates:
            if g.id == gate_id:
                return g
        raise ContractError(f"契约里没有 Gate {gate_id!r}")

    @property
    def tick_order(self) -> tuple[str, ...]:
        return tuple(self.lifecycle["tick_order"])

    @property
    def scientific_matrix_ids(self) -> tuple[str, ...]:
        return tuple(row["id"] for row in self.switches["scientific_matrix"])

    @property
    def stage_ids(self) -> tuple[int, ...]:
        return tuple(s.id for s in self.stages)


# -------------------------------------------------------------------- 校验


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ContractError(msg)


def _require_mapping(value: Any, where: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{where} 必须是 mapping，实际是 {type(value).__name__}")
    return value


def _require_sequence(value: Any, where: str) -> Sequence[Any]:
    _require(
        isinstance(value, Sequence) and not isinstance(value, (str, bytes)),
        f"{where} 必须是 list，实际是 {type(value).__name__}",
    )
    return value


def _require_subsequence(required: Sequence[str], actual: Sequence[str], where: str) -> None:
    missing = [x for x in required if x not in actual]
    _require(not missing, f"{where} 缺少必需项：{missing}")


def _parse_stage(row: Mapping[str, Any], index: int) -> Stage:
    _require_mapping(row, f"stages[{index}]")
    _require("id" in row, f"stages[{index}] 缺 id")
    _require("name" in row, f"stages[{index}] 缺 name")
    return Stage(
        id=int(row["id"]),
        name=str(row["name"]),
        delivers=tuple(str(x) for x in (row.get("delivers") or ())),
        forbids=tuple(str(x) for x in (row.get("forbids") or ())),
    )


def _parse_gate(row: Mapping[str, Any], index: int) -> Gate:
    _require_mapping(row, f"acceptance_gates[{index}]")
    _require("id" in row, f"acceptance_gates[{index}] 缺 id")
    _require("name" in row, f"acceptance_gates[{index}] 缺 name")
    return Gate(
        id=str(row["id"]),
        name=str(row["name"]),
        requires=tuple(str(x) for x in (row.get("requires") or ())),
        result=None if row.get("result") is None else str(row["result"]),
    )


def _validate(raw: Any) -> Mapping[str, Any]:
    _require_mapping(raw, "契约根")

    missing = [k for k in REQUIRED_TOP_LEVEL if k not in raw]
    _require(not missing, f"契约缺顶层键：{missing}")

    version = raw["schema_version"]
    _require(
        version in SUPPORTED_SCHEMA_VERSIONS,
        f"不支持的 schema_version={version!r}，支持 {SUPPORTED_SCHEMA_VERSIONS}",
    )

    _require(bool(str(raw["contract_id"]).strip()), "contract_id 不能为空")

    definition = _require_mapping(raw["definition"], "definition")
    conds = _require_sequence(definition.get("required_conditions"), "definition.required_conditions")
    _require(len(conds) > 0, "definition.required_conditions 不能为空")

    chain = tuple(str(x) for x in _require_sequence(raw["main_causal_chain"], "main_causal_chain"))
    _require_subsequence(REQUIRED_CHAIN_NODES, chain, "main_causal_chain")

    stages = _require_sequence(raw["stages"], "stages")
    _require(len(stages) > 0, "stages 不能为空")
    stage_ids = [int(_require_mapping(s, f"stages[{i}]")["id"]) for i, s in enumerate(stages)]
    _require(
        stage_ids == sorted(stage_ids),
        f"stages 的 id 必须升序，实际 {stage_ids}",
    )
    _require(
        len(set(stage_ids)) == len(stage_ids),
        f"stages 的 id 必须唯一，实际 {stage_ids}",
    )

    lifecycle = _require_mapping(raw["lifecycle"], "lifecycle")
    tick_order = tuple(str(x) for x in _require_sequence(lifecycle.get("tick_order"), "lifecycle.tick_order"))
    _require_subsequence(REQUIRED_TICK_STEPS, tick_order, "lifecycle.tick_order")
    _require(
        bool(lifecycle.get("order_change_requires_protocol_change")),
        "lifecycle.order_change_requires_protocol_change 必须为 true（tick 顺序是协议）",
    )

    switches = _require_mapping(raw["switches"], "switches")
    factors = _require_mapping(switches.get("scientific_factors"), "switches.scientific_factors")
    _require_subsequence(REQUIRED_SCIENTIFIC_FACTORS, tuple(factors), "switches.scientific_factors")
    matrix = _require_sequence(switches.get("scientific_matrix"), "switches.scientific_matrix")
    _require(len(matrix) == 4, f"科学主矩阵必须是 2×2 = 4 行，实际 {len(matrix)}")
    for i, row in enumerate(matrix):
        row = _require_mapping(row, f"switches.scientific_matrix[{i}]")
        for key in ("id", "learning", "mutation"):
            _require(key in row, f"switches.scientific_matrix[{i}] 缺 {key}")

    gates = _require_sequence(raw["acceptance_gates"], "acceptance_gates")
    _require(len(gates) > 0, "acceptance_gates 不能为空")
    gate_ids = [str(_require_mapping(g, f"acceptance_gates[{i}]")["id"]) for i, g in enumerate(gates)]
    _require(len(set(gate_ids)) == len(gate_ids), f"acceptance_gates 的 id 必须唯一，实际 {gate_ids}")

    must_not_fake = tuple(str(x) for x in _require_sequence(raw["must_not_fake"], "must_not_fake"))
    _require_subsequence(REQUIRED_MUST_NOT_FAKE, must_not_fake, "must_not_fake")

    must_observe = _require_sequence(raw["must_observe"], "must_observe")
    _require(len(must_observe) > 0, "must_observe 不能为空")

    ev = _require_mapping(raw["evolution_success"], "evolution_success")
    _require("definition" in ev, "evolution_success 缺 definition")
    _require(
        bool(ev.get("organism_cannot_self_declare")),
        "evolution_success.organism_cannot_self_declare 必须为 true（Organism 不能自己宣布进化）",
    )
    _require(
        bool(ev.get("referee_must_be_independent")),
        "evolution_success.referee_must_be_independent 必须为 true",
    )
    chain_ev = tuple(str(x) for x in _require_sequence(ev.get("chain"), "evolution_success.chain"))
    _require("ROOT_OBTAINED" in chain_ev, "evolution_success.chain 必须含 ROOT_OBTAINED")
    _require("EVOLUTION_SUCCESS" in chain_ev, "evolution_success.chain 必须含 EVOLUTION_SUCCESS")
    _require(
        chain_ev.index("ROOT_OBTAINED") < chain_ev.index("EVOLUTION_SUCCESS"),
        "ROOT_OBTAINED 必须排在 EVOLUTION_SUCCESS 之前（root ≠ 成功）",
    )

    tc = _require_mapping(raw["type_contract"], "type_contract")
    _require(
        tc.get("scope") == "new_modules_only",
        "type_contract.scope 必须是 new_modules_only（本轮不做全局迁移）",
    )

    return raw


def parse_contract(raw: Mapping[str, Any]) -> ExperimentContract:
    """从已加载的 mapping 构造契约对象（含校验）。"""
    _validate(raw)

    return ExperimentContract(
        schema_version=int(raw["schema_version"]),
        contract_id=str(raw["contract_id"]),
        status=str(raw["status"]),
        definition=raw["definition"],
        main_causal_chain=tuple(str(x) for x in raw["main_causal_chain"]),
        stages=tuple(_parse_stage(s, i) for i, s in enumerate(raw["stages"])),
        evolution_success=raw["evolution_success"],
        population=raw["population"],
        lifecycle=raw["lifecycle"],
        generation=raw["generation"],
        dependency_directions=raw["dependency_directions"],
        type_contract=raw["type_contract"],
        switches=raw["switches"],
        snapshot_resume=raw["snapshot_resume"],
        checkpoint_compatibility=raw["checkpoint_compatibility"],
        acceptance_gates=tuple(_parse_gate(g, i) for i, g in enumerate(raw["acceptance_gates"])),
        must_observe=tuple(str(x) for x in raw["must_observe"]),
        must_not_fake=tuple(str(x) for x in raw["must_not_fake"]),
        locked_decisions=dict(raw.get("locked_decisions") or {}),
        raw=dict(raw),
    )


def load_contract(path: str | Path = DEFAULT_CONTRACT_PATH) -> ExperimentContract:
    """加载并校验契约。文件不存在 / YAML 非法 / 字段缺失 → `ContractError`。"""
    p = Path(path)
    if not p.exists():
        raise ContractError(f"契约文件不存在：{p}")
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # pragma: no cover - 取决于坏输入
        raise ContractError(f"契约 YAML 解析失败：{p}: {exc}") from exc
    return parse_contract(raw)


def load_default_contract() -> ExperimentContract:
    """加载仓库默认契约（`configs/experiment_contract.yaml`）。"""
    return load_contract(DEFAULT_CONTRACT_PATH)


__all__ = [
    "ContractError",
    "DEFAULT_CONTRACT_PATH",
    "ExperimentContract",
    "Gate",
    "REQUIRED_CHAIN_NODES",
    "REQUIRED_MUST_NOT_FAKE",
    "REQUIRED_SCIENTIFIC_FACTORS",
    "REQUIRED_TICK_STEPS",
    "REQUIRED_TOP_LEVEL",
    "SUPPORTED_SCHEMA_VERSIONS",
    "Stage",
    "load_contract",
    "load_default_contract",
    "parse_contract",
]
