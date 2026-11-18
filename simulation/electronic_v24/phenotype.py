"""Observable execution morphology for the independent v2 substrate.

Morphology describes inherited program architecture, not a carbon-body analogy
and not an automatic fitness score.  It intentionally groups different
arguments and arithmetic variants when their coarse module order is the same.
"""
from __future__ import annotations

import hashlib
from .core import Op, Program, decode


MODULE = {
    Op.NOP: "·",
    Op.LIT: "状", Op.LOAD: "忆", Op.STORE: "忆", Op.SEEK: "忆",
    Op.SWAP: "状", Op.INC: "算", Op.DEC: "算", Op.XOR: "算",
    Op.ADD: "算", Op.NAND: "算",
    Op.SENSE: "感", Op.TASK_NEXT: "序", Op.EMIT: "出",
    Op.JZ: "控", Op.JNZ: "控", Op.JMP: "控", Op.RESTART: "控",
    Op.RECV: "收", Op.ABSORB: "能", Op.PACKET_XOR: "变",
    Op.SEND_DATA: "投", Op.FORWARD: "递", Op.SEND_FRAGMENT: "片",
    Op.SET_COPY_START: "源", Op.SET_COPY_END: "段",
    Op.SET_COPY_TARGET: "靶", Op.RESERVE: "预", Op.COPY: "拷",
    Op.COPY_LOOP: "环", Op.EXCHANGE: "组", Op.DIVIDE: "分",
    Op.HOP: "迁",
}


def operations(code: list[int]) -> list[Op]:
    """Decode a genome without executing it."""

    return [decode(word)[0] for word in code]


def architecture(code: list[int], *, collapse: bool = False) -> str:
    """Return ordered electronic modules, optionally collapsing adjacent runs."""

    modules = [MODULE[op] for op in operations(code)]
    if collapse:
        modules = [module for index, module in enumerate(modules)
                   if index == 0 or module != modules[index - 1]]
    return "-".join(modules)


def morphology_id(code: list[int]) -> str:
    return hashlib.sha256(architecture(code).encode("utf-8")).hexdigest()[:10]


def phenotype(code: list[int]) -> dict:
    ops = operations(code)
    op_set = set(ops)
    has_state = bool(op_set & {Op.LIT, Op.LOAD, Op.STORE, Op.SEEK})
    conditional = bool(op_set & {Op.JZ, Op.JNZ})
    temporal = has_state and conditional
    task_io = Op.SENSE in op_set and Op.EMIT in op_set
    staged_task = Op.TASK_NEXT in op_set
    receives = Op.RECV in op_set
    transforms = Op.PACKET_XOR in op_set
    sends = bool(op_set & {Op.SEND_DATA, Op.FORWARD})
    fragment_sender = Op.SEND_FRAGMENT in op_set
    exchange = receives and Op.EXCHANGE in op_set
    replication = all(op in op_set for op in (Op.RESERVE, Op.COPY, Op.DIVIDE))
    evolvable_geometry = bool(op_set & {
        Op.SET_COPY_START, Op.SET_COPY_END, Op.SET_COPY_TARGET,
    })
    mobile = Op.HOP in op_set

    if replication and exchange:
        role = "片段交换复制体"
    elif replication and sends and receives:
        role = "通信复制体"
    elif replication:
        role = "自主复制体"
    elif task_io and temporal:
        role = "有状态服务体"
    elif task_io:
        role = "即时服务体"
    elif sends or receives:
        role = "包处理体"
    else:
        role = "不完整执行体"
    if mobile:
        role = "迁移／" + role
    else:
        role = "定居／" + role

    transitions = sum(left != right for left, right in zip(ops, ops[1:]))
    return {
        "id": morphology_id(code),
        "architecture": architecture(code),
        "collapsed_architecture": architecture(code, collapse=True),
        "role": role,
        "length": len(code),
        "unique_ops": len(op_set),
        "module_transitions": transitions,
        "has_private_state": has_state,
        "conditional_control": conditional,
        "temporal_capable": temporal,
        "task_io": task_io,
        "staged_task_capable": staged_task,
        "packet_receive": receives,
        "packet_transform": transforms,
        "packet_send": sends,
        "fragment_sender": fragment_sender,
        "fragment_exchange": exchange,
        "replication_modules": replication,
        "evolvable_copy_geometry": evolvable_geometry,
        "mobile": mobile,
    }


def executed_architecture(program: Program) -> str:
    """Architecture restricted to addresses that actually executed.

    The original address order remains visible, while ``ip_counts`` and
    ``edge_counts`` separately expose frequency and control-flow structure.
    """

    return "-".join(
        MODULE[decode(word)[0]]
        for index, word in enumerate(program.code)
        if index < len(program.ip_counts) and program.ip_counts[index] > 0
    )


def runtime_phenotype(program: Program) -> dict:
    """Combine static inherited morphology with bounded execution evidence."""

    result = phenotype(program.code)
    total = sum(program.ip_counts)
    active = [index for index, count in enumerate(program.ip_counts) if count]
    result.update({
        "executed_architecture": executed_architecture(program),
        "executed_sites": len(active),
        "executed_fraction": round(len(active) / max(len(program.code), 1), 6),
        "execution_count": total,
        "hottest_ip": (max(active, key=lambda index: program.ip_counts[index])
                       if active else None),
        "observed_control_edges": dict(program.edge_counts),
    })
    return result


__all__ = [
    "MODULE", "operations", "architecture", "morphology_id", "phenotype",
    "executed_architecture", "runtime_phenotype",
]
