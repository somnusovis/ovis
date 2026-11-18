"""Executable morphology for electronic organisms.

A morphology is a coarse, heritable execution architecture derived from code.
It is deliberately substrate-specific: sensing, computation, output, replication,
control and migration modules replace biological anatomy metaphors.  The result
does not claim that mere opcode presence guarantees ecological performance.
"""
from __future__ import annotations

import hashlib
from .core import Op


MODULE = {
    Op.NOP: "·", Op.READ: "感", Op.XOR: "算", Op.ADD: "算", Op.NAND: "算",
    Op.EMIT: "出", Op.RESERVE: "预", Op.COPY: "拷", Op.COPY_LOOP: "环",
    Op.DIVIDE: "分", Op.RESTART: "控", Op.HOP: "迁", Op.SWAP: "控",
    Op.INC: "控", Op.IFZERO: "控",
}


def architecture(code: list[int]) -> str:
    """Ordered module layout; mutations that preserve layout share a morphology."""
    return "-".join(MODULE[Op(value)] for value in code)


def morphology_id(code: list[int]) -> str:
    return hashlib.sha256(architecture(code).encode("utf-8")).hexdigest()[:10]


def phenotype(code: list[int]) -> dict:
    ops = [Op(value) for value in code]
    metabolism = [name for op, name in ((Op.XOR, "异或"), (Op.ADD, "加法"),
                                         (Op.NAND, "与非")) if op in ops]
    has_io = Op.READ in ops and Op.EMIT in ops
    replication = all(op in ops for op in (Op.RESERVE, Op.COPY, Op.DIVIDE))
    mobile = Op.HOP in ops
    conditional = Op.IFZERO in ops
    copy_loop = Op.COPY_LOOP in ops
    if replication and has_io and metabolism:
        role = ("迁移" if mobile else "定居") + "／" + "+".join(metabolism) + "复制体"
    elif replication:
        role = ("迁移" if mobile else "定居") + "／资源依赖复制体"
    elif has_io and metabolism:
        role = ("迁移" if mobile else "定居") + "／输出专化体"
    else:
        role = ("迁移" if mobile else "定居") + "／不完整执行体"
    return {
        "id": morphology_id(code),
        "architecture": architecture(code),
        "role": role,
        "length": len(code),
        "metabolism": metabolism,
        "has_io": has_io,
        "replication_modules": replication,
        "copy_loop": copy_loop,
        "mobile": mobile,
        "conditional": conditional,
        "control_modules": sum(op in (Op.RESTART, Op.IFZERO, Op.SWAP, Op.INC) for op in ops),
        "unique_modules": len(set(ops)),
    }
