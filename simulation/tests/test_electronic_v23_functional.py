"""Controls for the functional fragment assay, without touching live worlds."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from simulation.electronic_v23.core import Op, SEED_PROGRAM, decode, encode


def study():
    path = Path(__file__).resolve().parents[2] / "scripts/electronic-v23-functional-exchange.py"
    spec = importlib.util.spec_from_file_location("functional_exchange", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_packet_born_add_changes_exactly_one_inherited_word():
    assay = study()
    child = assay.packet_born_code(encode(Op.ADD))
    differences = [i for i, (before, after) in enumerate(
        zip(SEED_PROGRAM, child["code"])) if before != after]
    assert differences == [1]
    assert decode(child["code"][1])[0] == Op.ADD
    assert child["donor_segments"][0]["target_start"] == 1
    assert child["donor_segments"][0]["target_end"] == 2


def test_neutral_argument_matches_same_code_sham_and_founders_balance():
    assay = study()
    marker = assay.packet_born_code(encode(Op.XOR, 1))
    assert decode(marker["code"][1])[0] == Op.XOR
    for swap in (0, 1):
        sham = assay.competition(20261007, 40, code=SEED_PROGRAM,
                                 swap=swap, mode="sham")
        neutral = assay.competition(20261007, 40, code=marker["code"],
                                    swap=swap, mode="neutral")
        structural = {"genotypes", "heredity_types", "diversity"}
        assert {key: value for key, value in sham["metrics"].items()
                if key not in structural} == {
                    key: value for key, value in neutral["metrics"].items()
                    if key not in structural}
        assert sham["milestones"] == neutral["milestones"]
        assert sum(value == "A" for value in sham["initial_arms"].values()) == 8
        assert sum(value == "B" for value in sham["initial_arms"].values()) == 8
