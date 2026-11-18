"""The matched assay isolates one instruction and balances founder positions."""
from __future__ import annotations

from collections import Counter
import importlib.util
import json
from pathlib import Path

from simulation.electronic_v2.core import Op, encode


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/electronic-v2-insertion-ablation.py"
SPEC = importlib.util.spec_from_file_location("insertion_ablation", SCRIPT)
assert SPEC and SPEC.loader
ASSAY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ASSAY)
ROOT = SCRIPT.parents[1]
BASE = json.loads((ROOT / "configs/electronic-v2/vm-canary.json").read_text(encoding="utf-8"))


def candidate() -> dict:
    code = [encode(Op.SENSE), encode(Op.XOR), encode(Op.EMIT),
            encode(Op.STORE), encode(Op.JMP, -5)]
    return {
        "code": code,
        "tape": [0] * BASE["tape_words"],
        "marker": {"address": 3, "word": code[3]},
    }


def test_ablation_changes_only_the_traced_word_and_preserves_zone_balance():
    source = candidate()
    ablated = ASSAY.ablated_code(source)
    assert len(ablated) == len(source["code"])
    assert ablated[:3] == source["code"][:3]
    assert ablated[3] == encode(Op.NOP)
    assert ablated[4:] == source["code"][4:]
    assert source["code"][3] == encode(Op.STORE)

    for swap in (0, 1):
        world, labels = ASSAY.prepare_competition(BASE, source, 20261103, swap)
        for zone in range(world.config.zones):
            count = Counter(labels[p.id] for p in world.programs.values()
                            if p.zone == zone)
            assert count == {"intact": 2, "ablated": 2}
        assert all(p.code == (source["code"] if labels[p.id] == "intact" else ablated)
                   for p in world.programs.values())
        world.validate()
    sham, _ = ASSAY.prepare_competition(BASE, source, 20261103, 0, sham=True)
    assert len({tuple(p.code) for p in sham.programs.values()}) == 1


def test_competition_is_reproducible_and_attributes_all_instructions():
    source = candidate()
    first = ASSAY.competition(BASE, source, 20261103, 0, 80)
    second = ASSAY.competition(BASE, source, 20261103, 0, 80)
    assert first == second
    assert first["intact"]["instructions"] + first["ablated"]["instructions"] == first["total_instructions"]
    assert first["intact"]["program_ticks"] > 0
    assert first["ablated"]["program_ticks"] > 0
