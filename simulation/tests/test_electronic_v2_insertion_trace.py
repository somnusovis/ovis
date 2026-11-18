"""Inserted-word evidence must follow the word, not a shifted old address."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from simulation.electronic_v2.core import Config, Op, World, encode
from simulation.electronic_v2.insertion_trace import InsertionTrace
from simulation.electronic_v2.storage import StoreV2


def test_shifted_terminal_execution_is_not_inserted_word_execution():
    trace = InsertionTrace()
    parent = [encode(Op.XOR), encode(Op.EMIT), encode(Op.NOP),
              encode(Op.JMP, -4)]
    child = parent[:-1] + [encode(Op.LOAD), encode(Op.JMP, -5)]
    trace.birth(1, None, "engineered", parent, 0, 0)
    trace.birth(2, 1, "basal", child, 1, 1)
    assert trace.carriers[2][0].address == 3

    world = World(Config(founders=1, mutation_enabled=False))
    program = world.programs[1]
    program.id = 2
    program.code = child
    program.ip_counts = [0, 0, 0, 0, 1]  # Only the relocated old JMP ran.
    trace.observe([program], 2)
    assert trace.summary([program])["insertions_with_executed_word"] == 0
    program.ip_counts[3] = 1
    trace.observe([program], 2)
    assert trace.summary([program])["insertions_with_executed_word"] == 1


def test_exact_word_survives_basal_descendants_and_shifts_on_next_insertion():
    trace = InsertionTrace()
    parent = [encode(Op.SENSE), encode(Op.XOR), encode(Op.EMIT),
              encode(Op.JMP, -4)]
    child = parent[:-1] + [encode(Op.STORE), encode(Op.JMP, -5)]
    grandchild = child[:]
    great_grandchild = grandchild[:-1] + [encode(Op.LOAD),
                                         encode(Op.JMP, -6)]
    trace.birth(1, None, "engineered", parent, 0, 0)
    trace.birth(2, 1, "basal", child, 1, 1)
    trace.birth(3, 2, "basal", grandchild, 0, 2)
    trace.birth(4, 3, "basal", great_grandchild, 1, 3)
    assert [(m.origin, m.address, m.depth) for m in trace.carriers[4]] == [
        (2, 3, 2), (4, 4, 0),
    ]
    assert trace.summary([])["insertions_with_grandchild_retention"] == 1
    mutated = great_grandchild[:]
    mutated[3] = encode(Op.XOR)
    trace.birth(5, 4, "basal", mutated, 0, 4)
    assert [m.origin for m in trace.carriers[5]] == [4]
    trace.birth(6, 4, "programmed", great_grandchild, 0, 4)
    assert trace.carriers[6] == ()


def test_committed_report_checks_traced_position(tmp_path):
    world_dir = tmp_path / "world"
    store = StoreV2(world_dir)
    config = Config(founders=1, initial_credit=64,
                    mutation_rate=0, tape_mutation_rate=0,
                    structural_mutation_rate=1,
                    basal_replication_interval=1)
    world, _ = store.load_or_create(config)
    world.step()
    child = world.programs[2]
    inserted_at = len(world.programs[1].code) - 1
    assert len(child.code) == len(world.programs[1].code) + 1

    child.ip = len(child.code) - 1  # Execute only the moved terminal word.
    world.execute(child)
    store.save(world)
    report_path = Path(__file__).resolve().parents[2] / "scripts/electronic-v2-morphology-report.py"
    spec = importlib.util.spec_from_file_location("morphology_report", report_path)
    assert spec and spec.loader
    report_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report_module)
    before = report_module.examine(world_dir)
    assert before["verified_basal_insertions"] == 1
    assert before["long_with_verified_inserted_word_executed"] == 0

    child.ip = inserted_at
    world.execute(child)
    store.save(world)
    after = report_module.examine(world_dir)
    assert after["long_with_verified_inserted_word_executed"] == 1
    store.close()
