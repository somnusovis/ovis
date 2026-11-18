"""Isolation and heritable fragment-construction tests for rule 2.3."""
from __future__ import annotations

import json
import subprocess
import sys
import time

import pytest

from simulation.electronic_v2 import core as old
from simulation.electronic_v23 import core as new
from simulation.electronic_v23.storage import StoreV2 as StoreV23
from simulation.electronic_v23.runtime import RuntimeV2 as RuntimeV23


def _execute(world, organism, address):
    organism.ip = address
    world.execute(organism)


def _exchange_then_copy(module, seed, *, reset_cursor=False):
    cfg = module.Config(seed=seed, founders=2, zones=2,
                        mutation_enabled=False, child_credit=8)
    world = module.World(cfg)
    receiver, donor = world.programs[1], world.programs[2]
    receiver.zone, donor.zone = 1, 0
    receiver.code = [
        module.encode(module.Op.SENSE), module.encode(module.Op.XOR),
        module.encode(module.Op.EMIT), module.encode(module.Op.RESERVE),
        module.encode(module.Op.RECV), module.encode(module.Op.EXCHANGE),
        module.encode(module.Op.COPY), module.encode(module.Op.COPY_LOOP, -2),
        module.encode(module.Op.DIVIDE), module.encode(module.Op.JMP, -10),
    ]
    donor.code = [
        module.encode(module.Op.SENSE, 1), module.encode(module.Op.XOR),
        module.encode(module.Op.SEND_FRAGMENT), module.encode(module.Op.JMP, -4),
    ]
    for organism in (receiver, donor):
        organism.ip_counts = [0] * len(organism.code)
    donor.copy_start, donor.copy_end = 0, 2

    _execute(world, receiver, 3)  # Reserve the full child program.
    _execute(world, donor, 2)
    _execute(world, receiver, 4)
    _execute(world, receiver, 5)
    assert world.total_fragments_exchanged == 1
    assert receiver.copy_provenance[:2] == [donor.id, donor.id]
    if reset_cursor:
        receiver.code[2] = module.encode(module.Op.SET_COPY_TARGET, 0)
        _execute(world, receiver, 2)  # An explicit program decision overwrites.
        assert receiver.copy_cursor == 0
    for _ in range(len(receiver.child_buffer)):
        _execute(world, receiver, 6)
    assert all(receiver.copy_written)
    _execute(world, receiver, 8)
    child = world.programs[3]
    world.validate()
    return world, receiver, donor, child


def test_exchange_survives_ordinary_copy_and_is_inherited():
    for seed in (20261007, 20261019):
        old_world, old_receiver, old_donor, old_child = _exchange_then_copy(old, seed)
        new_world, new_receiver, new_donor, new_child = _exchange_then_copy(new, seed)
        assert old_child.code[0] == old_receiver.code[0]
        assert old_child.donor_ids == []
        assert new_child.code[:2] == new_donor.code[:2]
        assert new_child.code[0] != new_receiver.code[0]
        assert new_child.donor_ids == [new_donor.id]
        assert new_child.code[2:] == new_receiver.code[2:]
        assert any(event.kind == "BIRTH" and event.organism == new_child.id
                   and new_donor.id in event.detail["donor_ids"]
                   for event in new_world.pending)
        assert old_world.total_fragments_exchanged == new_world.total_fragments_exchanged


def test_explicit_cursor_reset_can_still_overwrite_exchange():
    world, receiver, donor, child = _exchange_then_copy(new, 20261007,
                                                       reset_cursor=True)
    assert child.code[0] == receiver.code[0]
    assert child.donor_ids == []
    assert world.total_fragments_exchanged == 1


def test_rule_identity_and_store_are_isolated(tmp_path):
    cfg = new.Config(founders=1, mutation_enabled=False)
    world = new.World(cfg)
    restored = new.World.restore(json.loads(json.dumps(world.snapshot())))
    assert restored.fingerprint() == world.fingerprint()
    with pytest.raises(ValueError, match="rule version"):
        old.World.restore(world.snapshot())
    with pytest.raises(ValueError, match="rule version"):
        new.World.restore(old.World(old.Config(founders=1)).snapshot())

    directory = tmp_path / "new-world"
    with_store = StoreV23(directory)
    with_store.load_or_create(cfg)
    assert with_store.path.name == "world-v23.sqlite3"
    with_store.close()
    old_directory = tmp_path / "old-world"
    old_directory.mkdir()
    (old_directory / "world-v2.sqlite3").touch()
    with pytest.raises(ValueError, match="v1/v2"):
        StoreV23(old_directory)


def test_new_world_checkpoint_resume_and_chinese_terminal(tmp_path):
    directory = tmp_path / "v23"
    cfg = new.Config(seed=20261007, founders=1, mutation_enabled=False)
    runtime = RuntimeV23(directory, config=cfg, rate=32)
    runtime.start()
    try:
        deadline = time.monotonic() + 3
        while runtime.world.tick < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert runtime.world.tick >= 2
        committed = runtime.control("pause")["committed_tick"]
    finally:
        runtime.close()
    restored = RuntimeV23(directory, config=cfg, rate=32)
    try:
        assert restored.resumed and restored.world.tick == committed
        assert restored.status == "paused"
    finally:
        restored.close()
    inspected = subprocess.run(
        [sys.executable, "-B", "-m", "simulation.electronic_v23",
         "inspect", str(directory / "world-v23.sqlite3")],
        check=True, capture_output=True, text=True,
    )
    assert json.loads(inspected.stdout)["rules"] == new.RULE_VERSION
    watched = subprocess.run(
        [sys.executable, "-B", "-m", "simulation.electronic_v23",
         "watch", "--once", "--page", "9", "--world", str(directory)],
        check=True, capture_output=True, text=True,
    )
    assert "电子生命 v2.3" in watched.stdout
