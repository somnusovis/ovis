"""Interior basal insertion, lineage evidence, and isolated v2.4 persistence."""
from __future__ import annotations

import json
import hashlib
import sqlite3
import subprocess
import sys
import time

import pytest

from simulation.electronic_v23 import core as old
from simulation.electronic_v24 import core as new
from simulation.electronic_v24.insertion_trace import InsertionTrace
from simulation.electronic_v24.storage import StoreV2
from simulation.electronic_v24.runtime import RuntimeV2
from simulation.electronic_v24.tui import Reader, render, request


class FixedInsertion:
    def __init__(self, address, opcode=new.Op.NOP):
        self.address = address
        self.opcode = opcode

    def randrange(self, start, stop):
        return self.address if start == 1 else 0

    def choice(self, choices):
        return self.opcode


@pytest.mark.parametrize("length", (11, 40, 95))
def test_interior_insertion_preserves_every_old_control_target(length):
    ops = (new.Op.JZ, new.Op.JNZ, new.Op.JMP, new.Op.COPY_LOOP,
           new.Op.LIT, new.Op.RESTART)
    arguments = (-127, -11, -2, 0, 17, 127)
    code = [new.encode(ops[i % len(ops)],
                       arguments[(i // len(ops) + i % len(ops)) % len(arguments)])
            for i in range(length)]
    world = new.World(new.Config(founders=1, mutation_enabled=False))
    for at in range(1, length):
        world.rng = FixedInsertion(at)
        child, recorded_at = world._insert_inside(code)
        assert recorded_at == at
        assert len(child) == length + 1
        assert new.decode(child[at])[0] == new.Op.NOP
        assert child[0] == code[0] or new.decode(code[0])[0] in (
            new.Op.JZ, new.Op.JNZ, new.Op.JMP, new.Op.COPY_LOOP)
        for source, word in enumerate(code):
            moved_source = source + int(source >= at)
            old_op, old_arg = new.decode(word)
            child_op, child_arg = new.decode(child[moved_source])
            assert child_op == old_op
            if old_op in (new.Op.JZ, new.Op.JNZ, new.Op.JMP,
                          new.Op.COPY_LOOP):
                old_target = (source + 1 + old_arg) % length
                moved_target = old_target + int(old_target >= at)
                assert (moved_source + 1 + child_arg) % (length + 1) == moved_target
            else:
                assert child[moved_source] == word


def test_basal_insertion_locus_persists_and_tracks_exact_word(tmp_path):
    cfg = new.Config(
        seed=20261007, founders=1, mutation_rate=0,
        structural_mutation_rate=1, basal_replication_interval=1,
        basal_replication_threshold=20,
    )
    world = new.World(cfg)
    world.step()
    births = [event for event in world.pending if event.kind == "BIRTH"]
    basal = next(event for event in births if event.detail["birth_mode"] == "basal")
    at = basal.detail["inserted_at"]
    assert type(at) is int and 1 <= at < len(world.programs[1].code)
    assert basal.detail["inserted_words"] == 1
    assert basal.detail["code"][at] == world.programs[basal.organism].code[at]
    trace = InsertionTrace()
    for event in births:
        detail = event.detail
        trace.birth(event.organism, detail["parent"], detail["birth_mode"],
                    detail["code"], detail["inserted_words"], event.tick,
                    detail["inserted_at"])
    assert trace.origins[basal.organism].address == at

    directory = tmp_path / "v24"
    store = StoreV2(directory)
    try:
        store.save(world, _initialize=True)
        with sqlite3.connect(store.path) as db:
            row = db.execute("SELECT inserted_at FROM ancestry WHERE id=?",
                             (basal.organism,)).fetchone()
            assert row == (at,)
            saved = db.execute("SELECT detail FROM events WHERE kind='BIRTH' "
                               "AND organism=?", (basal.organism,)).fetchone()
            assert json.loads(saved[0])["inserted_at"] == at
        restored, resumed = store.load_or_create(cfg)
        assert resumed and restored.fingerprint() == world.fingerprint()
    finally:
        store.close()
    reader = Reader(directory)
    try:
        page = reader.read(page=2, selected=basal.organism)
        assert page["selected_birth"]["inserted_at"] == at
        assert f"地址 {at}" in render(page, page=2, selected=basal.organism)
    finally:
        reader.close()


def test_insertion_trace_shifts_old_markers_and_rejects_unknown_locus():
    trace = InsertionTrace()
    base = [new.encode(new.Op.LIT, i) for i in range(5)]
    trace.birth(1, None, "engineered", base, 0, 0)
    child = base[:3] + [new.encode(new.Op.NOP, 77)] + base[3:]
    trace.birth(2, 1, "basal", child, 1, 1, 3)
    assert trace.origins[2].address == 3
    grandchild = child[:2] + [new.encode(new.Op.INC)] + child[2:]
    trace.birth(3, 2, "basal", grandchild, 1, 2, 2)
    assert any(marker.origin == 2 and marker.address == 4
               for marker in trace.carriers[3])
    changed = grandchild[:]
    changed[4] = new.encode(new.Op.DEC)
    trace.birth(4, 3, "basal", changed, 0, 3)
    assert not any(marker.origin == 2 for marker in trace.carriers[4])
    trace.birth(5, 1, "basal", child, 1, 4)
    assert 5 not in trace.origins and trace.unresolved_insertions == 1


def test_v24_refuses_old_worlds(tmp_path):
    world = new.World(new.Config(founders=1, mutation_enabled=False))
    with pytest.raises(ValueError, match="rule version"):
        old.World.restore(world.snapshot())
    with pytest.raises(ValueError, match="rule version"):
        new.World.restore(old.World(old.Config(founders=1)).snapshot())
    for old_name in ("world.sqlite3", "world-v2.sqlite3", "world-v23.sqlite3"):
        directory = tmp_path / old_name
        directory.mkdir()
        (directory / old_name).touch()
        with pytest.raises(ValueError, match="独立世界"):
            StoreV2(directory)


def test_foreign_database_is_rejected_before_any_write(tmp_path):
    directory = tmp_path / "foreign"
    directory.mkdir()
    path = directory / "world-v24.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("INSERT INTO metadata VALUES ('format','foreign-world')")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="身份不匹配"):
        StoreV2(directory)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    with sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True) as db:
        assert db.execute("SELECT count(*) FROM sqlite_master WHERE name='ancestry'").fetchone() == (0,)


@pytest.mark.parametrize(("key", "value"), (
    ("schema", "2"), ("rules", "electronic-substrate-2.3"),
))
def test_control_request_refuses_wrong_identity_before_write(tmp_path, key, value):
    directory = tmp_path / "wrong-control"
    store = StoreV2(directory)
    try:
        store.load_or_create(new.Config(founders=1, mutation_enabled=False))
    finally:
        store.close()
    with sqlite3.connect(directory / "world-v24.sqlite3") as db:
        db.execute("UPDATE metadata SET value=? WHERE key=?", (value, key))
    with pytest.raises(ValueError, match="不是 OVIS"):
        request(directory, "pause")
    with sqlite3.connect(directory / "world-v24.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone() == (0,)


@pytest.mark.parametrize("seed", (20261007, 20261019))
def test_two_internal_insertions_make_receive_exchange_order_reachable(seed):
    cfg = new.Config(seed=seed, founders=2, zones=2, mutation_enabled=False)
    world = new.World(cfg)
    receiver, donor = world.programs[1], world.programs[2]
    receiver.zone, donor.zone = 1, 0
    natural_rng = world.rng
    world.rng = FixedInsertion(7, new.Op.RECV)
    one_step, first_at = world._insert_inside(receiver.code)
    world.rng = FixedInsertion(8, new.Op.EXCHANGE)
    two_step, second_at = world._insert_inside(one_step)
    world.rng = natural_rng
    assert (first_at, second_at) == (7, 8)
    assert [new.decode(word)[0] for word in two_step[6:10]] == [
        new.Op.RESERVE, new.Op.RECV, new.Op.EXCHANGE, new.Op.COPY]
    receiver.code = two_step
    receiver.ip_counts = [0] * len(two_step)
    donor.code[1] = new.encode(new.Op.ADD)
    donor.code[-1] = new.encode(new.Op.SEND_FRAGMENT)
    donor.ip_counts = [0] * len(donor.code)
    donor.copy_start, donor.copy_end = 0, 2
    donor.ip = len(donor.code) - 1
    donor.acc = 0
    world.execute(donor)
    assert world.total_packets_sent == 1
    for _ in range(200):
        world.execute(receiver)
        if world.total_fragments_exchanged and receiver.offspring:
            break
    assert world.total_fragments_exchanged == 1
    assert receiver.offspring >= 1
    children = [p for p in world.programs.values() if p.parent == receiver.id]
    assert any(child.code[1] == new.encode(new.Op.ADD)
               and donor.id in child.donor_ids for child in children)
    world.validate()


def test_v24_checkpoint_resume_and_chinese_terminal(tmp_path):
    directory = tmp_path / "v24"
    cfg = new.Config(seed=20261007, founders=1, mutation_enabled=False)
    runtime = RuntimeV2(directory, config=cfg, rate=32)
    runtime.start()
    try:
        deadline = time.monotonic() + 3
        while runtime.world.tick < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert runtime.world.tick >= 2
        committed = runtime.control("pause")["committed_tick"]
    finally:
        runtime.close()
    restored = RuntimeV2(directory, config=cfg, rate=32)
    try:
        assert restored.resumed and restored.world.tick == committed
        assert restored.status == "paused"
    finally:
        restored.close()
    inspected = subprocess.run(
        [sys.executable, "-B", "-m", "simulation.electronic_v24",
         "inspect", str(directory / "world-v24.sqlite3")],
        check=True, capture_output=True, text=True,
    )
    assert json.loads(inspected.stdout)["rules"] == new.RULE_VERSION
    watched = subprocess.run(
        [sys.executable, "-B", "-m", "simulation.electronic_v24",
         "watch", "--once", "--page", "9", "--world", str(directory)],
        check=True, capture_output=True, text=True,
    )
    assert "电子生命 v2.4" in watched.stdout


def test_executed_site_excludes_unfunded_terminal_fetch():
    world = new.World(new.Config(founders=1, mutation_enabled=False))
    organism = world.programs[1]
    organism.code[0] = new.encode(new.Op.LIT, 37)
    organism.credit = world.config.instruction_cost / 2
    world.execute(organism)
    assert organism.acc == 0
    assert organism.ip_counts[0] == 0
    assert organism.executions == 1  # A charged attempt, not opcode dispatch.
