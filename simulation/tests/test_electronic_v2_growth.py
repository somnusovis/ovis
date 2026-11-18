"""Reachability and conservation tests for electronic growth paths."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from simulation.electronic_v2.core import Challenge, Config, Op, World, decode, encode
from simulation.electronic_v2.storage import StoreV2
from simulation.electronic_v2.runtime import RuntimeV2
from simulation.electronic_v2.tui import Reader, display_width, render


def at(world: World, program, address: int) -> None:
    program.ip = address
    world.execute(program)


def accounted(world: World) -> float:
    return (sum(p.credit for p in world.programs.values())
            + sum(packet.credit for queue in world.packet_queues for packet in queue)
            + sum(p.inbox.credit for p in world.programs.values()
                  if p.inbox is not None)
            + world.credits_spent + world.credits_lost)


def test_memory_task_requires_pre_due_store_and_post_due_load_after_register_clear():
    world = World(Config(founders=1, mutation_enabled=False, temporal_delay=2))
    p = world.programs[1]
    p.code = [encode(Op.XOR), encode(Op.STORE, 0),
              encode(Op.LOAD, 0), encode(Op.EMIT)]
    p.ip_counts = [0] * len(p.code)
    p.challenge = Challenge("TAPE_XOR", [11, 6], 13, 0, 2, 14)
    p.acc, p.aux = 11, 6
    at(world, p, 0)
    issued_before = world.credits_issued
    at(world, p, 1)
    assert p.tape[0] == 13
    assert p.challenge.stored_address == 0
    assert world.total_memory_stages == 1
    assert world.credits_issued > issued_before
    stage_issued = world.credits_issued
    at(world, p, 1)
    assert world.total_memory_stages == 1
    assert world.credits_issued == stage_issued
    clone = World.restore(json.loads(json.dumps(world.snapshot())))
    assert clone.fingerprint() == world.fingerprint()

    for candidate in (world, clone):
        candidate.tick = 2
        candidate._age_packets_and_tasks()
        organism = candidate.programs[1]
        assert organism.acc == organism.aux == 0
        assert not organism.challenge.recalled
        at(candidate, organism, 2)
        assert organism.challenge.recalled
        at(candidate, organism, 3)
        assert candidate.total_memory_services == 1
        candidate.validate()
    assert clone.fingerprint() == world.fingerprint()

    failed = World(Config(founders=1, mutation_enabled=False, temporal_delay=2))
    q = failed.programs[1]
    q.code = [encode(Op.LOAD), encode(Op.EMIT), encode(Op.STORE), encode(Op.NOP)]
    q.ip_counts = [0] * len(q.code)
    q.tape[0] = 13  # A coincidentally correct byte is insufficient.
    q.challenge = Challenge("TAPE_XOR", [11, 6], 13, 0, 2, 14)
    failed.tick = 2
    failed._age_packets_and_tasks()
    at(failed, q, 0)
    at(failed, q, 1)
    assert failed.total_memory_services == 0
    assert q.challenge is not None
    failed.tick = 15
    failed._age_packets_and_tasks()
    assert failed.total_task_failures == 1


def test_packet_transform_has_one_stage_reward_and_requires_valid_final_payload():
    world = World(Config(founders=2, zones=2, mutation_enabled=False))
    sender, receiver = world.programs[1], world.programs[2]
    sender.zone, receiver.zone = 0, 1
    sender.code = [encode(Op.SEND_DATA, 1)] + [encode(Op.NOP)] * 3
    receiver.code = [encode(Op.RECV), encode(Op.PACKET_XOR),
                     encode(Op.FORWARD), encode(Op.NOP)]
    sender.ip_counts = [0] * len(sender.code)
    receiver.ip_counts = [0] * len(receiver.code)
    sender.tape[:2] = [7, 13]
    at(world, sender, 0)
    at(world, receiver, 0)
    assert receiver.acc == receiver.inbox.transform_key
    issued_before = world.credits_issued
    at(world, receiver, 1)
    assert receiver.inbox.stage == 1
    assert world.total_packet_stages == 1
    assert world.credits_issued > issued_before
    stage_issued = world.credits_issued
    at(world, receiver, 1)  # Reverses the transform, invalidating delivery.
    assert receiver.inbox.stage == 0
    at(world, receiver, 2)
    assert world.total_packet_services == 0
    # The packet has moved; a second receiver can restore the required bytes.
    target = next(index for index, queue in enumerate(world.packet_queues) if queue)
    receiver.zone = target
    at(world, receiver, 0)
    at(world, receiver, 1)
    assert world.total_packet_stages == 1
    assert world.credits_issued == pytest.approx(stage_issued)
    at(world, receiver, 2)
    assert world.total_packet_services == 1
    assert accounted(world) == pytest.approx(
        world.initial_credits + world.credits_issued, abs=1e-7)
    world.validate()


def test_fragment_exchange_pays_receiver_and_living_donor_without_credit_creation():
    world = World(Config(founders=2, zones=2, mutation_enabled=False))
    donor, receiver = world.programs[1], world.programs[2]
    donor.zone, receiver.zone = 0, 1
    donor.code = [encode(Op.SEND_FRAGMENT)] * 4
    donor.copy_start, donor.copy_end = 0, 4
    receiver.code = [encode(Op.RECV), encode(Op.EXCHANGE),
                     encode(Op.COPY), encode(Op.DIVIDE)]
    donor.ip_counts = [0] * len(donor.code)
    receiver.ip_counts = [0] * len(receiver.code)
    receiver.child_buffer = [receiver.code[0], None, None, None, None]
    receiver.copy_written = [True, False, False, False, False]
    receiver.copy_provenance = [receiver.id, None, None, None, None]
    receiver.copy_target = 1
    at(world, donor, 0)
    at(world, receiver, 0)
    packet_credit = receiver.inbox.credit
    donor_before, receiver_before = donor.credit, receiver.credit
    at(world, receiver, 1)
    assert world.total_fragment_deliveries == 1
    assert receiver.credit > receiver_before
    assert receiver.credit <= receiver_before + packet_credit
    assert donor.credit > donor_before
    assert accounted(world) == pytest.approx(
        world.initial_credits + world.credits_issued, abs=1e-7)
    world.validate()


def test_one_inherited_reserve_argument_can_expand_and_reproduce_a_genome():
    world = World(Config(founders=1, mutation_enabled=False))
    parent = world.programs[1]
    inherited_length = len(parent.code)
    target_length = inherited_length + 1
    parent.code[6] = encode(Op.RESERVE, target_length)
    for generation in range(2):
        if generation:
            parent.challenge = Challenge("XOR", [3, 5], 6, 0, 0, 12)
            parent.acc, parent.aux = 3, 5
            at(world, parent, 1)
            at(world, parent, 2)
            assert parent.successes == 1
        at(world, parent, 6)
        assert len(parent.child_buffer) == target_length
        for index in range(target_length):
            at(world, parent, 7)
            at(world, parent, 8)
            if index < target_length - 1:
                assert parent.ip == 7
        assert all(parent.copy_written)
        at(world, parent, 9)
        child = max(world.programs.values(), key=lambda organism: organism.id)
        assert child.parent == parent.id
        assert len(child.code) == target_length
        assert child.code[6] == encode(Op.RESERVE, target_length)
        assert decode(child.code[-1])[0] == Op.JMP
        assert (len(child.code) + decode(child.code[-1])[1]) % len(child.code) == 0
        world.validate()
        parent = child


def test_same_tick_save_keeps_a_valid_checkpoint_chain_and_unicode_fingerprint(tmp_path):
    directory = tmp_path / "独立电子世界"
    with_store = StoreV2(directory)
    world, resumed = with_store.load_or_create(Config(founders=1))
    assert not resumed
    with_store.save(world)  # Idempotent same-tick save must not self-link.
    for _ in range(16):
        world.step()
    world.emit("NOTE", None, {"说明": "已提交"})
    with_store.save(world)
    with_store.save(world)
    rows = with_store.db.execute(
        "SELECT tick,fingerprint,previous_fingerprint,payload "
        "FROM checkpoints ORDER BY tick"
    ).fetchall()
    assert len(rows) == 2
    assert rows[0][2] is None
    assert rows[1][2] == rows[0][1]
    assert "已提交" in rows[1][3]
    with_store.close()

    reopened = StoreV2(directory)
    restored, resumed = reopened.load_or_create()
    assert resumed and restored.fingerprint() == world.fingerprint()
    with reopened.db:
        reopened.db.execute(
            "UPDATE checkpoints SET previous_fingerprint='broken' WHERE tick=?",
            (world.tick,),
        )
    reopened.close()
    corrupted = StoreV2(directory)
    with pytest.raises(ValueError, match="chain"):
        corrupted.load_or_create()
    corrupted.close()


def test_paused_world_stays_paused_after_process_restart(tmp_path):
    directory = tmp_path / "resumable"
    runtime = RuntimeV2(directory, config=Config(founders=1), rate=32)
    runtime.start()
    try:
        deadline = time.monotonic() + 3
        while runtime.world.tick < 3 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert runtime.world.tick >= 3
        saved = runtime.control("pause")["committed_tick"]
    finally:
        runtime.close()

    resumed = RuntimeV2(directory, config=Config(founders=1), rate=32)
    assert resumed.resumed and resumed.started_tick == saved
    assert resumed.status == "paused"
    resumed.start()
    try:
        time.sleep(0.12)
        assert resumed.world.tick == saved
        resumed.control("resume")
        deadline = time.monotonic() + 3
        while resumed.world.tick == saved and time.monotonic() < deadline:
            time.sleep(0.02)
        assert resumed.world.tick > saved
    finally:
        resumed.close()


def test_recoverable_long_run_rounding_does_not_change_electronic_life(tmp_path):
    directory = tmp_path / "ledger-world"
    store = StoreV2(directory)
    world, _ = store.load_or_create(Config(founders=1))
    # A valid old checkpoint may contain a small floating-point residual
    # accumulated by millions of charges.  Stay inside the original 1e-9
    # relative tolerance; a larger discrepancy must still be rejected.
    world.credits_issued = 1_000_000.0
    world.credits_spent = 1_000_000.0 - 0.00075
    world.validate()
    original = world.snapshot()
    store.save(world)
    store.close()

    runtime = RuntimeV2(directory, config=world.config, paused=True)
    try:
        assert runtime.resumed
        repaired = runtime.world.snapshot()
        for field in ("programs", "packet_queues", "banks", "rng", "config"):
            assert repaired[field] == original[field]
        assert repaired["totals"]["credits_spent"] > original["totals"]["credits_spent"]
        assert any(event.kind == "CREDIT_ROUNDING_RECONCILED"
                   for event in runtime.world.pending)
        runtime.world.validate()
        runtime.world.step()
        runtime.save()
        rows = runtime.store.db.execute(
            "SELECT tick FROM checkpoints ORDER BY tick"
        ).fetchall()
        assert rows == [(0,), (1,)]
    finally:
        runtime.close()

    invalid = World(Config(founders=1))
    invalid.credits_issued = 1_000_000.0
    invalid.credits_spent = 1_000_000.0 - 0.01
    with pytest.raises(ValueError, match="credit conservation ledger mismatch"):
        invalid.reconcile_credit_rounding()


def test_resource_earned_service_specialist_can_reproduce_without_copy_opcodes():
    cfg = Config(founders=1, mutation_enabled=False,
                 basal_replication_interval=2, basal_replication_threshold=50)
    world = World(cfg)
    specialist = world.programs[1]
    specialist.code = [encode(Op.XOR), encode(Op.EMIT),
                       encode(Op.NOP), encode(Op.NOP)]
    specialist.ip_counts = [0] * len(specialist.code)
    specialist.challenge = Challenge("XOR", [3, 5], 6, 0, 0, 12)
    specialist.acc, specialist.aux = 3, 5
    at(world, specialist, 0)
    at(world, specialist, 1)
    assert specialist.credit > cfg.basal_replication_threshold
    for _ in range(2):
        world.step()
    assert world.total_basal_births == 1
    child = world.programs[2]
    assert child.parent == specialist.id
    assert child.code == specialist.code and child.tape == specialist.tape
    event = next(e for e in world.pending if e.kind == "BIRTH" and e.organism == child.id)
    assert event.detail["birth_mode"] == "basal"
    world.validate()
    assert accounted(world) == pytest.approx(
        world.initial_credits + world.credits_issued, abs=1e-7)

    disabled = World(Config(founders=1, mutation_enabled=False,
                            basal_replication_interval=2,
                            basal_replication_threshold=50,
                            basal_replication_enabled=False))
    disabled.programs[1].credit += 7
    disabled.credits_issued += 7
    for _ in range(2):
        disabled.step()
    assert disabled.total_basal_births == 0


def test_basal_replication_can_insert_an_inherited_reachable_word():
    cfg = Config(founders=1, mutation_enabled=True, mutation_rate=0,
                 tape_mutation_rate=0, structural_mutation_rate=1,
                 child_credit=48, basal_replication_interval=1,
                 basal_replication_threshold=50)
    world = World(cfg)
    parent = world.programs[1]
    parent.code = [encode(Op.XOR), encode(Op.EMIT),
                   encode(Op.NOP), encode(Op.JMP, -4)]
    parent.ip_counts = [0] * len(parent.code)
    for organism in (parent,):
        organism.challenge = Challenge("XOR", [3, 5], 6, world.tick,
                                       world.tick, world.tick + cfg.task_window)
        organism.acc, organism.aux = 3, 5
        at(world, organism, 0)
        at(world, organism, 1)
    world.step()
    child = world.programs[2]
    assert len(child.code) == 5
    assert decode(child.code[-1]) == (Op.JMP, -5)
    birth = next(e for e in world.pending if e.kind == "BIRTH" and e.organism == 2)
    assert birth.detail["inserted_words"] == 1
    assert world.total_structural_births == 1

    child.challenge = Challenge("XOR", [3, 5], 6, world.tick,
                                world.tick, world.tick + cfg.task_window)
    child.acc, child.aux = 3, 5
    at(world, child, 0)
    at(world, child, 1)
    world.step()
    grandchild = next(p for p in world.programs.values() if p.parent == child.id)
    assert len(grandchild.code) == 6
    assert grandchild.generation == 2
    world.validate()


def test_nine_chinese_terminal_pages_are_read_only_at_80_columns(tmp_path):
    directory = tmp_path / "terminal-world"
    store = StoreV2(directory)
    world, _ = store.load_or_create(Config(founders=2))
    for _ in range(16):
        world.step()
    store.save(world)
    fingerprint = world.fingerprint()
    store.close()

    reader = Reader(directory)
    try:
        for page in range(1, 10):
            data = reader.read(page=page, selected=1)
            frame = render(data, width=80, height=24, page=page, selected=1)
            assert "OVIS｜电子生命" in frame
            assert all(display_width(line) <= 80 for line in frame.splitlines())
    finally:
        reader.close()
    check = StoreV2(directory)
    restored, resumed = check.load_or_create()
    assert resumed and restored.fingerprint() == fingerprint
    check.close()
    script = Path(__file__).resolve().parents[2] / "scripts/electronic-v2-morphology-report.py"
    output = tmp_path / "study"
    subprocess.run(
        [sys.executable, "-X", "utf8", str(script), "--world", str(directory),
         "--output-dir", str(output)],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    report = json.loads((output / "latest.json").read_text(encoding="utf-8"))
    assert report["fingerprint"] == fingerprint
    assert report["dominant"]["count"] > 0
    assert "同 tick 主导程序" in (output / "latest.md").read_text(encoding="utf-8")


def test_high_frequency_task_events_are_aggregated_without_losing_checkpoint(tmp_path):
    store = StoreV2(tmp_path / "compact-world")
    world, _ = store.load_or_create(Config(founders=2))
    for _ in range(32):
        world.step()
    store.save(world)
    assert store.db.execute(
        "SELECT count(*) FROM events WHERE kind LIKE 'TASK_%'"
    ).fetchone()[0] == 0
    sample = json.loads(store.db.execute(
        "SELECT payload FROM task_samples WHERE tick=?", (world.tick,)
    ).fetchone()[0])
    assert sum(sum(counts.values()) for counts in sample["counts"].values()) > 0
    assert sample["to_seq"] >= sample["from_seq"]
    store.save(world)
    again = json.loads(store.db.execute(
        "SELECT payload FROM task_samples WHERE tick=?", (world.tick,)
    ).fetchone()[0])
    assert again == sample
    assert store.db.execute(
        "SELECT count(*) FROM ancestry"
    ).fetchone()[0] == world.total_births
    fingerprint = world.fingerprint()
    # Existing 2.2 databases were created before the aggregate table existed.
    with store.db:
        store.db.execute("DROP TABLE task_samples")
    store.close()
    reopened = StoreV2(tmp_path / "compact-world")
    restored, resumed = reopened.load_or_create()
    assert resumed and restored.fingerprint() == fingerprint
    assert reopened.db.execute(
        "SELECT count(*) FROM task_samples"
    ).fetchone()[0] == 0
    reopened.close()
