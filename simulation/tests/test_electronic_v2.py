"""Behavioral contracts for the independent electronic-life v2 substrate.

These tests intentionally exercise observable interpreter behavior.  The v2
substrate must stay independent from the running v1 experiment; no v1 module,
checkpoint, or world directory is imported here.
"""
from __future__ import annotations

import json

import pytest

from simulation.electronic_v2.core import (
    RULE_VERSION,
    Challenge,
    Config,
    Op,
    Packet,
    World,
    decode,
    encode,
)


def run(world: World, ticks: int) -> None:
    for _ in range(ticks):
        world.step()


def execute_at(world: World, program, index: int) -> None:
    """Execute a selected inherited instruction without bypassing the VM."""

    program.ip = index
    world.execute(program)


def total_accounted_credit(world: World) -> float:
    living = sum(program.credit for program in world.programs.values())
    queued = sum(
        packet.credit for queue in world.packet_queues for packet in queue
    )
    held = sum(
        program.inbox.credit
        for program in world.programs.values()
        if program.inbox is not None
    )
    return living + queued + held + world.credits_spent + world.credits_lost


def test_v2_word_encoding_canonically_maps_every_mutated_word():
    assert RULE_VERSION == "electronic-substrate-2.2"
    for op in Op:
        for argument in (-128, -1, 0, 1, 127):
            assert decode(encode(op, argument)) == (op, argument)

    # Mutation may flip any bit.  The VM therefore normalizes the low byte to
    # a signed argument and the high byte to a valid opcode instead of raising
    # an interpreter exception for a heritable word.
    assert decode(encode(Op.NOP, 128)) == (Op.NOP, -128)
    assert decode(encode(Op.NOP, -129)) == (Op.NOP, 127)
    for word in (-1, 0, 0xFFFF, 0x1_0000, 0xABCD):
        op, argument = decode(word)
        assert isinstance(op, Op)
        assert -128 <= argument <= 127
        assert decode(encode(op, argument)) == (op, argument)


def test_private_tape_persists_across_ticks_and_controls_a_branch():
    cfg = Config(founders=1, cpu_slots=1, quantum=1, mutation_enabled=False)
    world = World(cfg)
    program = world.programs[1]
    program.code = [
        encode(Op.LIT, 7),
        encode(Op.STORE, 0),
        encode(Op.LOAD, 0),
        encode(Op.JZ, 1),
        encode(Op.LIT, 99),
        encode(Op.LIT, 42),
    ]

    world.step()  # LIT 7
    world.step()  # STORE survives the tick boundary
    world.step()  # LOAD observes the stored value
    assert program.tape[0] == 7
    assert program.acc == 7

    execute_at(world, program, 3)
    assert program.ip == 4  # non-zero state does not take JZ
    execute_at(world, program, 4)
    assert program.acc == 99

    program.tape[0] = 0
    execute_at(world, program, 2)
    execute_at(world, program, 3)
    assert program.ip == 5  # zero state skips the alternative instruction
    execute_at(world, program, 5)
    assert program.acc == 42


def test_private_tape_is_inherited_exactly_when_mutation_is_disabled():
    world = World(Config(founders=1, mutation_enabled=False))
    parent = world.programs[1]
    parent.tape[:] = [(index * 17 + 3) & 0xFF for index in range(len(parent.tape))]
    parent.child_buffer = parent.code[:]
    parent.copy_written = [True] * len(parent.code)
    parent.copy_cursor = len(parent.code)
    execute_at(world, parent, parent.code.index(encode(Op.DIVIDE)))

    children = [program for program in world.programs.values() if program.parent == parent.id]
    assert len(children) == 1
    assert children[0].code == parent.code
    assert children[0].tape == parent.tape
    assert children[0].tape is not parent.tape


def test_fold3_requires_the_second_phase_before_reward():
    world = World(Config(founders=1, mutation_enabled=False))
    program = world.programs[1]
    program.code = [encode(Op.XOR), encode(Op.TASK_NEXT), encode(Op.ADD), encode(Op.EMIT)]
    expected = ((3 ^ 5) + 7) & 0xFF

    program.challenge = Challenge("FOLD3", [3, 5, 7], expected, 0, 0, 20)
    program.acc, program.aux = 3, 5
    execute_at(world, program, 0)
    execute_at(world, program, 3)  # correct first-phase value, incomplete task
    assert world.total_services == 0
    assert program.failures == 1
    assert program.challenge is None

    program.challenge = Challenge("FOLD3", [3, 5, 7], expected, 0, 0, 20)
    program.acc, program.aux = 3, 5
    for index in range(4):
        execute_at(world, program, index)
    assert world.total_services == 1
    assert program.successes == 1


def test_delayed_task_requires_state_to_survive_until_due_tick():
    world = World(Config(founders=1, mutation_enabled=False, temporal_delay=3))
    program = world.programs[1]
    program.code = [encode(Op.XOR), encode(Op.EMIT)]
    program.challenge = Challenge("DELAY_XOR", [11, 6], 11 ^ 6, 0, 3, 12)
    program.acc, program.aux = 11, 6

    execute_at(world, program, 0)
    remembered = program.acc
    execute_at(world, program, 1)
    assert program.challenge is not None  # early submit cannot consume the task
    assert world.total_services == 0

    world.tick = 3
    assert program.acc == remembered
    execute_at(world, program, 1)
    assert program.challenge is None
    assert world.total_services == 1


def test_data_packet_transfer_is_bounded_and_credit_conserving():
    cfg = Config(
        founders=2,
        zones=2,
        packet_capacity=1,
        packet_payload_words=3,
        max_fragment_words=3,
        mutation_enabled=False,
    )
    world = World(cfg)
    sender, receiver = world.programs[1], world.programs[2]
    sender.zone, receiver.zone = 0, 1
    sender.tape[:4] = [11, 22, 33, 44]
    sender.code = [encode(Op.SEND_DATA, 2)]  # length is arg + 1, capped at 3
    receiver.code = [encode(Op.RECV), encode(Op.ABSORB)]
    before = total_accounted_credit(world)

    world.execute(sender)
    assert len(world.packet_queues[1]) == 1
    packet = world.packet_queues[1][0]
    assert packet.payload == [11, 22, 33]
    assert packet.credit == pytest.approx(cfg.packet_credit)
    assert sender.packets_sent == 1

    # A full queue rejects the second packet without charging its transfer.
    sender_credit = sender.credit
    world.execute(sender)
    assert len(world.packet_queues[1]) == cfg.packet_capacity
    assert sender.credit == pytest.approx(sender_credit - cfg.instruction_cost)

    execute_at(world, receiver, 0)
    assert not world.packet_queues[1]
    assert receiver.tape[:3] == [11, 22, 33]
    assert receiver.inbox is not None
    assert receiver.packets_received == 1
    execute_at(world, receiver, 1)
    assert receiver.inbox is not None  # data remains after its credit is absorbed
    assert receiver.inbox.credit == 0
    assert total_accounted_credit(world) == pytest.approx(before, abs=1e-8)


def test_packet_ttl_expires_and_releases_its_credit():
    cfg = Config(founders=1, zones=2, packet_ttl=2, mutation_enabled=False)
    world = World(cfg)
    sender = world.programs[1]
    sender.zone = 0
    sender.tape[0] = 91
    sender.code = [encode(Op.SEND_DATA, 0)]
    world.execute(sender)
    assert world.queued_packets == 1
    packet_credit = world.packet_queues[1][0].credit

    sender.code = [encode(Op.NOP)]
    run(world, 2)
    assert world.queued_packets == 0
    assert world.total_packets_expired == 1
    assert world.credits_lost >= packet_credit
    assert any(event.kind == "PACKET_EXPIRED" for event in world.pending)


def test_program_controlled_copy_span_builds_the_selected_child_program():
    world = World(Config(
        founders=1,
        mutation_enabled=False,
        max_fragment_words=8,
        packet_payload_words=8,
    ))
    parent = world.programs[1]
    parent.code = [
        encode(Op.SET_COPY_START, 4),
        encode(Op.SET_COPY_END, 8),
        encode(Op.SET_COPY_TARGET, 0),
        encode(Op.RESERVE, 4),
        encode(Op.COPY),
        encode(Op.LIT, 9),
        encode(Op.INC),
        encode(Op.DIVIDE),
    ]
    for index in range(4):
        execute_at(world, parent, index)
    for _ in range(4):
        execute_at(world, parent, 4)
    expected = parent.code[4:8]
    assert parent.child_buffer == expected
    assert parent.copy_written == [True] * 4

    execute_at(world, parent, 7)
    child = max(world.programs.values(), key=lambda program: program.id)
    assert child.parent == parent.id
    assert child.code == expected
    assert len(child.code) == world.config.min_genome


def test_incomplete_or_out_of_range_copy_cannot_divide():
    world = World(Config(founders=1, mutation_enabled=False))
    parent = world.programs[1]
    births = world.total_births
    parent.copy_start = 0
    parent.copy_end = 4
    parent.copy_target = 250
    parent.child_buffer = [None] * 4
    parent.copy_written = [False] * 4
    parent.copy_cursor = 0
    for _ in range(4):
        world._copy_one(parent)
    assert parent.copy_written == [False] * 4
    world._divide(parent)
    assert world.total_births == births
    assert len(world.programs) == 1


def test_genome_fragment_exchange_preserves_words_and_records_donor():
    cfg = Config(
        founders=2,
        zones=2,
        packet_payload_words=4,
        max_fragment_words=4,
        mutation_enabled=False,
    )
    world = World(cfg)
    donor, recipient = world.programs[1], world.programs[2]
    donor.zone, recipient.zone = 0, 1
    donor.code = [
        encode(Op.LIT, -7),
        encode(Op.JNZ, 2),
        encode(Op.ADD, 0),
        encode(Op.SEND_FRAGMENT),
    ]
    donor.copy_start, donor.copy_end = 0, 3
    donor.acc = 0
    execute_at(world, donor, 3)
    assert world.packet_queues[1][0].payload == donor.code[:3]

    recipient.code = [
        encode(Op.RECV),
        encode(Op.EXCHANGE),
        encode(Op.DIVIDE),
        encode(Op.NOP),
    ]
    recipient.copy_target = 1
    recipient.child_buffer = [recipient.code[0], None, None, None]
    recipient.copy_written = [True, False, False, False]
    recipient.copy_provenance = [recipient.id, None, None, None]
    execute_at(world, recipient, 0)
    execute_at(world, recipient, 1)
    assert recipient.child_buffer[1:] == donor.code[:3]
    assert recipient.copy_written == [True] * 4
    assert recipient.inbox is None
    assert world.total_fragments_exchanged == 1
    event = next(event for event in reversed(world.pending)
                 if event.kind == "FRAGMENT_EXCHANGED")
    assert event.detail["origin"] == donor.id

    execute_at(world, recipient, 2)
    child = max(world.programs.values(), key=lambda program: program.id)
    assert child.parent == recipient.id
    assert child.code[1:] == donor.code[:3]
    assert child.donor_ids == [donor.id]
    birth = next(event for event in reversed(world.pending)
                 if event.kind == "BIRTH" and event.organism == child.id)
    assert birth.detail["donor_ids"] == [donor.id]
    assert birth.detail["recombined"] is True


def test_seeded_world_is_deterministic_and_another_seed_diverges():
    cfg = Config(seed=71, founders=4, max_population=64, mutation_rate=0.03)
    first = World(cfg)
    second = World(cfg)
    other = World(Config(**{**first.snapshot()["config"], "seed": 72}))
    for _ in range(180):
        first.step()
        second.step()
        other.step()
        assert first.fingerprint() == second.fingerprint()
    assert first.fingerprint() != other.fingerprint()


def test_snapshot_restores_tape_task_packet_and_partial_copy_midflight():
    cfg = Config(founders=2, zones=2, mutation_enabled=False)
    original = World(cfg)
    first, second = original.programs[1], original.programs[2]
    first.tape[:3] = [8, 13, 21]
    first.challenge = Challenge("DELAY_XOR", [8, 13], 5, 0, 3, 15)
    first.acc, first.aux = 5, 13
    first.child_buffer = [first.code[0], None, None, None]
    first.copy_written = [True, False, False, False]
    first.copy_provenance = [first.id, None, None, None]
    first.copy_start, first.copy_end, first.copy_target, first.copy_cursor = 1, 4, 1, 0
    original.packet_queues[1].append(Packet(
        id=original.next_packet_id,
        origin=first.id,
        sender=first.id,
        kind="data",
        payload=[34, 55],
        credit=cfg.packet_credit,
        ttl=9,
        created=original.tick,
    ))
    original.next_packet_id += 1
    first.credit -= cfg.packet_credit
    second.inbox = Packet(
        id=original.next_packet_id,
        origin=first.id,
        sender=first.id,
        kind="genome",
        payload=first.code[:2],
        credit=cfg.packet_credit,
        ttl=7,
        created=original.tick,
    )
    original.next_packet_id += 1
    first.credit -= cfg.packet_credit

    restored = World.restore(json.loads(json.dumps(original.snapshot())))
    assert restored.fingerprint() == original.fingerprint()
    for _ in range(120):
        original.step()
        restored.step()
        assert restored.fingerprint() == original.fingerprint()


def test_population_memory_cpu_packets_and_credit_remain_bounded():
    cfg = Config(
        seed=9,
        founders=4,
        max_population=24,
        memory_words=384,
        cpu_slots=32,
        quantum=4,
        zones=2,
        packet_capacity=3,
        packet_payload_words=3,
        max_fragment_words=8,
        packet_send_limit=2,
    )
    world = World(cfg)
    # Exercise both packet kinds heavily; capacity and per-tick send limits must
    # remain hard ceilings even when every living program sends.
    for program in world.programs.values():
        program.code = [encode(Op.SEND_DATA, 2), encode(Op.SEND_FRAGMENT)]

    for _ in range(160):
        world.step()
        assert len(world.programs) <= cfg.max_population
        assert world.used_memory <= cfg.memory_words
        assert world.last_slots <= cfg.cpu_slots
        assert world.queued_packets <= cfg.zones * cfg.packet_capacity
        assert all(len(queue) <= cfg.packet_capacity for queue in world.packet_queues)
        assert all(
            0 < len(packet.payload) <= cfg.packet_payload_words
            for queue in world.packet_queues for packet in queue
        )
        assert all(0 <= bank <= cfg.bank_capacity for bank in world.banks)
        assert total_accounted_credit(world) == pytest.approx(
            world.initial_credits + world.credits_issued, abs=1e-6
        )


def test_restore_rejects_v1_schema_and_broken_resource_bounds():
    world = World(Config(founders=1))
    snapshot = json.loads(json.dumps(world.snapshot()))
    snapshot["schema"] = 1
    snapshot["rules"] = "electronic-substrate-1"
    with pytest.raises(ValueError, match="schema|rule"):
        World.restore(snapshot)

    snapshot = json.loads(json.dumps(world.snapshot()))
    snapshot["programs"][0]["tape"].append(0)
    with pytest.raises(ValueError, match="tape"):
        World.restore(snapshot)

    snapshot = json.loads(json.dumps(world.snapshot()))
    raw_packet = {
        "id": 999,
        "origin": 1,
        "sender": 1,
        "kind": "data",
        "payload": [1],
        "credit": 1.0,
        "ttl": 1,
        "created": 0,
        "hops": 0,
        "transforms": 0,
    }
    snapshot["packet_queues"][0] = [raw_packet] * (world.config.packet_capacity + 1)
    with pytest.raises(ValueError, match="capacity"):
        World.restore(snapshot)
