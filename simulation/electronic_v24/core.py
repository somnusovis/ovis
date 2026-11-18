"""Electronic-life substrate v2.

This module is deliberately independent from :mod:`simulation.electronic`.
It is a deterministic, bounded interpreter rather than a Python/OS execution
environment.  A genome is a sequence of 16-bit words.  The high byte selects
an opcode and the low byte is that instruction's signed argument.  Keeping the
argument in the inherited word lets control flow, private memory use, message
routing and replication geometry all evolve through the same mutation path.

The environment is engineered.  Observing inheritance or selection inside it
does not by itself establish open-ended evolution.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from enum import IntEnum
import hashlib
import json
import math
import random
from typing import Iterable


RULE_VERSION = "electronic-substrate-2.4"
SNAPSHOT_SCHEMA = 2
WORD_MASK = 0xFFFF
BYTE_MASK = 0xFF
MAX_COUNTER = (1 << 63) - 1


class Op(IntEnum):
    """Instructions understood by the bounded v2 interpreter.

    A few aliases are intentional: the long names make experiments readable,
    while the short names are convenient in hand-written seed programs.
    """

    NOP = 0
    LIT = 1
    LOAD = 2
    READ_DATA = 2
    STORE = 3
    WRITE = 3
    SEEK = 4
    SWAP = 5
    INC = 6
    DEC = 7
    XOR = 8
    ADD = 9
    NAND = 10
    SENSE = 11
    TASK_NEXT = 12
    EMIT = 13
    JZ = 14
    IFZERO = 14
    JNZ = 15
    JMP = 16
    JUMP = 16
    RECV = 17
    ABSORB = 18
    PACKET_XOR = 19
    SEND_DATA = 20
    SEND = 20
    FORWARD = 21
    SEND_FRAGMENT = 22
    SET_COPY_START = 23
    SET_SRC = 23
    SET_COPY_END = 24
    SET_LEN = 24
    SET_COPY_TARGET = 25
    SET_DST = 25
    RESERVE = 26
    COPY = 27
    COPY_LOOP = 28
    EXCHANGE = 29
    SPLICE = 29
    DIVIDE = 30
    HOP = 31
    RESTART = 32


_CANONICAL_OPS = tuple(Op)
INSTRUCTION_SET_SHA256 = hashlib.sha256(json.dumps(
    [(op.value, op.name) for op in _CANONICAL_OPS],
    separators=(",", ":"),
).encode("ascii")).hexdigest()


def encode(op: Op | int, arg: int = 0) -> int:
    """Encode one valid opcode and one integer argument.

    Arguments are normalized through their low byte, so ``128`` and ``-128``
    deliberately encode identically.  Opcodes are not silently truncated:
    mutated words are canonicalized by :func:`decode`, while callers of this
    constructor must name an instruction that actually exists.
    """

    if isinstance(op, Op):
        opcode = int(op)
    elif type(op) is int:
        try:
            opcode = int(Op(op))
        except ValueError as exc:
            raise ValueError(f"unknown opcode {op}") from exc
    else:
        raise TypeError("opcode must be Op or int")
    if type(arg) is not int:
        raise TypeError("instruction argument must be int")
    return (opcode << 8) | (arg & BYTE_MASK)


def decode(word: int) -> tuple[Op, int]:
    """Decode any integer deterministically; every mutated word remains valid."""

    if type(word) is not int:
        raise TypeError("inherited word must be int")
    value = word & WORD_MASK
    op = _CANONICAL_OPS[((value >> 8) & BYTE_MASK) % len(_CANONICAL_OPS)]
    raw = value & BYTE_MASK
    return op, raw - 256 if raw >= 128 else raw


# The founder solves the common XOR and delayed-XOR channels and copies its
# whole genome.  SET_COPY_END 0 means "current genome length" and RESERVE 0
# means "reserve current genome length".
SEED_PROGRAM = [
    encode(Op.SENSE),
    encode(Op.XOR),
    encode(Op.EMIT),
    encode(Op.SET_COPY_START, 0),
    encode(Op.SET_COPY_END, 0),
    encode(Op.SET_COPY_TARGET, 0),
    encode(Op.RESERVE, 0),
    encode(Op.COPY),
    encode(Op.COPY_LOOP, -2),
    encode(Op.DIVIDE),
    encode(Op.JMP, -11),
]

TASK_NAMES = ("XOR", "ADD", "NAND", "FOLD3", "DELAY_XOR", "TAPE_XOR")


@dataclass(frozen=True)
class Config:
    """All logical and host-independent bounds for one world.

    Defaults leave ample headroom on a two-vCPU VM.  ``cpu_slots`` is an
    interpreter budget, and ``memory_words`` is a logical substrate ledger;
    neither value is an OS allocation per organism.
    """

    seed: int = 20261002
    founders: int = 16
    max_population: int = 384
    memory_words: int = 16384
    cpu_slots: int = 3072
    quantum: int = 8
    zones: int = 4
    tape_words: int = 16
    min_genome: int = 4
    max_genome: int = 96
    max_fragment_words: int = 24
    packet_capacity: int = 96
    packet_payload_words: int = 12
    packet_ttl: int = 24
    packet_send_limit: int = 64
    trace_edge_limit: int = 32
    private_tape_enabled: bool = True
    tape_inheritance_enabled: bool = True
    stateful_tasks_enabled: bool = True
    packets_enabled: bool = True
    fragment_exchange_enabled: bool = True
    variable_copy_enabled: bool = True
    supply_per_zone: float = 18.0
    bank_capacity: float = 120.0
    task_reward: float = 7.0
    instruction_cost: float = 0.03
    memory_rent: float = 0.001
    initial_credit: float = 48.0
    credit_cap: float = 128.0
    child_credit: float = 12.0
    divide_cost: float = 1.5
    packet_credit: float = 1.0
    packet_delivery_reward: float = 2.0
    packet_stage_reward: float = 0.75
    fragment_delivery_reward: float = 0.75
    memory_task_reward: float = 14.0
    memory_stage_reward: float = 2.0
    mutation_rate: float = 0.008
    tape_mutation_rate: float = 0.004
    mutation_enabled: bool = True
    season_ticks: int = 1600
    task_window: int = 12
    temporal_delay: int = 2
    checkpoint_interval: int = 16
    basal_replication_interval: int = 128
    basal_replication_threshold: float = 64.0
    basal_replication_enabled: bool = True
    structural_mutation_rate: float = 0.02

    def __post_init__(self) -> None:
        integer_fields = (
            "seed", "founders", "max_population", "memory_words", "cpu_slots",
            "quantum", "zones", "tape_words", "min_genome", "max_genome",
            "max_fragment_words", "packet_capacity", "packet_payload_words",
            "packet_ttl", "packet_send_limit", "season_ticks", "task_window",
            "temporal_delay", "trace_edge_limit", "checkpoint_interval",
            "basal_replication_interval",
        )
        for name in integer_fields:
            value = getattr(self, name)
            floor = 0 if name == "seed" else 1
            if type(value) is not int or value < floor:
                raise ValueError(f"{name} must be an integer >= {floor}")
        positive_floats = (
            "supply_per_zone", "bank_capacity", "task_reward",
            "instruction_cost", "memory_rent", "initial_credit", "credit_cap",
            "child_credit", "divide_cost", "packet_credit",
            "packet_delivery_reward", "packet_stage_reward",
            "fragment_delivery_reward", "memory_task_reward",
            "memory_stage_reward",
            "basal_replication_threshold",
        )
        for name in positive_floats:
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, float(value))
        rates = (self.mutation_rate, self.tape_mutation_rate,
                 self.structural_mutation_rate)
        if (type(self.mutation_enabled) is not bool
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(value) or not 0 <= value <= 1
                       for value in rates)):
            raise ValueError("invalid mutation setting")
        object.__setattr__(self, "mutation_rate", float(self.mutation_rate))
        object.__setattr__(self, "tape_mutation_rate", float(self.tape_mutation_rate))
        object.__setattr__(self, "structural_mutation_rate",
                           float(self.structural_mutation_rate))
        for name in (
            "private_tape_enabled", "tape_inheritance_enabled",
            "stateful_tasks_enabled", "packets_enabled", "fragment_exchange_enabled",
            "variable_copy_enabled",
            "basal_replication_enabled",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be bool")
        if not self.min_genome <= len(SEED_PROGRAM) <= self.max_genome:
            raise ValueError("genome bounds exclude the founder")
        if self.max_fragment_words > self.max_genome:
            raise ValueError("fragment bound exceeds genome bound")
        if self.packet_payload_words > self.max_fragment_words:
            raise ValueError("packet payload bound exceeds fragment bound")
        if self.founders > self.max_population:
            raise ValueError("founders exceed population capacity")
        founder_words = self.founders * (len(SEED_PROGRAM) + self.tape_words)
        if founder_words > self.memory_words:
            raise ValueError("founders exceed logical memory capacity")
        if self.initial_credit > self.credit_cap:
            raise ValueError("initial credit exceeds cap")
        if self.child_credit + self.divide_cost >= self.credit_cap:
            raise ValueError("credit cap makes division unreachable")
        if not self.child_credit + self.divide_cost <= self.basal_replication_threshold <= self.credit_cap:
            raise ValueError("basal replication threshold outside viable credit range")


@dataclass
class Challenge:
    """One environmental service request held by an organism."""

    kind: str
    inputs: list[int]
    expected: int
    opened: int
    due: int
    deadline: int
    phase: int = 0
    stored_address: int | None = None
    stored_tick: int | None = None
    cleared: bool = False
    recalled: bool = False
    stage_rewarded: bool = False


@dataclass
class Packet:
    """A bounded resource/data or genome-fragment packet."""

    id: int
    origin: int
    sender: int
    kind: str
    payload: list[int]
    credit: float
    ttl: int
    created: int
    hops: int = 0
    transforms: int = 0
    stage: int = 0
    transform_key: int = 0
    target_checksum: int = 0
    rewarded: bool = False
    stage_rewarded: bool = False
    source_genotype: str = ""
    source_start: int = 0
    source_end: int = 0


@dataclass
class Program:
    id: int
    parent: int | None
    generation: int
    born: int
    zone: int
    code: list[int]
    credit: float
    tape: list[int]
    ip: int = 0
    acc: int = 0
    aux: int = 0
    data_head: int = 0
    challenge: Challenge | None = None
    inbox: Packet | None = None
    copy_start: int = 0
    copy_end: int = 0
    copy_target: int = 0
    child_buffer: list[int | None] | None = None
    copy_written: list[bool] | None = None
    copy_provenance: list[int | None] | None = None
    copy_donors: list[int] = field(default_factory=list)
    copy_segments: list[dict] = field(default_factory=list)
    copy_cursor: int = 0
    donor_ids: list[int] = field(default_factory=list)
    donor_segments: list[dict] = field(default_factory=list)
    offspring: int = 0
    executions: int = 0
    successes: int = 0
    failures: int = 0
    inherited_changes: int = 0
    code_changes: int = 0
    tape_changes: int = 0
    fragments_sent: int = 0
    fragments_received: int = 0
    packets_sent: int = 0
    packets_received: int = 0
    packets_transformed: int = 0
    packets_forwarded: int = 0
    packet_services: int = 0
    ip_counts: list[int] = field(default_factory=list)
    edge_counts: dict[str, int] = field(default_factory=dict)
    previous_ip: int | None = None
    last_op: str = "NEW"
    last_basal_tick: int = 0

    @property
    def genotype(self) -> str:
        raw = b"".join((int(word) & WORD_MASK).to_bytes(2, "big") for word in self.code)
        return hashlib.sha256(raw).hexdigest()[:12]

    @property
    def heredity_id(self) -> str:
        """Digest of both inherited code and the current private data tape."""

        code = b"".join((int(word) & WORD_MASK).to_bytes(2, "big") for word in self.code)
        tape = bytes(int(value) & BYTE_MASK for value in self.tape)
        return hashlib.sha256(code + b"\xffTAPE\x00" + tape).hexdigest()[:12]

    @property
    def task_phase(self) -> int:
        return self.challenge.phase if self.challenge is not None else 0

    @property
    def held_packet(self) -> Packet | None:
        """Readable alias used by observers."""

        return self.inbox

    @property
    def reserved(self) -> int:
        return len(self.child_buffer) if self.child_buffer is not None else 0


@dataclass(frozen=True)
class Event:
    seq: int
    tick: int
    kind: str
    organism: int | None
    detail: dict = field(default_factory=dict)


_TOTAL_FIELDS = (
    "total_births", "total_deaths", "mutated_births", "tape_mutated_births",
    "descendant_births", "max_generation", "total_instructions",
    "total_services", "total_task_failures", "total_packets_sent",
    "total_packets_received", "total_packets_expired", "total_packet_transforms",
    "total_packet_forwards", "total_fragments_exchanged",
    "total_recombined_births", "total_packet_services", "credits_issued",
    "total_memory_services", "total_memory_stages", "total_packet_stages",
    "total_fragment_deliveries", "total_basal_births",
    "total_structural_births",
    "credits_spent", "credits_lost", "initial_credits", "last_slots",
    "last_births", "last_deaths", "last_services", "last_packets",
)
_FLOAT_TOTAL_FIELDS = {
    "credits_issued", "credits_spent", "credits_lost", "initial_credits",
}
_PROGRAM_COUNTER_FIELDS = (
    "offspring", "executions", "successes", "failures", "inherited_changes",
    "code_changes", "tape_changes", "fragments_sent", "fragments_received",
    "packets_sent", "packets_received", "packets_transformed",
    "packets_forwarded", "packet_services",
)


class World:
    """A deterministic v2 instruction ecology with fixed resource ceilings."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.rng = random.Random(self.config.seed)
        self.tick = 0
        self.next_id = 1
        self.next_packet_id = 1
        self.event_seq = 0
        self.programs: dict[int, Program] = {}
        self.packet_queues: list[deque[Packet]] = [deque() for _ in range(self.config.zones)]
        self.banks = [self.config.bank_capacity] * self.config.zones
        self.packet_sends = [0] * self.config.zones
        self.pending: list[Event] = []
        self.recent: deque[Event] = deque(maxlen=160)
        self.total_births = 0
        self.total_deaths = 0
        self.mutated_births = 0
        self.tape_mutated_births = 0
        self.descendant_births = 0
        self.max_generation = 0
        self.total_instructions = 0
        self.total_services = 0
        self.total_task_failures = 0
        self.total_packets_sent = 0
        self.total_packets_received = 0
        self.total_packets_expired = 0
        self.total_packet_transforms = 0
        self.total_packet_forwards = 0
        self.total_fragments_exchanged = 0
        self.total_recombined_births = 0
        self.total_packet_services = 0
        self.total_memory_services = 0
        self.total_memory_stages = 0
        self.total_packet_stages = 0
        self.total_fragment_deliveries = 0
        self.total_basal_births = 0
        self.total_structural_births = 0
        self.credits_issued = 0.0
        self.credits_spent = 0.0
        self.credits_lost = 0.0
        self.last_slots = 0
        self.last_births = 0
        self.last_deaths = 0
        self.last_services = 0
        self.last_packets = 0
        for index in range(self.config.founders):
            self._new(SEED_PROGRAM[:], None, 0, index % self.config.zones,
                      self.config.initial_credit, birth_mode="engineered")
        self.initial_credits = sum(p.credit for p in self.programs.values())
        self.emit("WORLD_CREATED", None, {
            "rule_version": RULE_VERSION,
            "seed": self.config.seed,
            "engineered_seed": True,
        })

    @property
    def packets(self) -> list[deque[Packet]]:
        """Compatibility/readability alias for the per-zone queues."""

        return self.packet_queues

    def emit(self, kind: str, organism: int | None, detail: dict | None = None) -> None:
        self.event_seq += 1
        event = Event(self.event_seq, self.tick, kind, organism, detail or {})
        self.pending.append(event)
        self.recent.append(event)

    def drain_events(self) -> list[Event]:
        events, self.pending = self.pending, []
        return events

    def _new(self, code: Iterable[int], parent: int | None, generation: int,
             zone: int, credit: float, changes: int = 0,
             tape: Iterable[int] | None = None, tape_changes: int = 0,
             donor_ids: Iterable[int] = (),
             donor_segments: Iterable[dict] = (),
             birth_mode: str = "programmed",
             inserted_words: int = 0,
             inserted_at: int | None = None) -> Program:
        raw_code = list(code)
        if any(type(word) is not int for word in raw_code):
            raise TypeError("inherited code words must be int")
        normalized = [word & WORD_MASK for word in raw_code]
        if not self.config.min_genome <= len(normalized) <= self.config.max_genome:
            raise ValueError("inherited genome outside configured bounds")
        if inserted_at is not None and (birth_mode != "basal" or inserted_words != 1
                                        or type(inserted_at) is not int
                                        or not 1 <= inserted_at < len(normalized) - 1):
            raise ValueError("invalid basal insertion locus")
        if birth_mode == "basal" and inserted_words == 1 and inserted_at is None:
            raise ValueError("basal insertion locus is required")
        raw_tape = [0] * self.config.tape_words if tape is None else list(tape)
        if any(type(value) is not int for value in raw_tape):
            raise TypeError("inherited tape words must be int")
        inherited_tape = ([0] * self.config.tape_words if tape is None else
                          [value & BYTE_MASK for value in raw_tape])
        if len(inherited_tape) != self.config.tape_words:
            raise ValueError("inherited tape has wrong size")
        normalized_donors = sorted(set(donor_ids))
        if any(type(value) is not int or value <= 0 for value in normalized_donors):
            raise ValueError("invalid fragment donor id")
        normalized_segments = [dict(segment) for segment in donor_segments]
        p = Program(
            id=self.next_id,
            parent=parent,
            generation=generation,
            born=self.tick,
            zone=zone % self.config.zones,
            code=normalized,
            credit=float(credit),
            tape=inherited_tape,
            inherited_changes=changes + tape_changes,
            code_changes=changes,
            tape_changes=tape_changes,
            donor_ids=normalized_donors,
            donor_segments=normalized_segments,
            ip_counts=[0] * len(normalized),
            last_basal_tick=self.tick,
        )
        self.next_id += 1
        self.programs[p.id] = p
        self.total_births += 1
        self.max_generation = max(self.max_generation, generation)
        if parent is not None:
            self.descendant_births += 1
            self.mutated_births += int(changes > 0)
            self.tape_mutated_births += int(tape_changes > 0)
            self.total_recombined_births += int(bool(p.donor_ids))
            self.total_structural_births += int(inserted_words > 0)
        self.emit("BIRTH", p.id, {
            "parent": parent,
            "generation": generation,
            "genotype": p.genotype,
            "heredity_id": p.heredity_id,
            "code": p.code[:],
            "tape": p.tape[:],
            "changes": changes + tape_changes,
            "code_changes": changes,
            "tape_changes": tape_changes,
            "donor_ids": p.donor_ids[:],
            "donor": p.donor_ids[0] if p.donor_ids else None,
            "donor_segments": [dict(segment) for segment in p.donor_segments],
            "donor_detail": {
                "donor_ids": p.donor_ids[:],
                "segments": [dict(segment) for segment in p.donor_segments],
            },
            "recombined": bool(p.donor_ids),
            "zone": p.zone,
            "credit": credit,
            "birth_mode": birth_mode,
            "inserted_words": inserted_words,
            "inserted_at": inserted_at,
        })
        return p

    @property
    def used_memory(self) -> int:
        organism_words = sum(
            len(p.code) + len(p.tape) + p.reserved
            + (len(p.inbox.payload) if p.inbox is not None else 0)
            for p in self.programs.values()
        )
        queued_words = sum(len(packet.payload) for queue in self.packet_queues for packet in queue)
        return organism_words + queued_words

    @property
    def queued_packets(self) -> int:
        return sum(len(queue) for queue in self.packet_queues)

    def charge(self, p: Program, cost: float) -> None:
        paid = min(p.credit, max(0.0, float(cost)))
        p.credit -= paid
        self.credits_spent += paid

    def _lose_packet(self, packet: Packet) -> None:
        self.credits_lost += packet.credit

    def _die(self, p: Program) -> None:
        self.credits_lost += p.credit
        if p.inbox is not None:
            self._lose_packet(p.inbox)
        self.total_deaths += 1
        self.emit("DEATH", p.id, {
            "cause": "execution_credit_exhausted",
            "parent": p.parent,
            "generation": p.generation,
            "genotype": p.genotype,
            "age": self.tick - p.born,
            "offspring": p.offspring,
            "executions": p.executions,
        })
        del self.programs[p.id]

    def reconcile_credit_rounding(self) -> float:
        """Reconcile only floating-point drift already accepted by validation.

        The long-lived world's spent counter is a sum of millions of tiny
        charges.  Ordinary float addition gradually loses low bits; the
        resulting residual can reach the existing strict ledger tolerance
        even though no credit changed hands.  This adjusts the accounting
        counter only when the residual is inside that *same* tolerance and
        already exceeds half of it.  It never changes a program, packet,
        resource bank, RNG state or evolutionary rule.  The event makes the
        adjustment visible in the checkpoint's audit trail.
        """

        accounted = (
            sum(p.credit for p in self.programs.values())
            + sum(packet.credit for queue in self.packet_queues for packet in queue)
            + sum(p.inbox.credit for p in self.programs.values()
                  if p.inbox is not None)
            + self.credits_spent + self.credits_lost
        )
        expected = self.initial_credits + self.credits_issued
        tolerance = max(1e-7, abs(expected) * 1e-9)
        adjustment = expected - accounted
        if abs(adjustment) > tolerance:
            raise ValueError("credit conservation ledger mismatch")
        if abs(adjustment) <= tolerance / 2:
            return 0.0
        self.credits_spent += adjustment
        self.emit("CREDIT_ROUNDING_RECONCILED", None, {
            "adjustment": adjustment,
            "prior_tolerance": tolerance,
            "biological_state_unchanged": True,
        })
        return adjustment

    def task_weights(self, zone: int) -> list[int]:
        """Engineered seasons expose different service niches by zone."""

        season = (self.tick // self.config.season_ticks + zone) % 3
        weights = list(([6, 2, 2, 2, 3, 4], [2, 6, 2, 3, 2, 4],
                        [2, 2, 6, 3, 2, 4])[season])
        if not self.config.stateful_tasks_enabled:
            weights[3] = weights[4] = weights[5] = 0
        if not self.config.private_tape_enabled:
            weights[5] = 0
        return weights

    @staticmethod
    def _task_expected(kind: str, values: list[int]) -> int:
        if kind in ("XOR", "DELAY_XOR", "TAPE_XOR"):
            return values[0] ^ values[1]
        if kind == "ADD":
            return (values[0] + values[1]) & BYTE_MASK
        if kind == "NAND":
            return (~(values[0] & values[1])) & BYTE_MASK
        if kind == "FOLD3":
            return ((values[0] ^ values[1]) + values[2]) & BYTE_MASK
        raise ValueError(f"unknown task {kind!r}")

    def _sense(self, p: Program) -> None:
        if p.challenge is not None:
            if p.challenge.kind == "TAPE_XOR":
                # This input is exposed only when the request is opened.
                # Reading it again would remove selection pressure for memory.
                return
            # Re-reading a pending request recovers its currently visible pair.
            phase = min(p.challenge.phase, len(p.challenge.inputs) - 2)
            p.acc = p.challenge.inputs[0] if phase == 0 else p.acc
            p.aux = p.challenge.inputs[phase + 1]
            return
        kind = self.rng.choices(TASK_NAMES, self.task_weights(p.zone))[0]
        count = 3 if kind == "FOLD3" else 2
        values = [self.rng.randrange(256) for _ in range(count)]
        due = self.tick + (self.config.temporal_delay
                           if kind in ("DELAY_XOR", "TAPE_XOR") else 0)
        p.challenge = Challenge(
            kind=kind,
            inputs=values,
            expected=self._task_expected(kind, values),
            opened=self.tick,
            due=due,
            deadline=due + self.config.task_window,
        )
        p.acc, p.aux = values[0], values[1]
        self.emit("TASK_OPEN", p.id, {
            "task": kind,
            "due": due,
            "deadline": p.challenge.deadline,
            "multi_step": kind == "FOLD3",
            "temporal": kind in ("DELAY_XOR", "TAPE_XOR"),
            "requires_tape": kind == "TAPE_XOR",
        })

    def _task_next(self, p: Program) -> None:
        challenge = p.challenge
        if challenge is not None and challenge.kind == "FOLD3" and challenge.phase == 0:
            challenge.phase = 1
            p.aux = challenge.inputs[2]

    def _submit(self, p: Program) -> None:
        challenge = p.challenge
        if challenge is None:
            return
        ready = (challenge.kind != "FOLD3" or challenge.phase == 1) and (
            challenge.kind != "TAPE_XOR" or challenge.recalled)
        if self.tick < challenge.due:
            # An early temporal submission does not reveal correctness and does
            # not consume the request; a program must retain state and retry.
            return
        if challenge.kind == "TAPE_XOR" and not challenge.recalled:
            # An early attempt does not erase a still-open memory task.  The
            # program can add a later LOAD without first moving its EMIT.
            return
        correct = ready and self.tick <= challenge.deadline and p.acc == challenge.expected
        if correct:
            gain = min(
                (self.config.memory_task_reward if challenge.kind == "TAPE_XOR"
                 else self.config.task_reward),
                self.banks[p.zone],
                self.config.credit_cap - p.credit,
            )
            self.banks[p.zone] -= gain
            p.credit += gain
            p.successes = min(MAX_COUNTER, p.successes + 1)
            self.total_services += 1
            if challenge.kind == "TAPE_XOR":
                self.total_memory_services += 1
            self.credits_issued += gain
            self.emit("TASK_SUCCESS", p.id, {
                "task": challenge.kind,
                "latency": self.tick - challenge.opened,
                "reward": gain,
            })
        else:
            p.failures = min(MAX_COUNTER, p.failures + 1)
            self.total_task_failures += 1
            self.emit("TASK_FAILURE", p.id, {
                "task": challenge.kind,
                "phase": challenge.phase,
                "late": self.tick > challenge.deadline,
            })
        p.challenge = None

    def _mutate_word(self, word: int) -> tuple[int, bool]:
        if not self.config.mutation_enabled or self.rng.random() >= self.config.mutation_rate:
            return word & WORD_MASK, False
        mode = self.rng.randrange(3)
        if mode == 0:
            op, arg = decode(word)
            choices = [candidate for candidate in Op if candidate != op]
            return encode(self.rng.choice(choices), arg), True
        if mode == 1:
            op, _ = decode(word)
            return encode(op, self.rng.randrange(-128, 128)), True
        bit = 1 << self.rng.randrange(16)
        return (word ^ bit) & WORD_MASK, True

    def _inherit_tape(self, p: Program) -> tuple[list[int], int]:
        if not self.config.tape_inheritance_enabled:
            return [0] * self.config.tape_words, 0
        child = p.tape[:]
        changes = 0
        if self.config.mutation_enabled:
            for index, value in enumerate(child):
                if self.rng.random() < self.config.tape_mutation_rate:
                    # A one-bit mutation keeps all tape values in byte range and
                    # makes the exact inherited difference directly inspectable.
                    child[index] = value ^ (1 << self.rng.randrange(8))
                    changes += 1
        return child, changes

    def _copy_span(self, p: Program) -> tuple[int, int]:
        if not p.code:
            return 0, 0
        if not self.config.variable_copy_enabled:
            return 0, len(p.code)
        start = p.copy_start % len(p.code)
        raw_end = len(p.code) if p.copy_end == 0 else p.copy_end % (len(p.code) + 1)
        if raw_end <= start:
            raw_end = min(len(p.code), start + self.config.max_fragment_words)
        # Genome copying may span the full parent.  Fragment packets have a
        # separate, smaller bound in _new_packet.
        end = raw_end
        return start, max(start + 1, end)

    def _copy_one(self, p: Program) -> None:
        if p.child_buffer is None or p.copy_written is None:
            return
        start, end = self._copy_span(p)
        length = end - start
        if p.copy_cursor >= max(0, len(p.child_buffer) - p.copy_target):
            return
        target = p.copy_target + p.copy_cursor
        if not 0 <= target < len(p.child_buffer):
            return
        expanding_full_copy = (
            start == 0 and end == len(p.code) and p.copy_target == 0
            and len(p.child_buffer) > len(p.code)
        )
        if expanding_full_copy and target >= len(p.code) - 1:
            if target < len(p.child_buffer) - 1:
                # A size mutation inserts one or two fresh inherited words
                # before the terminal control instruction, so they are
                # reachable on the next circuit of the program.
                value = encode(self.rng.choice(_CANONICAL_OPS),
                               self.rng.randrange(-128, 128))
            else:
                terminal = len(p.code) - 1
                op, arg = decode(p.code[terminal])
                if op in (Op.JZ, Op.JNZ, Op.JMP, Op.COPY_LOOP):
                    old_target = (terminal + 1 + arg) % len(p.code)
                    new_target = (old_target + len(p.child_buffer) - len(p.code)
                                  if old_target == terminal else old_target)
                    value = encode(op, new_target - len(p.child_buffer))
                else:
                    value = p.code[terminal]
                value, _ = self._mutate_word(value)
        else:
            source = start + p.copy_cursor % length
            value, _ = self._mutate_word(p.code[source])
        p.child_buffer[target] = value
        p.copy_written[target] = True
        if p.copy_provenance is not None:
            p.copy_provenance[target] = p.id
            p.copy_donors = sorted({
                donor for donor in p.copy_provenance
                if donor not in (None, p.id)
            })
        p.copy_cursor += 1

    def _reserve(self, p: Program, arg: int) -> None:
        if p.child_buffer is not None:
            return
        size = len(p.code) if arg == 0 or not self.config.variable_copy_enabled else abs(arg)
        size = max(self.config.min_genome, min(self.config.max_genome,
                                             len(p.code) + 2, size))
        if self.used_memory + size <= self.config.memory_words:
            p.child_buffer = [None] * size
            p.copy_written = [False] * size
            p.copy_provenance = [None] * size
            p.copy_donors = []
            p.copy_segments = []
            p.copy_cursor = 0

    def _enqueue(self, packet: Packet, target: int) -> bool:
        if not self.config.packets_enabled:
            return False
        if packet.kind not in ("data", "genome"):
            return False
        zone = target % self.config.zones
        queue = self.packet_queues[zone]
        if len(queue) >= self.config.packet_capacity:
            return False
        if self.packet_sends[zone] >= self.config.packet_send_limit:
            return False
        if self.used_memory + len(packet.payload) > self.config.memory_words:
            return False
        mask = WORD_MASK if packet.kind == "genome" else BYTE_MASK
        if any(type(value) is not int for value in packet.payload):
            return False
        packet.payload = [value & mask for value in packet.payload[:self.config.packet_payload_words]]
        if not packet.payload or packet.ttl <= 0:
            return False
        queue.append(packet)
        self.packet_sends[zone] += 1
        self.total_packets_sent += 1
        sender = self.programs.get(packet.sender)
        if sender is not None:
            sender.packets_sent = min(MAX_COUNTER, sender.packets_sent + 1)
        self.emit("PACKET_SENT", packet.sender, {
            "packet": packet.id,
            "origin": packet.origin,
            "kind": packet.kind,
            "target_zone": zone,
            "words": len(packet.payload),
            "ttl": packet.ttl,
            "hops": packet.hops,
        })
        return True

    def _new_packet(self, p: Program, kind: str, payload: list[int], target: int,
                    *, source_start: int = 0, source_end: int = 0) -> None:
        if not self.config.packets_enabled:
            return
        mask = WORD_MASK if kind == "genome" else BYTE_MASK
        bounded_payload = [
            value & mask for value in payload[:self.config.packet_payload_words]
        ]
        transfer = min(self.config.packet_credit, max(0.0, p.credit))
        key = ((p.zone + 1) * 29 + len(bounded_payload) * 7) & BYTE_MASK
        checksum = lambda values: sum((index + 1) * value for index, value in enumerate(values)) & BYTE_MASK
        packet = Packet(
            id=self.next_packet_id,
            origin=p.id,
            sender=p.id,
            kind=kind,
            payload=bounded_payload,
            credit=transfer,
            ttl=self.config.packet_ttl,
            created=self.tick,
            transform_key=key if kind == "data" else 0,
            target_checksum=(checksum([(value ^ key) & BYTE_MASK for value in bounded_payload])
                             if kind == "data" else 0),
            source_genotype=p.genotype if kind == "genome" else "",
            source_start=source_start if kind == "genome" else 0,
            source_end=source_end if kind == "genome" else 0,
        )
        if self._enqueue(packet, target):
            self.next_packet_id += 1
            p.credit -= transfer

    def _recv(self, p: Program, offset: int) -> None:
        if not self.config.packets_enabled:
            return
        if p.inbox is not None or not self.packet_queues[p.zone]:
            return
        packet = self.packet_queues[p.zone].popleft()
        p.inbox = packet
        p.packets_received = min(MAX_COUNTER, p.packets_received + 1)
        p.fragments_received = min(
            MAX_COUNTER, p.fragments_received + int(packet.kind == "genome")
        )
        self.total_packets_received += 1
        start = (p.data_head + offset) % len(p.tape)
        for index, value in enumerate(packet.payload):
            p.tape[(start + index) % len(p.tape)] = value & BYTE_MASK
        # The next instruction can apply the key directly.  Length remains
        # observable in aux; requiring an unrelated SWAP created a dead path.
        p.acc = (packet.transform_key if packet.kind == "data"
                 else len(packet.payload) & BYTE_MASK)
        p.aux = (len(packet.payload) & BYTE_MASK if packet.kind == "data"
                 else packet.sender & BYTE_MASK)
        self.emit("PACKET_RECEIVED", p.id, {
            "packet": packet.id,
            "origin": packet.origin,
            "kind": packet.kind,
            "words": len(packet.payload),
            "hops": packet.hops,
        })

    def _forward(self, p: Program, target: int) -> None:
        packet = p.inbox
        if packet is None:
            return
        previous_sender = packet.sender
        previous_hops = packet.hops
        packet.sender = p.id
        packet.hops = min(MAX_COUNTER, packet.hops + 1)
        p.inbox = None  # Moving a packet does not consume a second memory slot.
        if self._enqueue(packet, target):
            p.packets_forwarded = min(MAX_COUNTER, p.packets_forwarded + 1)
            self.total_packet_forwards += 1
            if (packet.kind == "data" and packet.stage >= 1 and not packet.rewarded
                    and packet.origin != p.id):
                gain = min(
                    self.config.packet_delivery_reward,
                    self.banks[p.zone],
                    self.config.credit_cap - p.credit,
                )
                self.banks[p.zone] -= gain
                p.credit += gain
                self.credits_issued += gain
                packet.rewarded = True
                self.emit("PACKET_SERVICE", p.id, {
                    "packet": packet.id,
                    "origin": packet.origin,
                    "reward": gain,
                    "transforms": packet.transforms,
                })
                self.total_packet_services += 1
                p.packet_services = min(MAX_COUNTER, p.packet_services + 1)
        else:
            packet.sender = previous_sender
            packet.hops = previous_hops
            p.inbox = packet

    def _exchange(self, p: Program) -> None:
        packet = p.inbox
        if (not self.config.fragment_exchange_enabled or packet is None
                or packet.kind != "genome" or p.child_buffer is None
                or p.copy_written is None):
            return
        limit = min(len(packet.payload), self.config.max_fragment_words)
        wrote = 0
        mutations = 0
        for index, word in enumerate(packet.payload[:limit]):
            target = p.copy_target + index
            if not 0 <= target < len(p.child_buffer):
                break
            value, changed = self._mutate_word(word)
            p.child_buffer[target] = value
            p.copy_written[target] = True
            if p.copy_provenance is not None:
                p.copy_provenance[target] = packet.origin
            wrote += 1
            mutations += int(changed)
        if wrote:
            # Exchanged words fill the current prefix of the child buffer.
            # Continue ordinary copying after that prefix; otherwise COPY
            # immediately overwrites the donor words and provenance before
            # DIVIDE.  A later SET_COPY_* still resets the cursor, allowing
            # programs to choose an explicit overwrite.
            p.copy_cursor = max(p.copy_cursor, wrote)
            provenance = p.copy_provenance or []
            p.copy_donors = sorted({
                donor for donor in provenance if donor not in (None, p.id)
            })
            p.copy_segments.append({
                "donor": packet.origin,
                "packet": packet.id,
                "target": p.copy_target,
                "words": wrote,
                "source_genotype": packet.source_genotype,
                "source_start": packet.source_start,
                "source_end": min(packet.source_end, packet.source_start + wrote),
                "mutations": mutations,
            })
            p.copy_segments = p.copy_segments[-self.config.max_genome:]
            p.inbox = None
            received_credit = min(packet.credit, self.config.credit_cap - p.credit)
            p.credit += received_credit
            packet.credit -= received_credit
            self._lose_packet(packet)
            donor = self.programs.get(packet.origin)
            donor_reward = 0.0
            if donor is not None and donor.id != p.id:
                donor_reward = min(
                    self.config.fragment_delivery_reward,
                    self.banks[donor.zone], self.config.credit_cap - donor.credit,
                )
                self.banks[donor.zone] -= donor_reward
                donor.credit += donor_reward
                self.credits_issued += donor_reward
            self.total_fragment_deliveries += 1
            self.total_fragments_exchanged += 1
            self.emit("FRAGMENT_EXCHANGED", p.id, {
                "packet": packet.id,
                "origin": packet.origin,
                "target": p.copy_target,
                "words": wrote,
                "source_genotype": packet.source_genotype,
                "source_start": packet.source_start,
                "source_end": min(packet.source_end, packet.source_start + wrote),
                "mutations": mutations,
                "receiver_credit": received_credit,
                "donor_reward": donor_reward,
            })

    def _final_donor_segments(self, p: Program) -> list[dict]:
        """Summarize only fragment words still present at division time."""

        provenance = p.copy_provenance or []
        result: list[dict] = []

        def source_at(position: int, donor: int) -> dict | None:
            return next((
                segment for segment in reversed(p.copy_segments)
                if segment.get("donor") == donor
                and segment.get("target", -1) <= position
                < segment.get("target", -1) + segment.get("words", 0)
            ), None)

        index = 0
        while index < len(provenance):
            donor = provenance[index]
            if donor in (None, p.id):
                index += 1
                continue
            detail = source_at(index, donor)
            end = index + 1
            while (end < len(provenance) and provenance[end] == donor
                   and end - index < self.config.max_fragment_words):
                following = source_at(end, donor)
                if ((detail is None) != (following is None)
                        or (detail is not None and following is not None
                            and detail.get("packet") != following.get("packet"))):
                    break
                end += 1
            item = {
                "donor": donor,
                "target_start": index,
                "target_end": end,
                "words": end - index,
            }
            if detail is not None:
                offset = index - detail["target"]
                item.update({
                    "packet": detail["packet"],
                    "source_genotype": detail.get("source_genotype", ""),
                    "source_start": detail.get("source_start", 0) + offset,
                    "source_end": detail.get("source_start", 0) + offset + end - index,
                })
            result.append(item)
            index = end
        return result

    def _divide(self, p: Program) -> None:
        cfg = self.config
        if not isinstance(self.programs, dict):
            raise ValueError("program population must be a dictionary")
        if (not isinstance(self.packet_queues, list)
                or not isinstance(self.banks, list)
                or not isinstance(self.packet_sends, list)):
            raise ValueError("zone state must use bounded lists")
        if p.child_buffer is None or p.copy_written is None:
            return
        complete = all(p.copy_written)
        viable_size = cfg.min_genome <= len(p.child_buffer) <= cfg.max_genome
        resources = (p.credit >= cfg.child_credit + cfg.divide_cost
                     and len(self.programs) < cfg.max_population)
        memory_after = self.used_memory - len(p.child_buffer) + len(p.child_buffer) + cfg.tape_words
        if complete and viable_size and resources and memory_after <= cfg.memory_words:
            code = [int(value) & WORD_MASK for value in p.child_buffer if value is not None]
            changes = sum(a != b for a, b in zip(p.code, code)) + abs(len(p.code) - len(code))
            provenance = p.copy_provenance or []
            donors = sorted({value for value in provenance if value not in (None, p.id)})
            donor_segments = self._final_donor_segments(p)
            self.charge(p, cfg.divide_cost)
            p.credit -= cfg.child_credit
            child_tape, tape_changes = self._inherit_tape(p)
            p.child_buffer = None
            p.copy_written = None
            p.copy_provenance = None
            p.copy_donors = []
            p.copy_segments = []
            p.copy_cursor = 0
            self._new(
                code, p.id, p.generation + 1, p.zone, cfg.child_credit,
                changes, child_tape, tape_changes, donors, donor_segments,
                inserted_words=max(0, len(code) - len(p.code)),
            )
            p.offspring = min(MAX_COUNTER, p.offspring + 1)
        elif complete and viable_size:
            # A completed but currently rejected construction releases its
            # allocation.  Partial modules remain available for later filling.
            p.child_buffer = None
            p.copy_written = None
            p.copy_provenance = None
            p.copy_donors = []
            p.copy_segments = []
            p.copy_cursor = 0

    def _insert_inside(self, code: list[int]) -> tuple[list[int], int]:
        """Insert an executable word and retain old relative branch targets.

        The entry and old terminal stay at the ends.  A fall-through path at
        the chosen address can execute the new word.  Existing explicit jumps
        still land on the same inherited instruction after its address moves.
        """

        old_length = len(code)
        insertion_at = self.rng.randrange(1, old_length)
        new_length = old_length + 1

        def moved(address: int) -> int:
            return address + int(address >= insertion_at)

        inserted = [0] * new_length
        for address, word in enumerate(code):
            op, arg = decode(word)
            if op in (Op.JZ, Op.JNZ, Op.JMP, Op.COPY_LOOP):
                target = (address + 1 + arg) % old_length
                if (moved(address) + 1 + arg) % new_length != moved(target):
                    new_arg = moved(target) - moved(address) - 1
                    word = encode(op, new_arg)
            inserted[moved(address)] = word
        inserted[insertion_at] = encode(
            self.rng.choice(_CANONICAL_OPS), self.rng.randrange(-128, 128)
        )
        return inserted, insertion_at

    def _basal_replicate(self) -> None:
        """Copy resource-rich programs even if their explicit copy loop was lost.

        This is an engineered substrate operation, recorded separately from
        program-directed division.  It keeps hereditary variation possible
        when a service specialist has lost its copy instructions.
        """

        cfg = self.config
        if not cfg.basal_replication_enabled:
            return
        for organism_id in sorted(self.programs):
            p = self.programs.get(organism_id)
            if p is None or self.tick - p.last_basal_tick < cfg.basal_replication_interval:
                continue
            p.last_basal_tick = self.tick
            if (p.credit < cfg.basal_replication_threshold
                    or len(self.programs) >= cfg.max_population
                    or self.used_memory + len(p.code) + cfg.tape_words > cfg.memory_words):
                continue
            code = []
            changes = 0
            for word in p.code:
                value, changed = self._mutate_word(word)
                code.append(value)
                changes += int(changed)
            inserted = 0
            inserted_at = None
            if (cfg.mutation_enabled and len(code) < cfg.max_genome
                    and self.used_memory + len(code) + 1 + cfg.tape_words <= cfg.memory_words
                    and self.rng.random() < cfg.structural_mutation_rate):
                code, inserted_at = self._insert_inside(code)
                inserted = 1
                changes += 1
            tape, tape_changes = self._inherit_tape(p)
            self.charge(p, cfg.divide_cost)
            p.credit -= cfg.child_credit
            self._new(
                code, p.id, p.generation + 1, p.zone, cfg.child_credit,
                changes, tape, tape_changes, birth_mode="basal",
                inserted_words=inserted, inserted_at=inserted_at,
            )
            p.offspring = min(MAX_COUNTER, p.offspring + 1)
            self.total_basal_births += 1

    def _record_control_edge(self, p: Program, source: int) -> None:
        """Record an executed source-to-next-IP transition in bounded space."""

        target = p.ip % len(p.code)
        edge = f"{source}>{target}"
        if edge in p.edge_counts:
            p.edge_counts[edge] = min(MAX_COUNTER, p.edge_counts[edge] + 1)
        elif "other" in p.edge_counts:
            p.edge_counts["other"] = min(MAX_COUNTER, p.edge_counts["other"] + 1)
        elif len(p.edge_counts) < self.config.trace_edge_limit:
            p.edge_counts[edge] = 1
        else:
            # ``trace_edge_limit`` bounds named edges; one aggregate bucket
            # preserves the fact that other executed transitions existed.
            p.edge_counts["other"] = 1

    def execute(self, p: Program) -> None:
        """Execute exactly one inherited word for a living program."""

        if not p.code or self.programs.get(p.id) is not p:
            return
        current_ip = p.ip % len(p.code)
        op, arg = decode(p.code[current_ip])
        if len(p.ip_counts) != len(p.code):
            # This can only be reached by a caller manually replacing code;
            # evolved and restored programs are validated on construction.
            p.ip_counts = (p.ip_counts + [0] * len(p.code))[:len(p.code)]
        p.previous_ip = current_ip
        p.ip = (p.ip + 1) % len(p.code)
        p.executions = min(MAX_COUNTER, p.executions + 1)
        p.last_op = op.name
        self.total_instructions += 1
        self.charge(p, self.config.instruction_cost)
        if p.credit <= 0:
            self._record_control_edge(p, current_ip)
            return
        # A charged fetch that exhausts credit never dispatches its opcode.
        # Keep per-address evidence restricted to instructions that ran.
        p.ip_counts[current_ip] = min(MAX_COUNTER, p.ip_counts[current_ip] + 1)

        if op == Op.NOP:
            pass
        elif op == Op.LIT:
            p.acc = arg & BYTE_MASK
        elif op == Op.LOAD and self.config.private_tape_enabled:
            address = (p.data_head + arg) % len(p.tape)
            p.acc = p.tape[address]
            challenge = p.challenge
            if (challenge is not None and challenge.kind == "TAPE_XOR"
                    and challenge.cleared and self.tick >= challenge.due
                    and challenge.stored_address == address
                    and p.acc == challenge.expected):
                challenge.recalled = True
        elif op == Op.STORE and self.config.private_tape_enabled:
            address = (p.data_head + arg) % len(p.tape)
            p.tape[address] = p.acc & BYTE_MASK
            challenge = p.challenge
            if (challenge is not None and challenge.kind == "TAPE_XOR"
                    and self.tick < challenge.due
                    and p.acc == challenge.expected):
                challenge.stored_address = address
                challenge.stored_tick = self.tick
                if not challenge.stage_rewarded:
                    challenge.stage_rewarded = True
                    gain = min(self.config.memory_stage_reward,
                               self.banks[p.zone], self.config.credit_cap - p.credit)
                    self.banks[p.zone] -= gain
                    p.credit += gain
                    self.credits_issued += gain
                    self.total_memory_stages += 1
                    self.emit("MEMORY_STAGE", p.id, {
                        "address": address, "reward": gain,
                    })
        elif op == Op.SEEK and self.config.private_tape_enabled:
            p.data_head = (p.data_head + arg + p.acc) % len(p.tape)
        elif op == Op.SWAP:
            p.acc, p.aux = p.aux, p.acc
        elif op == Op.INC:
            p.acc = (p.acc + 1) & BYTE_MASK
        elif op == Op.DEC:
            p.acc = (p.acc - 1) & BYTE_MASK
        elif op == Op.XOR:
            p.acc = (p.acc ^ p.aux) & BYTE_MASK
        elif op == Op.ADD:
            p.acc = (p.acc + p.aux) & BYTE_MASK
        elif op == Op.NAND:
            p.acc = (~(p.acc & p.aux)) & BYTE_MASK
        elif op == Op.SENSE:
            self._sense(p)
        elif op == Op.TASK_NEXT:
            self._task_next(p)
        elif op == Op.EMIT:
            self._submit(p)
        elif op == Op.JZ and p.acc == 0:
            p.ip = (p.ip + arg) % len(p.code)
        elif op == Op.JNZ and p.acc != 0:
            p.ip = (p.ip + arg) % len(p.code)
        elif op == Op.JMP:
            p.ip = (p.ip + arg) % len(p.code)
        elif op == Op.RECV:
            self._recv(p, arg)
        elif op == Op.ABSORB and p.inbox is not None:
            gain = min(p.inbox.credit, self.config.credit_cap - p.credit)
            p.credit += gain
            p.inbox.credit -= gain
            if p.inbox.credit <= 0 and not p.inbox.payload:
                p.inbox = None
        elif op == Op.PACKET_XOR and p.inbox is not None and p.inbox.kind == "data":
            p.inbox.payload = [(value ^ p.acc) & BYTE_MASK for value in p.inbox.payload]
            p.inbox.transforms = min(MAX_COUNTER, p.inbox.transforms + 1)
            p.packets_transformed = min(MAX_COUNTER, p.packets_transformed + 1)
            self.total_packet_transforms += 1
            checksum = sum(
                (index + 1) * value for index, value in enumerate(p.inbox.payload)
            ) & BYTE_MASK
            if checksum == p.inbox.target_checksum:
                p.inbox.stage = 1
                if not p.inbox.stage_rewarded:
                    p.inbox.stage_rewarded = True
                    gain = min(self.config.packet_stage_reward,
                               self.banks[p.zone], self.config.credit_cap - p.credit)
                    self.banks[p.zone] -= gain
                    p.credit += gain
                    self.credits_issued += gain
                    self.total_packet_stages += 1
                    self.emit("PACKET_STAGE", p.id, {
                        "packet": p.inbox.id, "origin": p.inbox.origin,
                        "reward": gain, "transforms": p.inbox.transforms,
                    })
            else:
                p.inbox.stage = 0
        elif op == Op.SEND_DATA:
            length = 1 + (abs(arg) % self.config.packet_payload_words)
            payload = [p.tape[(p.data_head + i) % len(p.tape)] for i in range(length)]
            target = (p.zone + 1 + p.acc) % self.config.zones
            self._new_packet(p, "data", payload, target)
        elif op == Op.FORWARD:
            self._forward(p, (p.zone + 1 + p.acc + arg) % self.config.zones)
        elif op == Op.SEND_FRAGMENT and self.config.fragment_exchange_enabled:
            start, end = self._copy_span(p)
            payload = p.code[start:end][:self.config.packet_payload_words]
            before = self.total_packets_sent
            self._new_packet(
                p, "genome", payload, (p.zone + 1 + p.acc) % self.config.zones,
                source_start=start, source_end=start + len(payload),
            )
            if self.total_packets_sent > before:
                p.fragments_sent = min(MAX_COUNTER, p.fragments_sent + 1)
                self.emit("FRAGMENT_SENT", p.id, {
                    "source_genotype": p.genotype,
                    "source_start": start,
                    "source_end": end,
                    "words": len(payload),
                })
        elif op == Op.SET_COPY_START and self.config.variable_copy_enabled:
            p.copy_start = arg & BYTE_MASK
            p.copy_cursor = 0
        elif op == Op.SET_COPY_END and self.config.variable_copy_enabled:
            p.copy_end = arg & BYTE_MASK
            p.copy_cursor = 0
        elif op == Op.SET_COPY_TARGET and self.config.variable_copy_enabled:
            p.copy_target = arg & BYTE_MASK
            p.copy_cursor = 0
        elif op == Op.RESERVE:
            self._reserve(p, arg)
        elif op == Op.COPY:
            self._copy_one(p)
        elif op == Op.COPY_LOOP:
            if (p.child_buffer is not None
                    and p.copy_cursor < max(0, len(p.child_buffer) - p.copy_target)):
                p.ip = (p.ip + arg) % len(p.code)
        elif op == Op.EXCHANGE:
            self._exchange(p)
        elif op == Op.DIVIDE:
            self._divide(p)
        elif op == Op.HOP:
            p.zone = (p.zone + 1 + p.acc + arg) % self.config.zones
        elif op == Op.RESTART:
            p.ip = 0
        self._record_control_edge(p, current_ip)

    def _age_packets_and_tasks(self) -> None:
        for zone, queue in enumerate(self.packet_queues):
            kept: deque[Packet] = deque()
            while queue:
                packet = queue.popleft()
                packet.ttl -= 1
                if packet.ttl <= 0:
                    self.total_packets_expired += 1
                    self._lose_packet(packet)
                    self.emit("PACKET_EXPIRED", None, {"packet": packet.id, "zone": zone})
                else:
                    kept.append(packet)
            self.packet_queues[zone] = kept
        for p in self.programs.values():
            if (p.challenge is not None and p.challenge.kind == "TAPE_XOR"
                    and not p.challenge.cleared and self.tick >= p.challenge.due):
                p.acc = p.aux = 0
                p.challenge.cleared = True
            if p.inbox is not None:
                p.inbox.ttl -= 1
                if p.inbox.ttl <= 0:
                    packet = p.inbox
                    p.inbox = None
                    self.total_packets_expired += 1
                    self._lose_packet(packet)
                    self.emit("PACKET_EXPIRED", p.id, {"packet": packet.id, "held": True})
            if p.challenge is not None and self.tick > p.challenge.deadline:
                task = p.challenge.kind
                p.challenge = None
                p.failures = min(MAX_COUNTER, p.failures + 1)
                self.total_task_failures += 1
                self.emit("TASK_EXPIRED", p.id, {"task": task})

    def step(self) -> None:
        """Advance one committed logical tick."""

        self.tick += 1
        before = (
            self.total_births,
            self.total_deaths,
            self.total_services,
            self.total_packets_sent,
        )
        cfg = self.config
        self.packet_sends = [0] * cfg.zones
        self._age_packets_and_tasks()
        self.banks = [min(cfg.bank_capacity, bank + cfg.supply_per_zone) for bank in self.banks]
        if self.tick % cfg.season_ticks == 0:
            self.emit("DEMAND_SHIFT", None, {
                "weights": [self.task_weights(zone) for zone in range(cfg.zones)],
            })

        ids = sorted(self.programs)
        self.rng.shuffle(ids)
        for organism_id in ids:
            p = self.programs.get(organism_id)
            if p is None:
                continue
            logical_words = len(p.code) + len(p.tape) + p.reserved
            if p.inbox is not None:
                logical_words += len(p.inbox.payload)
            self.charge(p, logical_words * cfg.memory_rent)
            if p.credit <= 0:
                self._die(p)

        slots = cfg.cpu_slots
        for _ in range(cfg.quantum):
            for organism_id in ids:
                if slots <= 0:
                    break
                p = self.programs.get(organism_id)
                if p is None:
                    continue
                self.execute(p)
                slots -= 1
                if p.credit <= 0:
                    self._die(p)
            if slots <= 0:
                break

        self.last_slots = cfg.cpu_slots - slots
        self._basal_replicate()
        self.last_births = self.total_births - before[0]
        self.last_deaths = self.total_deaths - before[1]
        self.last_services = self.total_services - before[2]
        self.last_packets = self.total_packets_sent - before[3]
        if not self.programs and self.last_deaths:
            self.emit("EXTINCTION", None, {"automatic_reseed": False})

    def metrics(self) -> dict:
        genotypes = Counter(p.genotype for p in self.programs.values())
        heredities = Counter(p.heredity_id for p in self.programs.values())
        population = len(self.programs)
        diversity = -sum(
            (count / population) * math.log2(count / population)
            for count in genotypes.values()
        ) if population else 0.0
        task_counts = Counter(
            p.challenge.kind for p in self.programs.values() if p.challenge is not None
        )
        packet_kinds = Counter(
            packet.kind for queue in self.packet_queues for packet in queue
        )
        executed_sites = sum(sum(count > 0 for count in p.ip_counts) for p in self.programs.values())
        observed_edges = sum(len(p.edge_counts) for p in self.programs.values())
        return {
            "tick": self.tick,
            "alive": population,
            "births": self.total_births,
            "basal_births": self.total_basal_births,
            "structural_births": self.total_structural_births,
            "deaths": self.total_deaths,
            "mutated_births": self.mutated_births,
            "tape_mutated_births": self.tape_mutated_births,
            "descendant_births": self.descendant_births,
            "max_generation": self.max_generation,
            "living_generation": max((p.generation for p in self.programs.values()), default=0),
            "genotypes": len(genotypes),
            "heredity_types": len(heredities),
            "diversity": round(diversity, 5),
            "memory_used": self.used_memory,
            "memory_limit": self.config.memory_words,
            "cpu_used": self.last_slots,
            "cpu_limit": self.config.cpu_slots,
            "instructions": self.total_instructions,
            "services": self.total_services,
            "memory_services": self.total_memory_services,
            "memory_stages": self.total_memory_stages,
            "task_failures": self.total_task_failures,
            "open_tasks": dict(sorted(task_counts.items())),
            "queued_packets": self.queued_packets,
            "packet_kinds": dict(sorted(packet_kinds.items())),
            "packets_sent": self.total_packets_sent,
            "packets_received": self.total_packets_received,
            "packets_expired": self.total_packets_expired,
            "packet_transforms": self.total_packet_transforms,
            "packet_forwards": self.total_packet_forwards,
            "fragments_exchanged": self.total_fragments_exchanged,
            "recombined_births": self.total_recombined_births,
            "packet_services": self.total_packet_services,
            "packet_stages": self.total_packet_stages,
            "fragment_deliveries": self.total_fragment_deliveries,
            "credits": round(sum(p.credit for p in self.programs.values()), 6),
            "packet_credits": round(sum(
                packet.credit for queue in self.packet_queues for packet in queue
            ) + sum(
                p.inbox.credit for p in self.programs.values() if p.inbox is not None
            ), 6),
            "credits_issued": self.credits_issued,
            "credits_spent": self.credits_spent,
            "credits_lost": self.credits_lost,
            "initial_credits": self.initial_credits,
            "births_tick": self.last_births,
            "deaths_tick": self.last_deaths,
            "services_tick": self.last_services,
            "packets_tick": self.last_packets,
            "mean_length": round(
                sum(len(p.code) for p in self.programs.values()) / max(population, 1), 2
            ),
            "executed_sites": executed_sites,
            "observed_control_edges": observed_edges,
        }

    def flow_metrics(self) -> dict:
        """Committed cumulative flow counters for storage and the TUI."""

        values = self.metrics()
        fields = (
            "tick", "queued_packets", "packets_sent", "packets_received",
            "packets_expired", "packet_transforms", "packet_forwards",
            "packet_stages", "packet_services", "fragments_exchanged",
            "fragment_deliveries", "recombined_births", "packet_credits",
        )
        return {key: values[key] for key in fields}

    def validate(self) -> None:
        """Raise ``ValueError`` if live state violates a fixed v2 bound.

        Storage calls this before committing a checkpoint.  It deliberately
        performs no repair, consumes no RNG and emits no event.
        """

        cfg = self.config
        for name in ("tick", "next_id", "next_packet_id", "event_seq"):
            value = getattr(self, name)
            minimum = 0 if name in ("tick", "event_seq") else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"invalid world counter {name}")
        if len(self.programs) > cfg.max_population:
            raise ValueError("population exceeds configured capacity")
        if (len(self.packet_queues) != cfg.zones or len(self.banks) != cfg.zones
                or len(self.packet_sends) != cfg.zones):
            raise ValueError("zone state does not match config")
        for bank in self.banks:
            if (not self._is_finite_number(bank) or bank < 0
                    or bank > cfg.bank_capacity + 1e-9):
                raise ValueError("invalid zone bank")
        if any(type(value) is not int or not 0 <= value <= cfg.packet_send_limit
               for value in self.packet_sends):
            raise ValueError("invalid per-zone packet send count")
        for name in _TOTAL_FIELDS:
            value = getattr(self, name, None)
            if name in _FLOAT_TOTAL_FIELDS:
                if not self._is_finite_number(value) or value < 0:
                    raise ValueError(f"invalid credit ledger field {name}")
            elif type(value) is not int or value < 0:
                raise ValueError(f"invalid cumulative counter {name}")
        if self.last_slots > cfg.cpu_slots:
            raise ValueError("last CPU use exceeds configured slots")
        if self.total_births - self.total_deaths != len(self.programs):
            raise ValueError("birth/death/population ledger mismatch")
        if self.next_id != self.total_births + 1:
            raise ValueError("next organism id does not match birth ledger")
        if self.descendant_births != max(0, self.total_births - cfg.founders):
            raise ValueError("descendant birth ledger mismatch")
        if any(value > self.descendant_births for value in (
            self.mutated_births, self.tape_mutated_births,
            self.total_recombined_births, self.total_basal_births,
            self.total_structural_births,
        )):
            raise ValueError("heredity count exceeds descendant births")

        packet_ids: set[int] = set()
        maximum_generation = 0
        for organism_id, p in self.programs.items():
            if not isinstance(p, Program):
                raise ValueError("invalid program object")
            if organism_id != p.id:
                raise ValueError("program dictionary key/id mismatch")
            if type(p.id) is not int or not 0 < p.id < self.next_id:
                raise ValueError("invalid organism id")
            if p.parent is not None and (
                    type(p.parent) is not int or not 0 < p.parent < p.id):
                raise ValueError("invalid primary parent id")
            if type(p.generation) is not int or p.generation < 0:
                raise ValueError("invalid organism generation")
            if (p.parent is None) != (p.generation == 0):
                raise ValueError("founder ancestry/generation mismatch")
            if type(p.born) is not int or not 0 <= p.born <= self.tick:
                raise ValueError("invalid organism birth tick")
            if type(p.last_basal_tick) is not int or not p.born <= p.last_basal_tick <= self.tick:
                raise ValueError("invalid basal replication time")
            if type(p.zone) is not int or not 0 <= p.zone < cfg.zones:
                raise ValueError("invalid organism zone")
            if (not isinstance(p.code, list)
                    or not cfg.min_genome <= len(p.code) <= cfg.max_genome):
                raise ValueError("genome outside configured bounds")
            if any(type(word) is not int or not 0 <= word <= WORD_MASK for word in p.code):
                raise ValueError("invalid inherited code word")
            if not isinstance(p.tape, list) or len(p.tape) != cfg.tape_words:
                raise ValueError("private tape has wrong size")
            if any(type(value) is not int or not 0 <= value <= BYTE_MASK for value in p.tape):
                raise ValueError("invalid private tape word")
            if type(p.ip) is not int or not 0 <= p.ip < len(p.code):
                raise ValueError("invalid instruction pointer")
            if any(type(value) is not int or not 0 <= value <= BYTE_MASK
                   for value in (p.acc, p.aux)):
                raise ValueError("invalid byte register")
            if type(p.data_head) is not int or not 0 <= p.data_head < cfg.tape_words:
                raise ValueError("invalid private tape head")
            if not self._is_finite_number(p.credit) or not 0 <= p.credit <= cfg.credit_cap + 1e-9:
                raise ValueError("invalid organism credit")
            for name in _PROGRAM_COUNTER_FIELDS:
                value = getattr(p, name)
                if type(value) is not int or not 0 <= value <= MAX_COUNTER:
                    raise ValueError(f"invalid program counter {name}")
            if not isinstance(p.ip_counts, list) or len(p.ip_counts) != len(p.code):
                raise ValueError("per-IP execution counters have wrong size")
            if any(type(value) is not int or not 0 <= value <= MAX_COUNTER
                   for value in p.ip_counts):
                raise ValueError("invalid per-IP execution counter")
            if not isinstance(p.edge_counts, dict):
                raise ValueError("control-flow edge trace must be a dictionary")
            if len(p.edge_counts) > cfg.trace_edge_limit + 1:
                raise ValueError("control-flow edge trace exceeds bound")
            if len(p.edge_counts) > cfg.trace_edge_limit and "other" not in p.edge_counts:
                raise ValueError("control-flow overflow bucket missing")
            for edge, count in p.edge_counts.items():
                if type(edge) is not str or type(count) is not int or not 0 < count <= MAX_COUNTER:
                    raise ValueError("invalid control-flow edge counter")
                if edge == "other":
                    continue
                pieces = edge.split(">")
                if (len(pieces) != 2 or not all(piece.isdigit() for piece in pieces)
                        or any(not 0 <= int(piece) < len(p.code) for piece in pieces)):
                    raise ValueError("invalid control-flow edge address")
            if p.previous_ip is not None and (
                    type(p.previous_ip) is not int
                    or not 0 <= p.previous_ip < len(p.code)):
                raise ValueError("invalid previous instruction pointer")
            if p.last_op != "NEW" and p.last_op not in {op.name for op in _CANONICAL_OPS}:
                raise ValueError("invalid last opcode")

            if p.challenge is not None:
                if not isinstance(p.challenge, Challenge):
                    raise ValueError("invalid open challenge object")
                self._validate_challenge(p.challenge, self.tick, cfg)
            if p.child_buffer is None:
                if any(value is not None for value in (
                    p.copy_written, p.copy_provenance,
                )):
                    raise ValueError("replication metadata without child buffer")
                if p.copy_donors or p.copy_segments:
                    raise ValueError("fragment provenance without child buffer")
            else:
                if (not isinstance(p.child_buffer, list)
                        or not cfg.min_genome <= len(p.child_buffer) <= cfg.max_genome):
                    raise ValueError("child buffer outside configured bounds")
                if (not isinstance(p.copy_written, list)
                        or len(p.copy_written) != len(p.child_buffer)
                        or not isinstance(p.copy_provenance, list)
                        or len(p.copy_provenance) != len(p.child_buffer)):
                    raise ValueError("replication metadata length mismatch")
                for value, written, source in zip(
                        p.child_buffer, p.copy_written, p.copy_provenance):
                    if type(written) is not bool or written != (value is not None):
                        raise ValueError("child buffer write mask mismatch")
                    if value is not None and (
                            type(value) is not int or not 0 <= value <= WORD_MASK):
                        raise ValueError("invalid child genome word")
                    if source is not None and (
                            type(source) is not int or not 0 < source < self.next_id):
                        raise ValueError("invalid child word provenance")
            if any(type(value) is not int or not 0 <= value <= BYTE_MASK for value in (
                    p.copy_start, p.copy_end, p.copy_target)):
                raise ValueError("invalid copy geometry")
            if type(p.copy_cursor) is not int or not 0 <= p.copy_cursor <= (
                    len(p.child_buffer) if p.child_buffer is not None else 0):
                raise ValueError("invalid copy cursor")
            if (not isinstance(p.copy_donors, list)
                    or any(type(value) is not int or not 0 < value < self.next_id
                           or value == p.id for value in p.copy_donors)
                    or p.copy_donors != sorted(set(p.copy_donors))):
                raise ValueError("invalid active donor ids")
            expected_copy_donors = sorted({
                value for value in (p.copy_provenance or [])
                if value not in (None, p.id)
            })
            if p.copy_donors != expected_copy_donors:
                raise ValueError("active donor ids do not match copied words")
            if (not isinstance(p.copy_segments, list)
                    or len(p.copy_segments) > cfg.max_genome):
                raise ValueError("fragment segment trace exceeds bound")
            self._validate_segment_list(p.copy_segments, cfg, self.next_id, active=True)
            if (not isinstance(p.donor_ids, list)
                    or any(type(value) is not int or not 0 < value < p.id
                           for value in p.donor_ids)
                    or p.donor_ids != sorted(set(p.donor_ids))):
                raise ValueError("invalid inherited donor ids")
            self._validate_segment_list(p.donor_segments, cfg, p.id, active=False)
            if sorted({segment["donor"] for segment in p.donor_segments}) != p.donor_ids:
                raise ValueError("inherited donor ids do not match donor segments")
            if p.inbox is not None:
                if not isinstance(p.inbox, Packet):
                    raise ValueError("invalid inbox packet object")
                self._validate_packet(p.inbox, cfg, self.tick, self.next_id,
                                      self.next_packet_id)
                if p.inbox.id in packet_ids:
                    raise ValueError("duplicate packet id")
                packet_ids.add(p.inbox.id)
            maximum_generation = max(maximum_generation, p.generation)
        for queue in self.packet_queues:
            if not isinstance(queue, deque):
                raise ValueError("packet queue must be a deque")
            if len(queue) > cfg.packet_capacity:
                raise ValueError("packet queue exceeds capacity")
            for packet in queue:
                if not isinstance(packet, Packet):
                    raise ValueError("invalid queued packet object")
                self._validate_packet(packet, cfg, self.tick, self.next_id,
                                      self.next_packet_id)
                if packet.id in packet_ids:
                    raise ValueError("duplicate packet id")
                packet_ids.add(packet.id)

        if self.used_memory > cfg.memory_words:
            raise ValueError("world exceeds logical memory limit")

        if self.max_generation < maximum_generation:
            raise ValueError("maximum generation ledger is behind living population")
        if packet_ids and self.next_packet_id <= max(packet_ids):
            raise ValueError("next packet id collides with an active packet")
        accounted = (
            sum(p.credit for p in self.programs.values())
            + sum(packet.credit for queue in self.packet_queues for packet in queue)
            + sum(p.inbox.credit for p in self.programs.values() if p.inbox is not None)
            + self.credits_spent + self.credits_lost
        )
        expected = self.initial_credits + self.credits_issued
        tolerance = max(1e-7, abs(expected) * 1e-9)
        if not math.isclose(accounted, expected, rel_tol=0.0, abs_tol=tolerance):
            raise ValueError("credit conservation ledger mismatch")
        expected_initial = cfg.founders * cfg.initial_credit
        if not math.isclose(self.initial_credits, expected_initial,
                            rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("initial credit ledger mismatch")

        self._validate_events(self.recent, "recent")
        self._validate_events(self.pending, "pending")

    @staticmethod
    def _is_finite_number(value) -> bool:
        return (not isinstance(value, bool) and isinstance(value, (int, float))
                and math.isfinite(value))

    @classmethod
    def _validate_json_value(cls, value, path: str) -> None:
        if value is None or isinstance(value, (str, bool)) or type(value) is int:
            return
        if type(value) is float:
            if not math.isfinite(value):
                raise ValueError(f"non-finite event detail at {path}")
            return
        if isinstance(value, list):
            for index, item in enumerate(value):
                cls._validate_json_value(item, f"{path}[{index}]")
            return
        if isinstance(value, dict):
            for key, item in value.items():
                if type(key) is not str:
                    raise ValueError(f"non-string event detail key at {path}")
                cls._validate_json_value(item, f"{path}.{key}")
            return
        raise ValueError(f"non-JSON event detail at {path}")

    def _validate_events(self, events: Iterable[Event], label: str) -> None:
        previous = 0
        count = 0
        for event in events:
            count += 1
            if not isinstance(event, Event):
                raise ValueError(f"invalid {label} event")
            if type(event.seq) is not int or not previous < event.seq <= self.event_seq:
                raise ValueError(f"invalid {label} event sequence")
            if type(event.tick) is not int or not 0 <= event.tick <= self.tick:
                raise ValueError(f"invalid {label} event tick")
            if type(event.kind) is not str or not event.kind:
                raise ValueError(f"invalid {label} event kind")
            if event.organism is not None and (
                    type(event.organism) is not int
                    or not 0 < event.organism < self.next_id):
                raise ValueError(f"invalid {label} event organism")
            if not isinstance(event.detail, dict):
                raise ValueError(f"invalid {label} event detail")
            self._validate_json_value(event.detail, f"{label}[{event.seq}]")
            previous = event.seq
        if label == "recent" and count > 160:
            raise ValueError("recent event window exceeds bound")

    @staticmethod
    def _validate_challenge(challenge: Challenge, tick: int, cfg: Config) -> None:
        if challenge.kind not in TASK_NAMES:
            raise ValueError("unknown open challenge")
        count = 3 if challenge.kind == "FOLD3" else 2
        if (not isinstance(challenge.inputs, list) or len(challenge.inputs) != count
                or any(type(value) is not int or not 0 <= value <= BYTE_MASK
                       for value in challenge.inputs)):
            raise ValueError("invalid challenge inputs")
        if (type(challenge.expected) is not int
                or challenge.expected != World._task_expected(
                    challenge.kind, challenge.inputs)):
            raise ValueError("invalid challenge expected value")
        if any(type(value) is not int for value in (
                challenge.opened, challenge.due, challenge.deadline,
                challenge.phase)):
            raise ValueError("invalid challenge counter")
        if not 0 <= challenge.opened <= tick <= challenge.deadline:
            raise ValueError("invalid challenge lifetime")
        if (not challenge.opened <= challenge.due <= challenge.deadline
                or challenge.deadline != challenge.due + cfg.task_window):
            raise ValueError("invalid challenge timing")
        if (challenge.kind == "FOLD3" and challenge.phase not in (0, 1)) or (
                challenge.kind != "FOLD3" and challenge.phase != 0):
            raise ValueError("invalid challenge phase")
        if any(type(value) is not bool for value in (
                challenge.cleared, challenge.recalled, challenge.stage_rewarded)):
            raise ValueError("invalid challenge memory flags")
        if challenge.kind == "TAPE_XOR":
            if (challenge.stored_address is None) != (challenge.stored_tick is None):
                raise ValueError("incomplete challenge memory evidence")
            if challenge.stored_address is not None and (
                    type(challenge.stored_address) is not int
                    or not 0 <= challenge.stored_address < cfg.tape_words
                    or type(challenge.stored_tick) is not int
                    or not challenge.opened <= challenge.stored_tick < challenge.due):
                raise ValueError("invalid challenge memory write")
            if challenge.cleared and tick < challenge.due:
                raise ValueError("challenge registers cleared before due")
            if challenge.recalled and (
                    not challenge.cleared or challenge.stored_address is None):
                raise ValueError("challenge recall lacks a prior tape write")
            if challenge.stage_rewarded and challenge.stored_address is None:
                raise ValueError("memory stage reward lacks a tape write")
        elif (challenge.stored_address is not None or challenge.stored_tick is not None
              or challenge.cleared or challenge.recalled or challenge.stage_rewarded):
            raise ValueError("non-memory challenge has tape evidence")

    @classmethod
    def _validate_segment_list(cls, segments: list[dict], cfg: Config,
                               id_limit: int, *, active: bool) -> None:
        if not isinstance(segments, list) or len(segments) > cfg.max_genome:
            raise ValueError("invalid donor segment list")
        occupied: set[int] = set()
        for segment in segments:
            if not isinstance(segment, dict):
                raise ValueError("invalid donor segment")
            cls._validate_json_value(segment, "donor_segment")
            donor = segment.get("donor")
            if type(donor) is not int or not 0 < donor < id_limit:
                raise ValueError("invalid donor segment source")
            words = segment.get("words")
            if type(words) is not int or not 0 < words <= cfg.max_fragment_words:
                raise ValueError("invalid donor segment length")
            if active:
                target = segment.get("target")
                if (type(target) is not int or target < 0
                        or target + words > cfg.max_genome):
                    raise ValueError("invalid active donor target")
                packet = segment.get("packet")
                mutations = segment.get("mutations")
                if (type(packet) is not int or packet <= 0
                        or type(mutations) is not int or not 0 <= mutations <= words):
                    raise ValueError("invalid active donor provenance")
            else:
                start, end = segment.get("target_start"), segment.get("target_end")
                if (type(start) is not int or type(end) is not int
                        or not 0 <= start < end <= cfg.max_genome
                        or end - start != words):
                    raise ValueError("invalid inherited donor range")
                positions = set(range(start, end))
                if occupied & positions:
                    raise ValueError("overlapping inherited donor ranges")
                occupied.update(positions)
            source_genotype = segment.get("source_genotype", "")
            source_start = segment.get("source_start", 0)
            source_end = segment.get("source_end", 0)
            if (type(source_genotype) is not str
                    or type(source_start) is not int or type(source_end) is not int
                    or source_start < 0 or source_end < source_start):
                raise ValueError("invalid donor source range")
            if source_genotype and (
                    len(source_genotype) != 12
                    or any(char not in "0123456789abcdef" for char in source_genotype)
                    or source_end - source_start != words):
                raise ValueError("invalid donor source genotype")

    @staticmethod
    def _validate_packet(packet: Packet, cfg: Config, tick: int,
                         next_id: int, next_packet_id: int) -> None:
        if packet.kind not in ("data", "genome"):
            raise ValueError("unknown packet kind")
        if (type(packet.id) is not int or not 0 < packet.id < next_packet_id
                or type(packet.origin) is not int or not 0 < packet.origin < next_id
                or type(packet.sender) is not int or not 0 < packet.sender < next_id):
            raise ValueError("invalid packet identity")
        if (not isinstance(packet.payload, list)
                or not 0 < len(packet.payload) <= cfg.packet_payload_words):
            raise ValueError("packet payload outside configured bounds")
        if type(packet.ttl) is not int or not 0 < packet.ttl <= cfg.packet_ttl:
            raise ValueError("packet TTL outside configured bounds")
        mask = WORD_MASK if packet.kind == "genome" else BYTE_MASK
        if any(type(value) is not int or value < 0 or value > mask for value in packet.payload):
            raise ValueError("invalid packet payload word")
        if (not World._is_finite_number(packet.credit) or packet.credit < 0
                or packet.credit > cfg.packet_credit + 1e-9):
            raise ValueError("invalid packet credit")
        if type(packet.created) is not int or not 0 <= packet.created <= tick:
            raise ValueError("invalid packet creation tick")
        if any(type(value) is not int or not 0 <= value <= MAX_COUNTER for value in (
                packet.hops, packet.transforms)):
            raise ValueError("invalid packet activity counter")
        if type(packet.stage) is not int or packet.stage not in (0, 1):
            raise ValueError("invalid packet stage")
        if any(type(value) is not int or not 0 <= value <= BYTE_MASK for value in (
                packet.transform_key, packet.target_checksum)):
            raise ValueError("invalid packet transform metadata")
        if type(packet.rewarded) is not bool or type(packet.stage_rewarded) is not bool:
            raise ValueError("invalid packet reward flag")
        if packet.stage_rewarded and packet.kind != "data":
            raise ValueError("packet stage reward without completed transform")
        if (type(packet.source_genotype) is not str
                or type(packet.source_start) is not int
                or type(packet.source_end) is not int
                or packet.source_start < 0 or packet.source_end < packet.source_start):
            raise ValueError("invalid packet source provenance")
        if packet.kind == "data" and (
                packet.source_genotype or packet.source_start or packet.source_end):
            raise ValueError("data packet carries genome provenance")
        if packet.kind == "genome" and packet.source_genotype and (
                len(packet.source_genotype) != 12
                or any(char not in "0123456789abcdef" for char in packet.source_genotype)
                or packet.source_end - packet.source_start != len(packet.payload)
                or packet.source_end > cfg.max_genome):
            raise ValueError("invalid source genotype digest")

    def snapshot(self) -> dict:
        return {
            "schema": SNAPSHOT_SCHEMA,
            "rules": RULE_VERSION,
            "instruction_set": INSTRUCTION_SET_SHA256,
            "config": asdict(self.config),
            "rng": self.rng.getstate(),
            "tick": self.tick,
            "next_id": self.next_id,
            "next_packet_id": self.next_packet_id,
            "event_seq": self.event_seq,
            "banks": self.banks[:],
            "packet_sends": self.packet_sends[:],
            "programs": [asdict(self.programs[key]) for key in sorted(self.programs)],
            "packet_queues": [
                [asdict(packet) for packet in queue] for queue in self.packet_queues
            ],
            "totals": {name: getattr(self, name) for name in _TOTAL_FIELDS},
            "recent": [asdict(event) for event in self.recent],
        }

    @staticmethod
    def _tuples(value):
        return tuple(World._tuples(item) for item in value) if isinstance(value, list) else value

    @classmethod
    def restore(cls, data: dict) -> "World":
        if not isinstance(data, dict):
            raise ValueError("world snapshot must be an object")
        required = {
            "schema", "rules", "instruction_set", "config", "rng", "tick",
            "next_id", "next_packet_id", "event_seq", "banks", "packet_sends",
            "programs", "packet_queues", "totals", "recent",
        }
        missing = required - set(data)
        extra = set(data) - required
        if missing or extra:
            raise ValueError(
                f"world snapshot fields mismatch; missing={sorted(missing)}, extra={sorted(extra)}"
            )
        if (type(data.get("schema")) is not int
                or data.get("schema") != SNAPSHOT_SCHEMA
                or data.get("rules") != RULE_VERSION):
            raise ValueError("unsupported world schema or rule version")
        if data.get("instruction_set") != INSTRUCTION_SET_SHA256:
            raise ValueError("instruction set digest mismatch")
        if not isinstance(data["config"], dict):
            raise ValueError("snapshot config must be an object")
        try:
            cfg = Config(**data["config"])
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid snapshot config") from exc
        if asdict(cfg) != data["config"]:
            raise ValueError("snapshot config is not canonical")
        world = cls(cfg)
        try:
            world.rng.setstate(cls._tuples(data["rng"]))
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid RNG state in snapshot") from exc
        for name in ("tick", "next_id", "next_packet_id", "event_seq"):
            value = data[name]
            if type(value) is not int:
                raise ValueError(f"snapshot {name} must be int")
            setattr(world, name, value)
        if not isinstance(data["banks"], list) or not isinstance(data["packet_sends"], list):
            raise ValueError("snapshot zone arrays must be lists")
        world.banks = [
            float(value) if cls._is_finite_number(value) else math.nan
            for value in data["banks"]
        ]
        world.packet_sends = list(data["packet_sends"])
        if len(world.banks) != cfg.zones or len(world.packet_sends) != cfg.zones:
            raise ValueError("snapshot zone arrays do not match config")

        programs: dict[int, Program] = {}
        if not isinstance(data["programs"], list):
            raise ValueError("snapshot programs must be a list")
        for raw in data["programs"]:
            if not isinstance(raw, dict):
                raise ValueError("invalid program in snapshot")
            item = dict(raw)
            if item.get("challenge") is not None:
                if not isinstance(item["challenge"], dict):
                    raise ValueError("invalid challenge in snapshot")
                item["challenge"] = Challenge(**item["challenge"])
            if item.get("inbox") is not None:
                if not isinstance(item["inbox"], dict):
                    raise ValueError("invalid inbox packet in snapshot")
                item["inbox"] = Packet(**item["inbox"])
            try:
                program = Program(**item)
            except TypeError as exc:
                raise ValueError("invalid program fields in snapshot") from exc
            if type(program.id) is not int:
                raise ValueError("invalid organism id in snapshot")
            if program.id in programs:
                raise ValueError("duplicate organism id in snapshot")
            if (not isinstance(program.code, list)
                    or not cfg.min_genome <= len(program.code) <= cfg.max_genome):
                raise ValueError("snapshot genome outside configured bounds")
            if not isinstance(program.tape, list) or len(program.tape) != cfg.tape_words:
                raise ValueError("snapshot private tape has wrong size")
            programs[program.id] = program
        world.programs = programs

        raw_queues = data["packet_queues"]
        if not isinstance(raw_queues, list):
            raise ValueError("snapshot packet queues must be a list")
        if len(raw_queues) != cfg.zones:
            raise ValueError("snapshot packet queues do not match zones")
        world.packet_queues = []
        for raw_queue in raw_queues:
            if not isinstance(raw_queue, list):
                raise ValueError("snapshot packet queue must be a list")
            if len(raw_queue) > cfg.packet_capacity:
                raise ValueError("snapshot packet queue exceeds capacity")
            queue: deque[Packet] = deque()
            for raw_packet in raw_queue:
                if not isinstance(raw_packet, dict):
                    raise ValueError("invalid packet in snapshot")
                try:
                    packet = Packet(**raw_packet)
                except TypeError as exc:
                    raise ValueError("invalid packet fields in snapshot") from exc
                if (not isinstance(packet.payload, list)
                        or not 0 < len(packet.payload) <= cfg.packet_payload_words
                        or type(packet.ttl) is not int or packet.ttl <= 0):
                    raise ValueError("invalid packet in snapshot")
                queue.append(packet)
            world.packet_queues.append(queue)

        if not isinstance(data["totals"], dict) or set(data["totals"]) != set(_TOTAL_FIELDS):
            raise ValueError("snapshot cumulative fields mismatch")
        for name in _TOTAL_FIELDS:
            value = data["totals"][name]
            setattr(world, name, value)
        world.pending = []
        if not isinstance(data["recent"], list) or len(data["recent"]) > 160:
            raise ValueError("invalid recent event window")
        recent: list[Event] = []
        for raw in data["recent"]:
            if not isinstance(raw, dict):
                raise ValueError("invalid recent event")
            try:
                recent.append(Event(**raw))
            except TypeError as exc:
                raise ValueError("invalid recent event fields") from exc
        world.recent = deque(recent, maxlen=160)
        world.validate()
        try:
            incoming = json.dumps(
                data, sort_keys=True, separators=(",", ":"),
                ensure_ascii=False, allow_nan=False,
            )
            canonical = json.dumps(
                world.snapshot(), sort_keys=True, separators=(",", ":"),
                ensure_ascii=False, allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("snapshot is not canonical JSON") from exc
        if incoming != canonical:
            raise ValueError("snapshot uses non-canonical field values")
        return world

    def fingerprint(self) -> str:
        payload = json.dumps(
            self.snapshot(), sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = [
    "RULE_VERSION", "SNAPSHOT_SCHEMA", "INSTRUCTION_SET_SHA256",
    "Op", "encode", "decode",
    "SEED_PROGRAM", "TASK_NAMES", "Config", "Challenge", "Packet",
    "Program", "Event", "World",
]
