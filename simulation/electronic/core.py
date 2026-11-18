"""Deterministic instruction ecology. No OS commands or arbitrary Python execution.

Seeds are engineered replicators, not a claim of spontaneous origin. Selection
is a consequence of execution-credit and memory scarcity, never a fitness sort.
All instruction effects, including replication, occur in this interpreter.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from enum import IntEnum
import hashlib
import json
import math
import random


class Op(IntEnum):
    NOP = 0
    READ = 1
    XOR = 2
    ADD = 3
    NAND = 4
    EMIT = 5
    RESERVE = 6
    COPY = 7
    COPY_LOOP = 8
    DIVIDE = 9
    RESTART = 10
    HOP = 11
    SWAP = 12
    INC = 13
    IFZERO = 14


SEED_PROGRAM = [int(x) for x in (
    Op.READ, Op.XOR, Op.EMIT, Op.RESERVE, Op.COPY,
    Op.COPY_LOOP, Op.DIVIDE, Op.RESTART)]
TASK_NAMES = ("XOR", "ADD", "NAND")
RULE_VERSION = "electronic-substrate-1"


@dataclass(frozen=True)
class Config:
    seed: int = 20260928
    founders: int = 12
    max_population: int = 192
    memory_words: int = 4096
    cpu_slots: int = 1536
    quantum: int = 8
    zones: int = 4
    supply_per_zone: float = 12.0
    bank_capacity: float = 60.0
    task_reward: float = 6.0
    instruction_cost: float = 0.04
    memory_rent: float = 0.004
    initial_credit: float = 40.0
    credit_cap: float = 100.0
    child_credit: float = 16.0
    divide_cost: float = 2.0
    mutation_rate: float = 0.012
    mutation_enabled: bool = True
    min_genome: int = 4
    max_genome: int = 48
    season_ticks: int = 1200

    def __post_init__(self) -> None:
        for key in ("seed", "founders", "max_population", "memory_words", "cpu_slots",
                    "quantum", "zones", "min_genome", "max_genome", "season_ticks"):
            val = getattr(self, key)
            if type(val) is not int or val < (0 if key == "seed" else 1):
                raise ValueError(f"{key} must be a positive integer (seed may be zero)")
        for key in ("supply_per_zone", "bank_capacity", "task_reward", "instruction_cost",
                    "memory_rent", "initial_credit", "credit_cap", "child_credit", "divide_cost"):
            val = getattr(self, key)
            if not math.isfinite(val) or val <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if not 0 <= self.mutation_rate <= 1 or type(self.mutation_enabled) is not bool:
            raise ValueError("invalid mutation setting")
        if not self.min_genome <= len(SEED_PROGRAM) <= self.max_genome:
            raise ValueError("genome bounds exclude the seed")
        if self.founders > self.max_population or self.memory_words < self.founders * len(SEED_PROGRAM):
            raise ValueError("founders exceed capacity")
        if self.child_credit * 2 + self.divide_cost > self.credit_cap:
            raise ValueError("credit cap makes division impossible")
        if self.initial_credit > self.credit_cap:
            raise ValueError("initial credit exceeds the credit cap")


@dataclass
class Program:
    id: int
    parent: int | None
    generation: int
    born: int
    zone: int
    code: list[int]
    credit: float
    ip: int = 0
    a: int = 0
    b: int = 0
    register: int = 0
    expected: int | None = None
    task: str = ""
    buffer: list[int] | None = None
    copy_head: int = 0
    reserved: int = 0
    offspring: int = 0
    executions: int = 0
    successes: int = 0
    inherited_changes: int = 0
    last_op: str = "NEW"

    @property
    def genotype(self) -> str:
        return hashlib.sha256(bytes(self.code)).hexdigest()[:12]


@dataclass(frozen=True)
class Event:
    seq: int
    tick: int
    kind: str
    organism: int | None
    detail: dict = field(default_factory=dict)


class World:
    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.rng = random.Random(self.config.seed)
        self.tick = 0
        self.next_id = 1
        self.event_seq = 0
        self.programs: dict[int, Program] = {}
        self.banks = [self.config.bank_capacity] * self.config.zones
        self.pending: list[Event] = []
        self.recent: deque[Event] = deque(maxlen=100)
        self.total_births = 0
        self.total_deaths = 0
        self.mutated_births = 0
        self.descendant_births = 0
        self.max_generation = 0
        self.total_instructions = 0
        self.total_services = 0
        self.credits_issued = 0.0
        self.credits_spent = 0.0
        self.credits_lost = 0.0
        self.last_slots = 0
        self.last_births = 0
        self.last_deaths = 0
        self.last_services = 0
        for i in range(self.config.founders):
            self._new(SEED_PROGRAM[:], None, 0, i % self.config.zones,
                      self.config.initial_credit)
        self.initial_credits = sum(p.credit for p in self.programs.values())
        self.emit("WORLD_CREATED", None, {"rule_version": RULE_VERSION,
                  "seed": self.config.seed, "engineered_seed": True})

    def emit(self, kind: str, organism: int | None, detail: dict | None = None) -> None:
        self.event_seq += 1
        e = Event(self.event_seq, self.tick, kind, organism, detail or {})
        self.pending.append(e)
        self.recent.append(e)

    def drain_events(self) -> list[Event]:
        result, self.pending = self.pending, []
        return result

    def _new(self, code: list[int], parent: int | None, generation: int,
             zone: int, credit: float, changes: int = 0) -> Program:
        p = Program(self.next_id, parent, generation, self.tick, zone, code, credit,
                    inherited_changes=changes)
        self.next_id += 1
        self.programs[p.id] = p
        self.total_births += 1
        self.max_generation = max(self.max_generation, generation)
        if parent is not None:
            self.mutated_births += int(changes > 0)
            self.descendant_births += 1
        self.emit("BIRTH", p.id, {"parent": parent, "generation": generation,
                  "genotype": p.genotype, "code": code[:], "changes": changes,
                  "zone": zone, "credit": credit})
        return p

    @property
    def used_memory(self) -> int:
        return sum(len(p.code) + p.reserved for p in self.programs.values())

    def charge(self, p: Program, cost: float) -> None:
        paid = min(p.credit, cost)
        p.credit -= paid
        self.credits_spent += paid

    def _die(self, p: Program) -> None:
        self.credits_lost += p.credit
        self.total_deaths += 1
        self.emit("DEATH", p.id, {"cause": "execution_credit_exhausted",
                  "parent": p.parent, "generation": p.generation,
                  "genotype": p.genotype, "age": self.tick - p.born,
                  "offspring": p.offspring, "executions": p.executions})
        del self.programs[p.id]

    def task_weights(self, zone: int) -> list[int]:
        # A declared environmental schedule, not a reward for a chosen genotype.
        season = (self.tick // self.config.season_ticks + zone) % 3
        return ([8, 1, 1], [5, 4, 1], [5, 1, 4])[season]

    def _copy(self, p: Program) -> None:
        if p.buffer is None or p.copy_head >= len(p.code):
            return
        value = p.code[p.copy_head]
        rate = self.config.mutation_rate if self.config.mutation_enabled else 0
        if rate and self.rng.random() < rate:
            mode = self.rng.randrange(3)
            if mode == 0:
                choices = [int(op) for op in Op if int(op) != value]
                p.buffer.append(self.rng.choice(choices))
            elif mode == 1:
                p.buffer.append(value)
                if len(p.buffer) < p.reserved:
                    p.buffer.append(self.rng.randrange(len(Op)))
            # mode 2 is a deletion; still advance source copy head.
        else:
            p.buffer.append(value)
        del p.buffer[p.reserved:]
        p.copy_head += 1

    def execute(self, p: Program) -> None:
        cfg = self.config
        op = Op(p.code[p.ip % len(p.code)])
        p.ip = (p.ip + 1) % len(p.code)
        p.executions += 1
        self.total_instructions += 1
        self.charge(p, cfg.instruction_cost)
        p.last_op = op.name
        if p.credit <= 0:
            return
        if op == Op.READ:
            p.a, p.b = self.rng.randrange(256), self.rng.randrange(256)
            p.task = self.rng.choices(TASK_NAMES, self.task_weights(p.zone))[0]
            p.expected = {"XOR": p.a ^ p.b, "ADD": (p.a + p.b) & 255,
                          "NAND": (~(p.a & p.b)) & 255}[p.task]
        elif op == Op.XOR:
            p.register = p.a ^ p.b
        elif op == Op.ADD:
            p.register = (p.a + p.b) & 255
        elif op == Op.NAND:
            p.register = (~(p.a & p.b)) & 255
        elif op == Op.SWAP:
            p.a, p.register = p.register, p.a
        elif op == Op.INC:
            p.register = (p.register + 1) & 255
        elif op == Op.IFZERO and p.register == 0:
            p.ip = (p.ip + 1) % len(p.code)
        elif op == Op.EMIT:
            if p.expected is not None and p.register == p.expected:
                gain = min(cfg.task_reward, self.banks[p.zone], cfg.credit_cap - p.credit)
                self.banks[p.zone] -= gain
                p.credit += gain
                self.credits_issued += gain
                p.successes += 1
                self.total_services += 1
            p.expected = None  # a request can only be submitted once
        elif op == Op.RESERVE:
            if p.buffer is None:
                need = min(cfg.max_genome, len(p.code) + 2)
                if self.used_memory + need <= cfg.memory_words:
                    p.buffer, p.copy_head, p.reserved = [], 0, need
        elif op == Op.COPY:
            self._copy(p)
        elif op == Op.COPY_LOOP:
            if p.buffer is not None and p.copy_head < len(p.code):
                p.ip = (p.ip - 2) % len(p.code)
        elif op == Op.DIVIDE:
            if (p.buffer is not None and p.copy_head >= len(p.code)
                    and cfg.min_genome <= len(p.buffer) <= cfg.max_genome
                    and p.credit >= cfg.child_credit * 2 + cfg.divide_cost
                    and len(self.programs) < cfg.max_population):
                code = p.buffer[:]
                changes = sum(a != b for a, b in zip(p.code, code)) + abs(len(p.code) - len(code))
                self.charge(p, cfg.divide_cost)
                p.credit -= cfg.child_credit  # transferred, not created
                p.buffer, p.copy_head, p.reserved = None, 0, 0
                self._new(code, p.id, p.generation + 1, p.zone, cfg.child_credit, changes)
                p.offspring += 1
            elif p.buffer is not None and p.copy_head >= len(p.code):
                # Rejected division releases the allocation; next loop may retry.
                p.buffer, p.copy_head, p.reserved = None, 0, 0
        elif op == Op.RESTART:
            p.ip = 0
        elif op == Op.HOP:
            p.zone = (p.zone + 1 + p.register % max(1, cfg.zones - 1)) % cfg.zones

    def step(self) -> None:
        self.tick += 1
        before = (self.total_births, self.total_deaths, self.total_services)
        cfg = self.config
        self.banks = [min(cfg.bank_capacity, b + cfg.supply_per_zone) for b in self.banks]
        if self.tick % cfg.season_ticks == 0:
            self.emit("DEMAND_SHIFT", None, {"weights": [self.task_weights(z) for z in range(cfg.zones)]})
        ids = sorted(self.programs)
        self.rng.shuffle(ids)  # scheduler lottery is part of saved world RNG
        for oid in ids:
            p = self.programs[oid]
            self.charge(p, (len(p.code) + p.reserved) * cfg.memory_rent)
            if p.credit <= 0:
                self._die(p)
        slots = cfg.cpu_slots
        # Round robin within a shuffled epoch; new children execute next tick.
        for _ in range(cfg.quantum):
            for oid in ids:
                if slots <= 0:
                    break
                p = self.programs.get(oid)
                if p is None:
                    continue
                self.execute(p)
                slots -= 1
                if p.credit <= 0:
                    self._die(p)
            if slots <= 0:
                break
        self.last_slots = cfg.cpu_slots - slots
        self.last_births = self.total_births - before[0]
        self.last_deaths = self.total_deaths - before[1]
        self.last_services = self.total_services - before[2]
        if not self.programs and self.last_deaths:
            self.emit("EXTINCTION", None, {"automatic_reseed": False})

    def metrics(self) -> dict:
        counts = Counter(p.genotype for p in self.programs.values())
        n = len(self.programs)
        entropy = -sum((c/n) * math.log2(c/n) for c in counts.values()) if n else 0.0
        return {"tick": self.tick, "alive": n, "births": self.total_births,
                "deaths": self.total_deaths, "mutated_births": self.mutated_births,
                "descendant_births": self.descendant_births, "max_generation": self.max_generation,
                "living_generation": max((p.generation for p in self.programs.values()), default=0),
                "genotypes": len(counts), "diversity": round(entropy, 5),
                "memory_used": self.used_memory, "memory_limit": self.config.memory_words,
                "cpu_used": self.last_slots, "cpu_limit": self.config.cpu_slots,
                "instructions": self.total_instructions, "services": self.total_services,
                "credits": round(sum(p.credit for p in self.programs.values()), 6),
                "credits_issued": self.credits_issued, "credits_spent": self.credits_spent,
                "credits_lost": self.credits_lost, "initial_credits": self.initial_credits,
                "births_tick": self.last_births, "deaths_tick": self.last_deaths,
                "services_tick": self.last_services,
                "mean_length": round(sum(len(p.code) for p in self.programs.values()) / max(n, 1), 2)}

    def snapshot(self) -> dict:
        return {"schema": 1, "rules": RULE_VERSION, "config": asdict(self.config),
                "rng": self.rng.getstate(), "tick": self.tick, "next_id": self.next_id,
                "event_seq": self.event_seq, "banks": self.banks[:],
                "programs": [asdict(p) for p in self.programs.values()],
                "totals": {k: getattr(self, k) for k in (
                    "total_births", "total_deaths", "mutated_births", "descendant_births",
                    "max_generation", "total_instructions", "total_services", "credits_issued",
                    "credits_spent", "credits_lost", "initial_credits", "last_slots",
                    "last_births", "last_deaths", "last_services")},
                "recent": [asdict(e) for e in self.recent]}

    @classmethod
    def restore(cls, data: dict) -> World:
        if data.get("schema") != 1 or data.get("rules") != RULE_VERSION:
            raise ValueError("unsupported world schema or rule version")
        def tuples(x):
            return tuple(tuples(v) for v in x) if isinstance(x, list) else x
        w = cls(Config(**data["config"]))
        w.rng.setstate(tuples(data["rng"]))
        w.tick, w.next_id, w.event_seq = data["tick"], data["next_id"], data["event_seq"]
        w.banks = list(data["banks"])
        w.programs = {p["id"]: Program(**p) for p in data["programs"]}
        for k, v in data["totals"].items():
            setattr(w, k, v)
        w.pending = []
        w.recent = deque((Event(**e) for e in data["recent"]), maxlen=100)
        return w

    def fingerprint(self) -> str:
        payload = json.dumps(self.snapshot(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()
