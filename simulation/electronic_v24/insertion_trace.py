"""Conservative lineage evidence for words inserted by basal replication.

Length and execution of a high address do not identify a newly inserted word.
Basal replication records the insertion locus.  This observer follows the
exact word and its locus through known basal copies.
Programmed division is deliberately left unresolved because its copy buffer
can reorder or overwrite source words.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class InsertionMarker:
    origin: int
    born: int
    word: int
    address: int
    depth: int = 0


class InsertionTrace:
    def __init__(self) -> None:
        self.codes: dict[int, tuple[int, ...]] = {}
        self.carriers: dict[int, tuple[InsertionMarker, ...]] = {}
        self.origins: dict[int, InsertionMarker] = {}
        self.verified_descendant_births: dict[int, int] = {}
        self.maximum_depth: dict[int, int] = {}
        self.unresolved_insertions = 0
        self.executed_carriers: set[tuple[int, int]] = set()
        self.service_carriers: set[tuple[int, int]] = set()
        self.reproducing_carriers: set[tuple[int, int]] = set()
        self.active_retained_parent_origins: set[int] = set()
        self.survived_1000: set[int] = set()
        self.survived_2000: set[int] = set()

    def birth(self, organism: int, parent: int | None, mode: str,
              code: Iterable[int], inserted_words: int, tick: int,
              inserted_at: int | None = None) -> None:
        child_code = tuple(code)
        parent_code = self.codes.get(parent) if parent is not None else None
        markers: list[InsertionMarker] = []
        known_locus = (
            (inserted_words == 0 and inserted_at is None)
            or (inserted_words == 1 and type(inserted_at) is int
                and parent_code is not None
                and 1 <= inserted_at < len(parent_code))
        )
        basal_copy = (mode == "basal" and parent_code is not None
                      and known_locus
                      and inserted_words in (0, 1)
                      and len(child_code) == len(parent_code) + inserted_words)
        if basal_copy:
            insertion_at = inserted_at if inserted_at is not None else len(parent_code)
            for marker in self.carriers.get(parent, ()):
                address = marker.address + int(
                    inserted_words == 1 and marker.address >= insertion_at)
                if (address < len(child_code)
                        and parent_code[marker.address] == marker.word
                        and child_code[address] == marker.word):
                    inherited = InsertionMarker(
                        marker.origin, marker.born, marker.word,
                        address, marker.depth + 1,
                    )
                    markers.append(inherited)
                    self.verified_descendant_births[marker.origin] = (
                        self.verified_descendant_births.get(marker.origin, 0) + 1)
                    self.maximum_depth[marker.origin] = max(
                        marker.depth + 1,
                        self.maximum_depth.get(marker.origin, 0),
                    )
                    if (marker.origin, parent) in self.executed_carriers:
                        self.active_retained_parent_origins.add(marker.origin)
            if inserted_words == 1:
                marker = InsertionMarker(
                    organism, tick, child_code[insertion_at], insertion_at)
                markers.append(marker)
                self.origins[organism] = marker
                self.maximum_depth[organism] = 0
        elif inserted_words:
            self.unresolved_insertions += 1
        self.codes[organism] = child_code
        self.carriers[organism] = tuple(markers)

    def observe(self, programs: Iterable, tick: int) -> None:
        for program in programs:
            for marker in self.carriers.get(program.id, ()):
                if marker.address >= len(program.ip_counts):
                    continue
                if not program.ip_counts[marker.address]:
                    continue
                carrier = (marker.origin, program.id)
                self.executed_carriers.add(carrier)
                if program.successes:
                    self.service_carriers.add(carrier)
                if program.offspring:
                    self.reproducing_carriers.add(carrier)
                age = tick - marker.born
                if age >= 1000:
                    self.survived_1000.add(marker.origin)
                if age >= 2000:
                    self.survived_2000.add(marker.origin)

    def living(self, programs: Iterable) -> dict:
        living = list(programs)
        carriers = [p for p in living if self.carriers.get(p.id)]
        active = [p for p in carriers if any(
            marker.address < len(p.ip_counts) and p.ip_counts[marker.address]
            for marker in self.carriers[p.id]
        )]
        origins = {marker.origin for p in carriers
                   for marker in self.carriers[p.id]}
        return {
            "carriers": len(carriers),
            "active_carriers": len(active),
            "origins": len(origins),
            "max_retained_depth": max(
                (marker.depth for p in carriers
                 for marker in self.carriers[p.id]), default=0),
        }

    def summary(self, programs: Iterable) -> dict:
        result = self.living(programs)
        result.update({
            "verified_insertions": len(self.origins),
            "unresolved_insertions": self.unresolved_insertions,
            "insertions_with_executed_word": len({
                origin for origin, _ in self.executed_carriers}),
            "executed_carrier_count": len(self.executed_carriers),
            "insertions_with_executed_service_carrier": len({
                origin for origin, _ in self.service_carriers}),
            "insertions_with_executed_reproducer": len({
                origin for origin, _ in self.reproducing_carriers}),
            "insertions_with_active_retained_parent": len(
                self.active_retained_parent_origins),
            "verified_retained_descendant_births": sum(
                self.verified_descendant_births.values()),
            "insertions_with_grandchild_retention": sum(
                depth >= 2 for depth in self.maximum_depth.values()),
            "insertions_with_active_lineage_at_1000_ticks": len(
                self.survived_1000),
            "insertions_with_active_lineage_at_2000_ticks": len(
                self.survived_2000),
        })
        return result
