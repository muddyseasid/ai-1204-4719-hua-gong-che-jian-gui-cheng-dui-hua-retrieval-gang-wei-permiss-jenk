"""Data contracts for the atomic clause ledger (non-overlapping verbatim SOP sentences)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Disposition-changing clause kinds that must always be covered for high-risk
# nitration/interlock questions: interlock actions, explosion-proof bans, and
# emergency/evacuation requirements.
CLAUSE_KIND_INTERLOCK = "interlock"
CLAUSE_KIND_EX_SAFETY = "ex_safety"
CLAUSE_KIND_EMERGENCY = "emergency"
CLAUSE_KIND_OPERATION = "operation_step"
CLAUSE_KIND_OTHER = "other"

SAFETY_CLAUSE_KINDS: frozenset[str] = frozenset(
    {CLAUSE_KIND_INTERLOCK, CLAUSE_KIND_EX_SAFETY, CLAUSE_KIND_EMERGENCY}
)


@dataclass(frozen=True)
class AtomicClause:
    """One atomic SOP sentence with an exact, read-back-verifiable body offset.

    ``body[char_start:char_end] == text`` always holds against the original
    revision body. Overlapping source chunks mapping onto the same body span
    collapse into exactly one ledger entry (keyed by ``(rev_id, char_start,
    char_end)``), so a sentence is never emitted twice and offsets never drift.
    """

    clause_id: str
    doc_id: str
    rev_id: str
    title: str
    workshop_unit: str
    ex_zone: str
    min_clearance: int
    clause_kind: str
    section_label: str
    char_start: int
    char_end: int
    text: str
    source_chunk_ids: tuple[str, ...] = field(default_factory=tuple)
    equipment_tags: tuple[str, ...] = field(default_factory=tuple)
    chemical_formulas: tuple[str, ...] = field(default_factory=tuple)
    thresholds: tuple[str, ...] = field(default_factory=tuple)
    is_interlock: bool = False

    @property
    def is_safety_critical(self) -> bool:
        return self.clause_kind in SAFETY_CLAUSE_KINDS

    @property
    def dedup_key(self) -> tuple[str, int, int]:
        return (self.rev_id, self.char_start, self.char_end)

    def to_dict(self) -> dict[str, Any]:
        return {
            "clause_id": self.clause_id,
            "doc_id": self.doc_id,
            "rev_id": self.rev_id,
            "title": self.title,
            "workshop_unit": self.workshop_unit,
            "ex_zone": self.ex_zone,
            "min_clearance": self.min_clearance,
            "clause_kind": self.clause_kind,
            "section_label": self.section_label,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "text": self.text,
            "source_chunk_ids": list(self.source_chunk_ids),
            "equipment_tags": list(self.equipment_tags),
            "chemical_formulas": list(self.chemical_formulas),
            "thresholds": list(self.thresholds),
            "is_interlock": self.is_interlock,
            "is_safety_critical": self.is_safety_critical,
        }


@dataclass(frozen=True)
class ClauseExtractionReport:
    """Verification summary of clause extraction over one SOP revision."""

    doc_id: str
    rev_id: str
    body_length: int
    clause_count: int
    safety_clause_count: int
    offset_verified: bool
    duplicate_span_collisions: int
    clauses: tuple[AtomicClause, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "rev_id": self.rev_id,
            "body_length": self.body_length,
            "clause_count": self.clause_count,
            "safety_clause_count": self.safety_clause_count,
            "offset_verified": self.offset_verified,
            "duplicate_span_collisions": self.duplicate_span_collisions,
            "clauses": [c.to_dict() for c in self.clauses],
        }
