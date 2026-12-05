"""Data contracts for step-aware SOP manual chunking with exact Unicode offsets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SplitPolicy:
    """Configuration governing section/step splitting and overlap boundaries."""

    max_chars: int = 220
    overlap_chars: int = 36
    min_chunk_chars: int = 12
    preserve_exact_offsets: bool = True

    def validate(self) -> None:
        if self.max_chars < 32:
            raise ValueError(f"max_chars must be >= 32, got {self.max_chars}")
        if self.overlap_chars < 0 or self.overlap_chars >= self.max_chars // 2:
            raise ValueError(
                f"overlap_chars must satisfy 0 <= overlap < max_chars // 2, got {self.overlap_chars}"
            )


@dataclass(frozen=True)
class SopDocument:
    """Raw chemical workshop SOP revision document prior to chunking."""

    doc_id: str
    rev_id: str
    title: str
    workshop_unit: str
    ex_zone: str
    min_clearance: int
    effective_from: str
    effective_to: str | None
    status: str
    lock_version: int
    body: str

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "SopDocument":
        return cls(
            doc_id=str(record["doc_id"]),
            rev_id=str(record["rev_id"]),
            title=str(record["title"]),
            workshop_unit=str(record["workshop_unit"]),
            ex_zone=str(record["ex_zone"]),
            min_clearance=int(record["min_clearance"]),
            effective_from=str(record["effective_from"]),
            effective_to=record.get("effective_to"),
            status=str(record.get("status", "ACTIVE")),
            lock_version=int(record.get("lock_version", 1)),
            body=str(record["body"]),
        )


@dataclass(frozen=True)
class SopChunk:
    """Single SOP step or interlock block with exact [char_start, char_end) slice."""

    chunk_id: str
    doc_id: str
    rev_id: str
    title: str
    workshop_unit: str
    ex_zone: str
    min_clearance: int
    section_kind: str
    step_label: str
    char_start: int
    char_end: int
    text: str
    equipment_tags: tuple[str, ...] = field(default_factory=tuple)
    chemical_formulas: tuple[str, ...] = field(default_factory=tuple)
    thresholds: tuple[str, ...] = field(default_factory=tuple)
    is_interlock: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "rev_id": self.rev_id,
            "title": self.title,
            "workshop_unit": self.workshop_unit,
            "ex_zone": self.ex_zone,
            "min_clearance": self.min_clearance,
            "section_kind": self.section_kind,
            "step_label": self.step_label,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "text": self.text,
            "equipment_tags": list(self.equipment_tags),
            "chemical_formulas": list(self.chemical_formulas),
            "thresholds": list(self.thresholds),
            "is_interlock": self.is_interlock,
        }


@dataclass(frozen=True)
class SplitReport:
    """Verification summary of chunking output over one or more SOP revisions."""

    doc_id: str
    rev_id: str
    chunk_count: int
    offset_verified: bool
    interlock_chunk_count: int
    chunks: tuple[SopChunk, ...]
