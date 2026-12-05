"""Data contracts for SOP revision lifecycle, window overlaps, and cache invalidation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sop_rag_sentinel.manual_splitter.contracts import SopChunk


class EffectiveWindowOverlapError(ValueError):
    """Raised when a new or updated active SOP revision overlaps an existing active window."""

    def __init__(self, conflicts: list["WindowOverlapConflict"]) -> None:
        self.conflicts = tuple(conflicts)
        summary = "; ".join(
            f"{c.doc_id}: {c.rev_a} overlaps {c.rev_b} on [{c.overlap_start}, {c.overlap_end or 'OPEN'})"
            for c in conflicts
        )
        super().__init__(f"SOP effective window overlap conflict: {summary}")


@dataclass(frozen=True)
class RevisionWindow:
    """Effective validity window of a single SOP revision."""

    doc_id: str
    rev_id: str
    effective_from: str
    effective_to: str | None
    status: str
    lock_version: int

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "RevisionWindow":
        return cls(
            doc_id=str(record["doc_id"]),
            rev_id=str(record["rev_id"]),
            effective_from=str(record["effective_from"]),
            effective_to=record.get("effective_to"),
            status=str(record.get("status", "ACTIVE")).upper(),
            lock_version=int(record.get("lock_version", 1)),
        )


@dataclass(frozen=True)
class WindowOverlapConflict:
    """Detected overlap conflict between two active revisions of the same SOP document."""

    doc_id: str
    rev_a: str
    rev_b: str
    overlap_start: str
    overlap_end: str | None
    conflict_code: str = "OVERLAP_ACTIVE_WINDOW"

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "rev_a": self.rev_a,
            "rev_b": self.rev_b,
            "overlap_start": self.overlap_start,
            "overlap_end": self.overlap_end,
            "conflict_code": self.conflict_code,
        }


@dataclass(frozen=True)
class PrunedChunkRecord:
    """Audit record for a chunk excluded due to superseding tombstone or effective window."""

    chunk_id: str
    doc_id: str
    rev_id: str
    reason_code: str
    replaced_by_rev_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "rev_id": self.rev_id,
            "reason_code": self.reason_code,
            "replaced_by_rev_id": self.replaced_by_rev_id,
        }


@dataclass(frozen=True)
class PruneResult:
    """Result of filtering chunks against active revision windows and superseded tombstones."""

    query_time: str
    policy_epoch_digest: str
    active_chunks: tuple[SopChunk, ...]
    pruned_records: tuple[PrunedChunkRecord, ...]
    window_conflicts: tuple[WindowOverlapConflict, ...] = field(default_factory=tuple)

    def to_summary(self) -> dict[str, Any]:
        return {
            "query_time": self.query_time,
            "policy_epoch_digest": self.policy_epoch_digest,
            "active_chunk_count": len(self.active_chunks),
            "pruned_chunk_count": len(self.pruned_records),
            "pruned_rev_ids": sorted({p.rev_id for p in self.pruned_records}),
            "window_conflict_count": len(self.window_conflicts),
        }


@dataclass(frozen=True)
class SupersedeReceipt:
    """Confirmation payload returned after optimistic-lock superseding and cache invalidation."""

    superseded_rev_id: str
    new_lock_version: int
    replaced_by_rev_id: str | None
    invalidated_cache_entries: int
    policy_epoch_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "superseded_rev_id": self.superseded_rev_id,
            "new_lock_version": self.new_lock_version,
            "replaced_by_rev_id": self.replaced_by_rev_id,
            "invalidated_cache_entries": self.invalidated_cache_entries,
            "policy_epoch_digest": self.policy_epoch_digest,
        }
