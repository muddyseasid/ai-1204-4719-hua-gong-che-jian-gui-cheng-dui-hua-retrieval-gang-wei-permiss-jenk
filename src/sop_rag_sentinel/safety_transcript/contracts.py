"""Data contracts for safety transcripts, tamper-evident chain checks, and shift responses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ShiftQueryRequest:
    """Incoming multi-turn workshop shift query with operator and timestamp context."""

    session_id: str
    operator_id: str
    query: str
    query_time: str
    history: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ShiftQueryRequest":
        return cls(
            session_id=str(raw.get("session_id", "SHIFT-ADHOC")),
            operator_id=str(raw["operator_id"]),
            query=str(raw["query"]),
            query_time=str(raw.get("query_time", "2026-11-26T12:00:00Z")),
            history=tuple(raw.get("history", [])),
        )


@dataclass(frozen=True)
class SafetyTranscriptEntry:
    """Immutable audit record capturing ACL blocks, superseded prunes, and verified citations."""

    transcript_id: str
    session_id: str
    operator_id: str
    query_text: str
    rewritten_query: str
    verdict: str
    reason_code: str
    policy_epoch_digest: str
    cache_hit: bool
    calibrated_confidence: float
    prev_hash: str
    record_hash: str
    created_at: str
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "transcript_id": self.transcript_id,
            "session_id": self.session_id,
            "operator_id": self.operator_id,
            "query_text": self.query_text,
            "rewritten_query": self.rewritten_query,
            "verdict": self.verdict,
            "reason_code": self.reason_code,
            "policy_epoch_digest": self.policy_epoch_digest,
            "cache_hit": self.cache_hit,
            "calibrated_confidence": round(self.calibrated_confidence, 6),
            "prev_hash": self.prev_hash,
            "record_hash": self.record_hash,
            "created_at": self.created_at,
            "payload": self.payload,
        }


@dataclass(frozen=True)
class ChainVerificationReport:
    """Integrity verification result over the SHA-256 safety transcript hash chain."""

    total_records: int
    intact: bool
    broken_transcript_id: str | None = None
    reason: str = "OK"

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_records": self.total_records,
            "intact": self.intact,
            "broken_transcript_id": self.broken_transcript_id,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ShiftQueryResponse:
    """End-to-end shift query response with transcript provenance and governance metadata."""

    transcript_id: str
    session_id: str
    operator_id: str
    original_query: str
    rewritten_query: str
    verdict: str
    reason_code: str
    refused: bool
    answer_text: str
    calibrated_confidence: float
    cache_hit: bool
    policy_epoch_digest: str
    cited_rev_ids: tuple[str, ...]
    acl_blocked_count: int
    superseded_pruned_rev_ids: tuple[str, ...]
    clause_traces: tuple[dict[str, Any], ...]
    record_hash: str
    emergency_sections: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    routine_sections: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    truncated_routine_count: int = 0
    high_risk_query: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "transcript_id": self.transcript_id,
            "session_id": self.session_id,
            "operator_id": self.operator_id,
            "original_query": self.original_query,
            "rewritten_query": self.rewritten_query,
            "verdict": self.verdict,
            "reason_code": self.reason_code,
            "refused": self.refused,
            "answer_text": self.answer_text,
            "calibrated_confidence": round(self.calibrated_confidence, 6),
            "cache_hit": self.cache_hit,
            "policy_epoch_digest": self.policy_epoch_digest,
            "cited_rev_ids": list(self.cited_rev_ids),
            "acl_blocked_count": self.acl_blocked_count,
            "superseded_pruned_rev_ids": list(self.superseded_pruned_rev_ids),
            "clause_traces": list(self.clause_traces),
            "record_hash": self.record_hash,
            "emergency_sections": [dict(s) for s in self.emergency_sections],
            "routine_sections": [dict(s) for s in self.routine_sections],
            "truncated_routine_count": self.truncated_routine_count,
            "high_risk_query": self.high_risk_query,
        }
