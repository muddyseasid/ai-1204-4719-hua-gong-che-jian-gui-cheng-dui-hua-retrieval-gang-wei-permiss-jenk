"""Data contracts for order-independent workshop role and Ex-zone ACL arbitration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sop_rag_sentinel.manual_splitter.contracts import SopChunk


@dataclass(frozen=True)
class OperatorProfile:
    """Workshop shift operator clearance and zone qualification record."""

    operator_id: str
    name: str
    role: str
    clearance_level: int
    authorized_units: tuple[str, ...]
    certifications: tuple[str, ...]
    temporary_suspended: bool = False
    lock_version: int = 1

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "OperatorProfile":
        return cls(
            operator_id=str(record["operator_id"]),
            name=str(record["name"]),
            role=str(record["role"]),
            clearance_level=int(record["clearance_level"]),
            authorized_units=tuple(sorted(record.get("authorized_units", []))),
            certifications=tuple(sorted(record.get("certifications", []))),
            temporary_suspended=bool(record.get("temporary_suspended", False)),
            lock_version=int(record.get("lock_version", 1)),
        )


@dataclass(frozen=True)
class AclRule:
    """Explicit priority access control rule for workshop units and Ex zones."""

    rule_id: str
    rule_kind: str
    effect: str
    priority: int
    role: str
    workshop_unit: str
    ex_zone: str
    min_clearance: int
    required_cert: str | None
    reason_code: str
    lock_version: int = 1

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "AclRule":
        return cls(
            rule_id=str(record["rule_id"]),
            rule_kind=str(record["rule_kind"]),
            effect=str(record["effect"]).upper(),
            priority=int(record["priority"]),
            role=str(record["role"]),
            workshop_unit=str(record["workshop_unit"]),
            ex_zone=str(record["ex_zone"]),
            min_clearance=int(record.get("min_clearance", 0)),
            required_cert=record.get("required_cert"),
            reason_code=str(record["reason_code"]),
            lock_version=int(record.get("lock_version", 1)),
        )


@dataclass(frozen=True)
class ClearanceDecision:
    """Deterministic arbitration verdict for one operator against one SOP chunk."""

    chunk_id: str
    doc_id: str
    rev_id: str
    workshop_unit: str
    ex_zone: str
    allowed: bool
    matched_rule_id: str
    matched_rule_kind: str
    priority: int
    reason_code: str
    conflicting_rule_ids: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "rev_id": self.rev_id,
            "workshop_unit": self.workshop_unit,
            "ex_zone": self.ex_zone,
            "allowed": self.allowed,
            "matched_rule_id": self.matched_rule_id,
            "matched_rule_kind": self.matched_rule_kind,
            "priority": self.priority,
            "reason_code": self.reason_code,
            "conflicting_rule_ids": list(self.conflicting_rule_ids),
        }


@dataclass(frozen=True)
class GatekeeperFilterResult:
    """Pre-retrieval ACL partition separating authorized chunks from blocked chunks."""

    operator_id: str
    operator_role: str
    authorized_chunks: tuple[SopChunk, ...]
    denied_decisions: tuple[ClearanceDecision, ...]
    allowed_decisions: tuple[ClearanceDecision, ...]
    primary_deny_reason: str | None = None

    def to_summary(self) -> dict[str, Any]:
        return {
            "operator_id": self.operator_id,
            "operator_role": self.operator_role,
            "authorized_count": len(self.authorized_chunks),
            "denied_count": len(self.denied_decisions),
            "primary_deny_reason": self.primary_deny_reason,
            "denied_reason_codes": sorted({d.reason_code for d in self.denied_decisions}),
        }
