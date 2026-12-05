"""Service facade for workshop role gatekeeping and optimistic-lock ACL management."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from sop_rag_sentinel.core.sop_ledger import SopLedger
from sop_rag_sentinel.manual_splitter.contracts import SopChunk
from sop_rag_sentinel.role_gatekeeper.clearance_arbiter import (
    evaluate_chunk_clearance,
    filter_authorized_chunks,
)
from sop_rag_sentinel.role_gatekeeper.contracts import (
    AclRule,
    ClearanceDecision,
    GatekeeperFilterResult,
    OperatorProfile,
)


class RoleGatekeeperService:
    """Enforces order-independent workshop role/Ex-zone ACL rules backed by SQLite WAL."""

    def __init__(self, ledger: SopLedger) -> None:
        self.ledger = ledger
        self.priority_table = dict(ledger.config.get("acl_priority_table", {}))

    def get_operator(self, operator_id: str) -> OperatorProfile:
        rec = self.ledger.get_operator(operator_id)
        if rec is None:
            raise KeyError(f"Unknown operator_id: {operator_id}")
        return OperatorProfile.from_record(rec)

    def load_rules(self) -> list[AclRule]:
        return [AclRule.from_record(r) for r in self.ledger.list_acl_rules()]

    def evaluate_single(
        self,
        operator: OperatorProfile,
        chunk: SopChunk,
        rules: list[AclRule] | None = None,
    ) -> ClearanceDecision:
        active_rules = rules if rules is not None else self.load_rules()
        return evaluate_chunk_clearance(operator, chunk, active_rules, self.priority_table)

    def filter_chunks_for_operator(
        self,
        operator_id: str,
        chunks: list[SopChunk],
        rules_override: list[AclRule] | None = None,
    ) -> GatekeeperFilterResult:
        operator = self.get_operator(operator_id)
        active_rules = rules_override if rules_override is not None else self.load_rules()
        return filter_authorized_chunks(operator, chunks, active_rules, self.priority_table)

    def operator_context_digest(self, operator_id: str) -> str:
        operator = self.get_operator(operator_id)
        rules = self.load_rules()
        payload = {
            "operator_id": operator.operator_id,
            "role": operator.role,
            "clearance_level": operator.clearance_level,
            "authorized_units": list(operator.authorized_units),
            "certifications": list(operator.certifications),
            "temporary_suspended": operator.temporary_suspended,
            "lock_version": operator.lock_version,
            "rule_versions": [(r.rule_id, r.priority, r.effect, r.lock_version) for r in rules],
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def update_operator_clearance(
        self,
        operator_id: str,
        expected_lock_version: int,
        role: str | None = None,
        clearance_level: int | None = None,
        authorized_units: list[str] | None = None,
        certifications: list[str] | None = None,
        temporary_suspended: bool | None = None,
    ) -> dict[str, Any]:
        return self.ledger.update_operator_tx(
            operator_id=operator_id,
            expected_lock_version=expected_lock_version,
            role=role,
            clearance_level=clearance_level,
            authorized_units=authorized_units,
            certifications=certifications,
            temporary_suspended=temporary_suspended,
        )

    def upsert_rule(
        self,
        rule_record: dict[str, Any],
        expected_lock_version: int | None = None,
    ) -> dict[str, Any]:
        return self.ledger.upsert_acl_rule(rule_record, expected_lock_version=expected_lock_version)
