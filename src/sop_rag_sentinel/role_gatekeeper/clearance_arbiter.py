"""Order-independent explicit priority arbiter for workshop ACL and Ex-zone rules."""

from __future__ import annotations

from sop_rag_sentinel.manual_splitter.contracts import SopChunk
from sop_rag_sentinel.role_gatekeeper.contracts import (
    AclRule,
    ClearanceDecision,
    GatekeeperFilterResult,
    OperatorProfile,
)

KIND_PRIORITY_FLOOR: dict[str, int] = {
    "TEMP_SUSPEND_DENY": 1000,
    "EX_ZONE_DENY": 900,
    "CLEARANCE_DENY": 800,
    "UNIT_ALLOW": 500,
    "DEFAULT_DENY": 0,
}


def canonical_rule_priority(rule: AclRule, priority_table: dict[str, int] | None = None) -> int:
    """Resolve effective numeric priority using explicit policy table over raw input order."""
    table = priority_table if priority_table is not None else KIND_PRIORITY_FLOOR
    return int(table.get(rule.rule_kind, rule.priority))


def _matches_wildcard(rule_value: str, target_value: str) -> bool:
    return rule_value == "*" or rule_value == target_value


def rule_matches_chunk(operator: OperatorProfile, chunk: SopChunk, rule: AclRule) -> bool:
    """Determine whether an ACL rule triggers for the given operator and SOP chunk."""
    if not _matches_wildcard(rule.role, operator.role):
        return False
    if not _matches_wildcard(rule.workshop_unit, chunk.workshop_unit):
        return False
    if not _matches_wildcard(rule.ex_zone, chunk.ex_zone):
        return False

    if rule.rule_kind == "TEMP_SUSPEND_DENY":
        return operator.temporary_suspended

    if rule.rule_kind == "EX_ZONE_DENY":
        if rule.required_cert is None:
            return True
        return rule.required_cert not in operator.certifications

    if rule.rule_kind == "CLEARANCE_DENY":
        required_level = max(rule.min_clearance, chunk.min_clearance)
        return operator.clearance_level < required_level

    if rule.rule_kind == "UNIT_ALLOW":
        if chunk.workshop_unit not in operator.authorized_units:
            return False
        required_level = max(rule.min_clearance, chunk.min_clearance)
        if operator.clearance_level < required_level:
            return False
        if rule.required_cert and rule.required_cert not in operator.certifications:
            return False
        return True

    return rule.effect == "DENY"


def evaluate_chunk_clearance(
    operator: OperatorProfile,
    chunk: SopChunk,
    rules: list[AclRule],
    priority_table: dict[str, int] | None = None,
) -> ClearanceDecision:
    """Arbitrate all matching ACL rules deterministically regardless of input rule order."""
    matched: list[tuple[int, int, str, AclRule]] = []
    for rule in rules:
        if not rule_matches_chunk(operator, chunk, rule):
            continue
        eff_priority = canonical_rule_priority(rule, priority_table)
        # DENY takes precedence over ALLOW at equal priority (0 before 1).
        effect_rank = 0 if rule.effect == "DENY" else 1
        matched.append((-eff_priority, effect_rank, rule.rule_id, rule))

    if not matched:
        return ClearanceDecision(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            rev_id=chunk.rev_id,
            workshop_unit=chunk.workshop_unit,
            ex_zone=chunk.ex_zone,
            allowed=False,
            matched_rule_id="IMPLICIT-DEFAULT-DENY",
            matched_rule_kind="DEFAULT_DENY",
            priority=0,
            reason_code="DENY_NO_WHITELIST_MATCH",
            conflicting_rule_ids=(),
        )

    matched.sort(key=lambda item: (item[0], item[1], item[2]))
    winner = matched[0][3]
    winner_priority = -matched[0][0]
    conflicting = tuple(
        item[3].rule_id for item in matched[1:] if item[3].effect != winner.effect
    )
    return ClearanceDecision(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        rev_id=chunk.rev_id,
        workshop_unit=chunk.workshop_unit,
        ex_zone=chunk.ex_zone,
        allowed=(winner.effect == "ALLOW"),
        matched_rule_id=winner.rule_id,
        matched_rule_kind=winner.rule_kind,
        priority=winner_priority,
        reason_code=winner.reason_code,
        conflicting_rule_ids=conflicting,
    )


def filter_authorized_chunks(
    operator: OperatorProfile,
    chunks: list[SopChunk],
    rules: list[AclRule],
    priority_table: dict[str, int] | None = None,
) -> GatekeeperFilterResult:
    """Prune unauthorized workshop chunks strictly before retrieval scoring."""
    authorized: list[SopChunk] = []
    allowed_decisions: list[ClearanceDecision] = []
    denied_decisions: list[ClearanceDecision] = []

    for chunk in chunks:
        decision = evaluate_chunk_clearance(operator, chunk, rules, priority_table)
        if decision.allowed:
            authorized.append(chunk)
            allowed_decisions.append(decision)
        else:
            denied_decisions.append(decision)

    primary_deny: str | None = None
    if denied_decisions:
        highest_deny = max(denied_decisions, key=lambda d: (d.priority, d.reason_code))
        primary_deny = highest_deny.reason_code

    return GatekeeperFilterResult(
        operator_id=operator.operator_id,
        operator_role=operator.role,
        authorized_chunks=tuple(authorized),
        denied_decisions=tuple(denied_decisions),
        allowed_decisions=tuple(allowed_decisions),
        primary_deny_reason=primary_deny,
    )
