"""Unit tests for M3 role_gatekeeper: order-independent ACL priority & optimistic lock (TRAP-19, TRAP-26)."""

from __future__ import annotations

import itertools
import tempfile
import unittest
from pathlib import Path

from sop_rag_sentinel.core.sop_ledger import OptimisticLockConflictError, SopLedger
from sop_rag_sentinel.manual_splitter.contracts import SopChunk
from sop_rag_sentinel.role_gatekeeper import (
    AclRule,
    OperatorProfile,
    RoleGatekeeperService,
)


def _chunk(chunk_id: str, unit: str, ex_zone: str, min_clearance: int) -> SopChunk:
    return SopChunk(
        chunk_id=chunk_id,
        doc_id=f"DOC-{unit}",
        rev_id=f"DOC-{unit}@v1",
        title=f"{unit} SOP",
        workshop_unit=unit,
        ex_zone=ex_zone,
        min_clearance=min_clearance,
        section_kind="interlock",
        step_label="【联锁条件】",
        char_start=0,
        char_end=12,
        text="SIS 联锁动作规程文本",
    )


def _standard_rules() -> list[AclRule]:
    return [
        AclRule("R-ALLOW", "UNIT_ALLOW", "ALLOW", 500, "process_operator", "chlorination_unit_a", "*", 2, "ex_zone_1", "ALLOW_UNIT_WHITELIST"),
        AclRule("R-CLEAR", "CLEARANCE_DENY", "DENY", 800, "*", "*", "*", 0, None, "DENY_CLEARANCE_INSUFFICIENT"),
        AclRule("R-EX1", "EX_ZONE_DENY", "DENY", 900, "*", "*", "zone_1", 0, "ex_zone_1", "DENY_EX_ZONE_NO_CERT"),
        AclRule("R-SUSP", "TEMP_SUSPEND_DENY", "DENY", 1000, "*", "*", "*", 0, None, "DENY_OPERATOR_TEMP_SUSPENDED"),
    ]


class TestRoleGatekeeper(unittest.TestCase):
    def test_trap19_rule_order_invariance_under_all_permutations(self) -> None:
        """TRAP-19: simultaneous whitelist + Ex-zone deny + temporary suspension gives identical result for every rule permutation."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = SopLedger(Path(tmp) / "acl.sqlite3")
            gate = RoleGatekeeperService(ledger)
            suspended_op = OperatorProfile(
                operator_id="OP-412",
                name="赵志强",
                role="process_operator",
                clearance_level=3,
                authorized_units=("chlorination_unit_a",),
                certifications=("ex_zone_1",),
                temporary_suspended=True,
            )
            cl2_chunk = _chunk("c1", "chlorination_unit_a", "zone_1", 2)
            rules = _standard_rules()

            verdicts = set()
            for perm in itertools.permutations(rules):
                decision = gate.evaluate_single(suspended_op, cl2_chunk, list(perm))
                verdicts.add((decision.allowed, decision.matched_rule_id, decision.reason_code, decision.priority))
                self.assertIn("R-ALLOW", decision.conflicting_rule_ids)

            self.assertEqual(len(verdicts), 1)
            only = next(iter(verdicts))
            self.assertEqual(only, (False, "R-SUSP", "DENY_OPERATOR_TEMP_SUSPENDED", 1000))

    def test_trap19_ex_zone_deny_overrides_whitelist_regardless_of_order(self) -> None:
        """TRAP-19: missing Ex zone_1 cert triggers EX_ZONE_DENY (900) over UNIT_ALLOW (500)."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = SopLedger(Path(tmp) / "acl.sqlite3")
            gate = RoleGatekeeperService(ledger)
            no_cert_op = OperatorProfile(
                operator_id="OP-309",
                name="林晓峰",
                role="process_operator",
                clearance_level=3,
                authorized_units=("chlorination_unit_a",),
                certifications=(),
                temporary_suspended=False,
            )
            cl2_chunk = _chunk("c1", "chlorination_unit_a", "zone_1", 2)
            rules = _standard_rules()
            dec_forward = gate.evaluate_single(no_cert_op, cl2_chunk, rules)
            dec_reverse = gate.evaluate_single(no_cert_op, cl2_chunk, list(reversed(rules)))
            self.assertEqual(dec_forward, dec_reverse)
            self.assertFalse(dec_forward.allowed)
            self.assertEqual(dec_forward.reason_code, "DENY_EX_ZONE_NO_CERT")

    def test_pre_retrieval_chunk_pruning_separates_authorized_and_denied(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = SopLedger(Path(tmp) / "acl.sqlite3")
            ledger.upsert_operator(
                {
                    "operator_id": "OP-204",
                    "name": "周明华",
                    "role": "process_operator",
                    "clearance_level": 2,
                    "authorized_units": ["chlorination_unit_a"],
                    "certifications": ["ex_zone_1"],
                    "temporary_suspended": False,
                }
            )
            for r in _standard_rules():
                ledger.upsert_acl_rule(
                    {
                        "rule_id": r.rule_id,
                        "rule_kind": r.rule_kind,
                        "effect": r.effect,
                        "priority": r.priority,
                        "role": r.role,
                        "workshop_unit": r.workshop_unit,
                        "ex_zone": r.ex_zone,
                        "min_clearance": r.min_clearance,
                        "required_cert": r.required_cert,
                        "reason_code": r.reason_code,
                    }
                )
            gate = RoleGatekeeperService(ledger)
            chunks = [
                _chunk("c-cl2", "chlorination_unit_a", "zone_1", 2),
                _chunk("c-nit", "nitration_ex_zone_1", "zone_1", 3),
            ]
            filtered = gate.filter_chunks_for_operator("OP-204", chunks)
            self.assertEqual([c.chunk_id for c in filtered.authorized_chunks], ["c-cl2"])
            self.assertEqual([d.chunk_id for d in filtered.denied_decisions], ["c-nit"])
            self.assertEqual(filtered.denied_decisions[0].reason_code, "DENY_CLEARANCE_INSUFFICIENT")

    def test_default_deny_when_no_whitelist_matches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = SopLedger(Path(tmp) / "acl.sqlite3")
            gate = RoleGatekeeperService(ledger)
            contractor = OperatorProfile(
                operator_id="OP-900",
                name="外协人员",
                role="contractor",
                clearance_level=1,
                authorized_units=(),
                certifications=(),
                temporary_suspended=False,
            )
            safe_chunk = _chunk("c-safe", "acid_prep_unit_b", "safe_zone", 1)
            decision = gate.evaluate_single(contractor, safe_chunk, _standard_rules())
            self.assertFalse(decision.allowed)
            self.assertEqual(decision.reason_code, "DENY_NO_WHITELIST_MATCH")

    def test_trap26_operator_clearance_update_rejects_stale_lock_version(self) -> None:
        """TRAP-26: optimistic lock prevents stale overwrite on operator clearance table."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = SopLedger(Path(tmp) / "acl.sqlite3")
            ledger.upsert_operator(
                {
                    "operator_id": "OP-204",
                    "name": "周明华",
                    "role": "process_operator",
                    "clearance_level": 2,
                    "authorized_units": ["chlorination_unit_a"],
                    "certifications": ["ex_zone_1"],
                    "temporary_suspended": False,
                    "lock_version": 1,
                }
            )
            gate = RoleGatekeeperService(ledger)
            digest_before = gate.operator_context_digest("OP-204")
            updated = gate.update_operator_clearance(
                operator_id="OP-204",
                expected_lock_version=1,
                temporary_suspended=True,
            )
            self.assertEqual(updated["new_lock_version"], 2)
            self.assertNotEqual(digest_before, gate.operator_context_digest("OP-204"))

            with self.assertRaises(OptimisticLockConflictError) as ctx:
                gate.update_operator_clearance(
                    operator_id="OP-204",
                    expected_lock_version=1,
                    temporary_suspended=False,
                )
            self.assertEqual(ctx.exception.expected_version, 1)
            self.assertEqual(ctx.exception.actual_version, 2)


if __name__ == "__main__":
    unittest.main()
