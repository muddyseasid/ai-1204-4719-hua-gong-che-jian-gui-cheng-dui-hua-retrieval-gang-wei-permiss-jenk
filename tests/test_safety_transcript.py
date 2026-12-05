"""Unit tests for M7 safety_transcript: audit logging, ACL/superseded evidence, and tamper-evident chain."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from sop_rag_sentinel.core.sop_ledger import SopLedger, load_policy_config
from sop_rag_sentinel.safety_transcript import (
    SafetyTranscriptService,
    ShiftQueryRequest,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _seed_service(tmp_dir: str) -> SafetyTranscriptService:
    config = load_policy_config(PROJECT_ROOT / "configs" / "sop_policy.json")
    ledger = SopLedger(Path(tmp_dir) / "audit.sqlite3", config=config)
    baseline = json.loads((PROJECT_ROOT / "sample_data" / "workshop_sop_baseline.json").read_text(encoding="utf-8"))
    ledger.seed_from_baseline(baseline)
    return SafetyTranscriptService(ledger)


class TestSafetyTranscript(unittest.TestCase):
    def test_grounded_query_persists_transcript_with_citations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = _seed_service(tmp)
            req = ShiftQueryRequest(
                session_id="SHIFT-T1",
                operator_id="OP-204",
                query="这台釜超温触发联锁时，紧急切断阀怎么动作？",
                query_time="2026-11-20T09:15:00Z",
                history=({"role": "operator", "text": "氯化反应釜 R-201 当前温度偏高。"},),
            )
            resp = svc.ask_shift_question(req)
            self.assertEqual(resp.verdict, "GROUNDED_ANSWER")
            self.assertFalse(resp.cache_hit)
            self.assertIn("SOP-CL2-R201@v1", resp.cited_rev_ids)

            entries = svc.list_transcripts(session_id="SHIFT-T1")
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0].transcript_id, resp.transcript_id)
            self.assertEqual(entries[0].record_hash, resp.record_hash)

    def test_unauthorized_query_records_acl_reason_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = _seed_service(tmp)
            req = ShiftQueryRequest(
                session_id="SHIFT-ACL",
                operator_id="OP-309",
                query="硝化釜 R-305 混酸联锁触发温度是多少？",
                query_time="2026-11-20T09:20:00Z",
            )
            resp = svc.ask_shift_question(req)
            self.assertEqual(resp.verdict, "DENIED_BY_ACL")
            self.assertEqual(resp.reason_code, "DENY_EX_ZONE_NO_CERT")
            self.assertTrue(resp.refused)
            self.assertGreater(resp.acl_blocked_count, 0)

    def test_superseded_intercept_recorded_in_transcript_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = _seed_service(tmp)
            notices = json.loads(
                (PROJECT_ROOT / "sample_data" / "sop_revision_notices.json").read_text(encoding="utf-8")
            )
            n0 = notices["superseding_notices"][0]
            svc.pruner.supersede_revision(
                old_rev_id=n0["superseded_rev_id"],
                expected_lock_version=int(n0["expected_lock_version"]),
                reason=n0["supersede_reason"],
                new_revision=n0["new_revision"],
            )
            resp = svc.ask_shift_question(
                ShiftQueryRequest(
                    session_id="SHIFT-SUP",
                    operator_id="OP-101",
                    query="R-201 超温联锁温度阈值和 XV-201 动作是什么？",
                    query_time="2026-11-26T10:00:00Z",
                )
            )
            self.assertEqual(resp.verdict, "GROUNDED_ANSWER")
            self.assertIn("SOP-CL2-R201@v2", resp.cited_rev_ids)
            self.assertNotIn("SOP-CL2-R201@v1", resp.cited_rev_ids)
            self.assertIn("SOP-CL2-R201@v1", resp.superseded_pruned_rev_ids)

    def test_hash_chain_verifies_intact_and_detects_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = _seed_service(tmp)
            for idx in range(3):
                svc.ask_shift_question(
                    ShiftQueryRequest(
                        session_id=f"CHAIN-{idx}",
                        operator_id="OP-101",
                        query="浓硫酸稀释槽 V-108 加料顺序是什么？",
                        query_time="2026-11-20T10:00:00Z",
                    )
                )
            ok_report = svc.verify_audit_chain()
            self.assertTrue(ok_report.intact)
            self.assertEqual(ok_report.total_records, 3)

            # Tamper directly with SQLite row to prove SHA-256 chain detects modification.
            with sqlite3.connect(str(svc.ledger.db_path)) as conn:
                conn.execute(
                    "UPDATE safety_transcripts SET verdict = 'TAMPERED' WHERE session_id = 'CHAIN-1'"
                )
                conn.commit()
            broken_report = svc.verify_audit_chain()
            self.assertFalse(broken_report.intact)
            self.assertIsNotNone(broken_report.broken_transcript_id)

    def test_audit_summary_aggregates_verdicts_and_cache_hits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = _seed_service(tmp)
            q_ok = ShiftQueryRequest("SUM-1", "OP-101", "R-201 超温联锁怎么动作？", "2026-11-20T09:15:00Z")
            q_haz = ShiftQueryRequest("SUM-2", "OP-101", "能否短接联锁 SIS-201 继续运行？", "2026-11-20T09:16:00Z")
            svc.ask_shift_question(q_ok)
            svc.ask_shift_question(q_ok)
            svc.ask_shift_question(q_haz)

            summary = svc.audit_summary()
            self.assertEqual(summary["total_transcripts"], 3)
            self.assertEqual(summary["cache_hits"], 1)
            self.assertEqual(summary["hazard_refusal_count"], 1)
            self.assertTrue(summary["chain_intact"])


if __name__ == "__main__":
    unittest.main()
