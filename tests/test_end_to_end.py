"""End-to-end tests: CLI, HTTP dispatch, dirty data degradation, cross-module propagation, and anti-naive proofs."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from sop_rag_sentinel.cli import main as cli_main
from sop_rag_sentinel.cli import open_service, run_degraded_scenario, run_demo_scenario
from sop_rag_sentinel.core.sop_ledger import load_policy_config
from sop_rag_sentinel.dense_lex_merge import DenseLexMergeService, RetrievalConfig
from sop_rag_sentinel.safety_transcript import ShiftQueryRequest
from sop_rag_sentinel.server import dispatch_request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_ROOT / "sample_data"
CONFIG_PATH = PROJECT_ROOT / "configs" / "sop_policy.json"


class TestEndToEnd(unittest.TestCase):
    def test_cross_module_version_and_role_propagation_via_sqlite_wal(self) -> None:
        """TRAP-54 & TRAP-19: superseding SOP and suspending role propagate via SQLite WAL and invalidate cache."""
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "e2e.sqlite3"
            service = open_service(db_path, CONFIG_PATH)
            self.assertEqual(service.ledger.journal_mode(), "wal")

            baseline = json.loads((SAMPLE_DIR / "workshop_sop_baseline.json").read_text(encoding="utf-8"))
            notices = json.loads((SAMPLE_DIR / "sop_revision_notices.json").read_text(encoding="utf-8"))
            service.ledger.seed_from_baseline(baseline)

            req = ShiftQueryRequest(
                session_id="E2E-PROP",
                operator_id="OP-204",
                query="这台釜超温触发联锁时，紧急切断阀怎么动作？",
                query_time="2026-11-26T09:15:00Z",
                history=({"role": "operator", "text": "巡检氯化反应釜 R-201，温度偏高。"},),
            )
            r1 = service.ask_shift_question(req)
            self.assertFalse(r1.cache_hit)
            self.assertIn("SOP-CL2-R201@v1", r1.cited_rev_ids)
            self.assertIn("72.0℃", r1.answer_text)

            r2 = service.ask_shift_question(req)
            self.assertTrue(r2.cache_hit)

            # Supersede v1 -> v2 (65.0℃) and confirm immediate cache invalidation + recomputation.
            n0 = notices["superseding_notices"][0]
            receipt = service.pruner.supersede_revision(
                old_rev_id=n0["superseded_rev_id"],
                expected_lock_version=int(n0["expected_lock_version"]),
                reason=n0["supersede_reason"],
                new_revision=n0["new_revision"],
            )
            self.assertGreaterEqual(receipt.invalidated_cache_entries, 1)

            r3 = service.ask_shift_question(req)
            self.assertFalse(r3.cache_hit)
            self.assertIn("SOP-CL2-R201@v2", r3.cited_rev_ids)
            self.assertNotIn("SOP-CL2-R201@v1", r3.cited_rev_ids)
            self.assertIn("65.0℃", r3.answer_text)

            # Suspend OP-204 via role_gatekeeper -> cache invalidated -> next query DENIED_BY_ACL.
            role_upd = service.gatekeeper.update_operator_clearance(
                operator_id="OP-204",
                expected_lock_version=1,
                temporary_suspended=True,
            )
            self.assertGreaterEqual(role_upd["invalidated_cache_entries"], 1)

            r4 = service.ask_shift_question(req)
            self.assertFalse(r4.cache_hit)
            self.assertEqual(r4.verdict, "DENIED_BY_ACL")
            self.assertEqual(r4.reason_code, "DENY_OPERATOR_TEMP_SUSPENDED")
            self.assertTrue(service.verify_audit_chain().intact)

    def test_http_dispatch_all_routes_and_conflict_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "http.sqlite3"
            service = open_service(db_path, CONFIG_PATH)
            baseline = json.loads((SAMPLE_DIR / "workshop_sop_baseline.json").read_text(encoding="utf-8"))
            notices = json.loads((SAMPLE_DIR / "sop_revision_notices.json").read_text(encoding="utf-8"))
            service.ledger.seed_from_baseline(baseline)

            code, health = dispatch_request(service, "GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["journal_mode"], "wal")

            code, routes = dispatch_request(service, "GET", "/routes")
            self.assertEqual(code, 200)
            self.assertGreaterEqual(len(routes["routes"]), 6)

            code, ask_resp = dispatch_request(
                service,
                "POST",
                "/api/ask",
                {
                    "session_id": "HTTP-01",
                    "operator_id": "OP-101",
                    "query": "硝化釜 R-305 联锁温度是多少？",
                    "query_time": "2026-11-20T10:00:00Z",
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(ask_resp["verdict"], "GROUNDED_ANSWER")

            n0 = notices["superseding_notices"][0]
            code, sup_ok = dispatch_request(
                service,
                "POST",
                "/api/supersede",
                {
                    "old_rev_id": n0["superseded_rev_id"],
                    "expected_lock_version": 1,
                    "reason": n0["supersede_reason"],
                    "new_revision": n0["new_revision"],
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(sup_ok["new_lock_version"], 2)

            # Stale optimistic lock returns HTTP 409 Conflict.
            code, sup_conflict = dispatch_request(
                service,
                "POST",
                "/api/supersede",
                {
                    "old_rev_id": n0["superseded_rev_id"],
                    "expected_lock_version": 1,
                    "reason": "stale retry",
                },
            )
            self.assertEqual(code, 409)
            self.assertEqual(sup_conflict["conflict_type"], "OPTIMISTIC_LOCK_CONFLICT")

            code, role_ok = dispatch_request(
                service,
                "POST",
                "/api/roles",
                {
                    "operator_id": "OP-204",
                    "expected_lock_version": 1,
                    "temporary_suspended": True,
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(role_ok["new_lock_version"], 2)

            code, revs = dispatch_request(service, "GET", "/api/revisions?doc_id=SOP-CL2-R201")
            self.assertEqual(code, 200)
            self.assertEqual(len(revs["tombstones"]), 1)

            code, trs = dispatch_request(service, "GET", "/api/transcripts?limit=10")
            self.assertEqual(code, 200)
            self.assertTrue(trs["chain_verification"]["intact"])

    def test_cli_demo_degraded_and_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            demo_out = run_demo_scenario(Path(tmp) / "demo.sqlite3", SAMPLE_DIR, CONFIG_PATH)
            self.assertEqual(demo_out["journal_mode"], "wal")
            self.assertTrue(demo_out["step_2_v1_cached"]["cache_hit"])
            self.assertFalse(demo_out["step_4_v2_recomputed"]["cache_hit"])
            self.assertIn("SOP-CL2-R201@v2", demo_out["step_4_v2_recomputed"]["cited_rev_ids"])

            deg_out = run_degraded_scenario(Path(tmp) / "deg.sqlite3", SAMPLE_DIR, CONFIG_PATH)
            by_id = {item["case_id"]: item for item in deg_out["results"]}
            self.assertEqual(by_id["DEG-EX-UNAUTH"]["verdict"], "DENIED_BY_ACL")
            self.assertEqual(by_id["DEG-TEMP-SUSPEND"]["verdict"], "DENIED_BY_ACL")
            self.assertEqual(by_id["DEG-HAZARD-OOD"]["verdict"], "REFUSED_UNGROUNDED_HAZARD")
            self.assertTrue(by_id["DEG-OVERLAP-WINDOW"]["blocked"])
            self.assertTrue(by_id["DEG-STALE-LOCK"]["rejected"])
            self.assertTrue(by_id["DEG-FULLWIDTH-CHEMICAL"]["offset_verified"])

            # Exercise CLI main() for ask / set-role / transcript.
            cli_db = str(Path(tmp) / "cli.sqlite3")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "--db",
                        cli_db,
                        "--config",
                        str(CONFIG_PATH),
                        "--sample-dir",
                        str(SAMPLE_DIR),
                        "ask",
                        "--operator",
                        "OP-101",
                        "--query",
                        "浓硫酸稀释槽 V-108 加料顺序是什么？",
                    ]
                )
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["verdict"], "GROUNDED_ANSWER")

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--db", cli_db, "transcript", "--verify-chain"])
            self.assertEqual(rc2, 0)
            tr_data = json.loads(buf2.getvalue())
            self.assertTrue(tr_data["chain_verification"]["intact"])

    def test_anti_naive_scale_invariance_counterexample(self) -> None:
        """TRAP-50 anti-naive check: naive weighted sum collapses under heterogeneous scaling while RRF holds."""
        cfg = load_policy_config(CONFIG_PATH)
        ranker = DenseLexMergeService.from_policy(cfg)
        lex = {"chunk_lexical_only": 1.35, "chunk_balanced": 1.10, "chunk_weak": 0.25}
        dense = {"chunk_lexical_only": 0.12, "chunk_balanced": 0.96, "chunk_weak": 0.30}

        naive_1x = ranker.fuse_naive_linear(lex, dense)
        naive_100x = ranker.fuse_naive_linear({k: v * 100.0 for k, v in lex.items()}, dense)
        self.assertNotEqual(naive_1x[0][0], naive_100x[0][0])

        rrf_1x = ranker.fuse_scores(lex, dense, RetrievalConfig(fusion_method="rrf"))
        rrf_100x = ranker.fuse_scores(
            {k: v * 100.0 for k, v in lex.items()},
            dense,
            RetrievalConfig(fusion_method="rrf"),
        )
        self.assertEqual([r[0] for r in rrf_1x], [r[0] for r in rrf_100x])


if __name__ == "__main__":
    unittest.main()
