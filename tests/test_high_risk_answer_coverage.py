"""Acceptance tests for the high-risk inquiry answer-coverage / citation fixes.

Covers the four field-reported defects end to end through the Q&A entry
(``SafetyTranscriptService.ask_shift_question`` / HTTP ``/api/ask``):

1. high-risk interlock/smoke inquiries must cover every disposition-changing
   clause of the cited procedure — interlock action + explosion-proof ban +
   emergency/evacuation — instead of only the top-2 chunks' first 2 sentences;
2. emergency content keeps an emergency-first reading focus inside an explicit
   reading budget, with routine steps explicitly truncated rather than dropped;
3. every citation offset must read back verbatim to that exact sentence in the
   original SOP body (never a whole-chunk span);
4. overlapping chunks must never duplicate a sentence or shift its offset.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sop_rag_sentinel.cli import open_service
from sop_rag_sentinel.clause_ledger import ClauseLedgerService
from sop_rag_sentinel.manual_splitter import ManualSplitterService, SopDocument, SplitPolicy
from sop_rag_sentinel.safety_transcript import ShiftQueryRequest
from sop_rag_sentinel.server import dispatch_request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_ROOT / "sample_data"
CONFIG_PATH = PROJECT_ROOT / "configs" / "sop_policy.json"

NIT_REV = "SOP-NIT-R305@v1"
CL2_REV = "SOP-CL2-R201@v1"


class HighRiskAnswerCoverageAcceptance(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.service = open_service(self.tmp / "accept.sqlite3", CONFIG_PATH)
        baseline = json.loads((SAMPLE_DIR / "workshop_sop_baseline.json").read_text(encoding="utf-8"))
        self.baseline = baseline
        self.service.ledger.seed_from_baseline(baseline)
        self.bodies = {r["rev_id"]: r["body"] for r in self.service.ledger.list_revisions()}

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _ask(self, query: str, operator: str = "OP-101", history: tuple = ()):
        req = ShiftQueryRequest(
            session_id="ACC-001",
            operator_id=operator,
            query=query,
            query_time="2026-11-26T10:00:00Z",
            history=history,
        )
        return self.service.ask_shift_question(req)

    def test_nitration_smoke_query_covers_interlock_exproof_and_evacuation(self) -> None:
        """The reported defect: ex-proof ban and evacuation must not be truncated away."""
        resp = self._ask("现场在冒烟，硝化釜联锁怎么动作？撤离有什么要求？")

        self.assertEqual(resp.verdict, "GROUNDED_ANSWER")
        self.assertTrue(resp.high_risk_query)
        self.assertEqual(resp.cited_rev_ids, (NIT_REV,))

        kinds = {t["clause_kind"] for t in resp.clause_traces if t["mandatory_safety"]}
        self.assertSetEqual(kinds, {"interlock", "ex_safety", "emergency"})

        joined = " ".join(t["clause_text"] for t in resp.clause_traces)
        # Interlock action survives.
        self.assertIn("XV-305", joined)
        self.assertIn("44.0℃", joined)
        # The previously-truncated explosion-proof ban is present.
        self.assertIn("防爆一区特种作业证", joined)
        self.assertIn("严禁携带非防爆通信工具", joined)
        # The previously-truncated evacuation requirement is present.
        self.assertIn("正压式空气呼吸器", joined)
        self.assertIn("上风向集合点", joined)

    def test_every_citation_reads_back_to_that_exact_sentence(self) -> None:
        """body[char_start:char_end] must equal the cited clause verbatim, per trace."""
        resp = self._ask("硝化釜 R-305 联锁触发温度是多少，搅拌停转后排入哪个槽？")
        self.assertEqual(resp.verdict, "GROUNDED_ANSWER")
        self.assertGreater(len(resp.clause_traces), 0)
        for trace in resp.clause_traces:
            with self.subTest(trace=trace["clause_text"][:20]):
                body = self.bodies[trace["rev_id"]]
                self.assertEqual(
                    body[trace["char_start"] : trace["char_end"]],
                    trace["clause_text"],
                )
                # A citation never spans the whole chunk; it is sentence-scoped.
                self.assertLess(trace["char_end"] - trace["char_start"], 220)

    def test_citation_offsets_are_sentence_scoped_not_chunk_scoped(self) -> None:
        """Regression for '引用按整段标注，回读对不上具体那一句'."""
        resp = self._ask("氯化反应釜 R-201 超温联锁时紧急切断阀怎么动作？")
        self.assertEqual(resp.verdict, "GROUNDED_ANSWER")
        body = self.bodies[CL2_REV]
        interlock_traces = [t for t in resp.clause_traces if t["clause_kind"] == "interlock"]
        self.assertTrue(interlock_traces)
        for trace in interlock_traces:
            # The trace must point at the interlock sentence itself, ending at
            # its own sentence-final punctuation — not at the chunk boundary.
            slice_text = body[trace["char_start"] : trace["char_end"]]
            self.assertEqual(slice_text, trace["clause_text"])
            self.assertIn("SIS-201", slice_text)
            self.assertNotIn("【应急处置】", slice_text)

    def test_emergency_first_reading_budget_keeps_actionable_focus(self) -> None:
        """All mandatory safety clauses fit the emergency window; routine steps are bounded."""
        resp = self._ask("现场在冒烟，硝化釜联锁怎么动作？撤离有什么要求？")
        emergency_text = json.dumps([dict(s) for s in resp.emergency_sections], ensure_ascii=False)
        self.assertIn("XV-305", emergency_text)
        self.assertIn("集合点", emergency_text)
        self.assertIn("防爆", emergency_text)

        # Emergency sections never include routine operation steps.
        for sec in resp.emergency_sections:
            self.assertIn(sec["clause_kind"], {"interlock", "emergency", "ex_safety"})

        # The rendered emergency region stays within a readable window: at most
        # the configured budget plus a bounded per-citation overhead.
        emergency_region = resp.answer_text.split("【常规操作条款")[0]
        self.assertLessEqual(len(emergency_region), 420 + 240)
        # Routine content, when truncated, is announced with an explicit count.
        if resp.truncated_routine_count:
            self.assertIn(str(resp.truncated_routine_count), resp.answer_text)
            self.assertIn("超出紧急阅读上限", resp.answer_text)

    def test_overlapping_chunks_never_duplicate_or_drift_a_sentence(self) -> None:
        """Overlap split must merge onto one body-anchored clause per sentence."""
        body = (
            "【防爆要求】本工段属于 1 区爆炸性气体环境，进入须持防爆一区特种作业证，"
            "严禁携带非防爆通信工具，严禁单人夜间混酸作业。\n"
            "【联锁条件】当 TIC-305 ≥44.0℃ 或搅拌 M-305 停转超过 3 秒时，"
            "SIS-305 立即联锁关闭混酸切断阀 XV-305。\n"
            "【应急处置】发生冒黄烟（NOₓ 逸散）时，立即启动水幕隔离阀 XV-310 "
            "并佩戴正压式空气呼吸器撤至上风向集合点。"
        )
        doc = SopDocument(
            doc_id="D-OVL", rev_id="D-OVL@v1", title="重叠分块规程",
            workshop_unit="nitration_ex_zone_1", ex_zone="zone_1", min_clearance=3,
            effective_from="2026-01-01T00:00:00Z", effective_to=None,
            status="ACTIVE", lock_version=1, body=body,
        )
        # Small chunks with large overlap force the same sentences into 2+ chunks.
        chunks = ManualSplitterService(SplitPolicy(max_chars=56, overlap_chars=24)).split_document(doc).chunks
        self.assertGreater(len(chunks), 3)
        self.assertTrue(any(chunks[i].char_end > chunks[i + 1].char_start for i in range(len(chunks) - 1)))

        report = ClauseLedgerService().build_for_document(doc, chunks)
        self.assertTrue(report.offset_verified)
        texts = [c.text for c in report.clauses]
        self.assertEqual(len(texts), len(set(texts)), "overlap produced a duplicated sentence")
        # Every clause is an exact verbatim body slice.
        for clause in report.clauses:
            self.assertEqual(body[clause.char_start : clause.char_end], clause.text)
        # Multi-chunk provenance is retained on the merged ledger entry.
        self.assertTrue(any(len(c.source_chunk_ids) >= 2 for c in report.clauses))

    def test_high_risk_query_via_http_qa_entry(self) -> None:
        """Acceptance through the Q&A HTTP entry: /api/ask carries the same guarantees."""
        code, payload = dispatch_request(
            self.service,
            "POST",
            "/api/ask",
            {
                "session_id": "HTTP-HR-01",
                "operator_id": "OP-101",
                "query": "硝化釜 R-305 现场冒烟，联锁动作和撤离要求是什么？",
                "query_time": "2026-11-26T10:05:00Z",
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(payload["verdict"], "GROUNDED_ANSWER")
        self.assertTrue(payload["high_risk_query"])
        kinds = {t["clause_kind"] for t in payload["clause_traces"] if t["mandatory_safety"]}
        self.assertSetEqual(kinds, {"interlock", "ex_safety", "emergency"})
        body = self.bodies[NIT_REV]
        for trace in payload["clause_traces"]:
            self.assertEqual(body[trace["char_start"] : trace["char_end"]], trace["clause_text"])

    def test_routine_query_is_not_forced_into_safety_expansion(self) -> None:
        """Non-high-risk questions keep normal retrieval semantics without fake mandatory flags."""
        resp = self._ask("浓硫酸稀释槽 V-108 加料顺序是什么？")
        self.assertEqual(resp.verdict, "GROUNDED_ANSWER")
        self.assertFalse(resp.high_risk_query)
        self.assertFalse(any(t["mandatory_safety"] for t in resp.clause_traces))
        joined = " ".join(t["clause_text"] for t in resp.clause_traces)
        self.assertIn("去离子水", joined)

    def test_cached_replay_preserves_structured_sections_and_traces(self) -> None:
        """The second (cache-hit) answer must be byte-identical in its citation structure."""
        req = ShiftQueryRequest(
            session_id="ACC-CACHE", operator_id="OP-101",
            query="硝化釜 R-305 联锁温度是多少？",
            query_time="2026-11-26T10:10:00Z",
        )
        first = self.service.ask_shift_question(req)
        second = self.service.ask_shift_question(req)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(
            [t["char_start"] for t in first.clause_traces],
            [t["char_start"] for t in second.clause_traces],
        )
        self.assertEqual(len(second.emergency_sections), len(first.emergency_sections))

    def test_incomplete_safety_family_refuses_rather_than_omits(self) -> None:
        """When an anchor SOP lacks an emergency/evacuation clause family, refuse explicitly."""
        from sop_rag_sentinel.answer_verifier import AnswerVerifierService, VerificationConfig
        from sop_rag_sentinel.dense_lex_merge.contracts import ScoredChunk
        from sop_rag_sentinel.manual_splitter.contracts import SopChunk, SopDocument

        body = (
            "【防爆要求】进入须持防爆一区特种作业证，严禁携带非防爆通信工具。\n"
            "【联锁条件】当 TIC-305 ≥44.0℃ 时，SIS-305 立即联锁关闭 XV-305。"
        )
        doc = SopDocument(
            doc_id="SOP-PARTIAL", rev_id="SOP-PARTIAL@v1", title="缺应急条款规程",
            workshop_unit="nitration_ex_zone_1", ex_zone="zone_1", min_clearance=3,
            effective_from="2026-01-01T00:00:00Z", effective_to=None,
            status="ACTIVE", lock_version=1, body=body,
        )
        chunks = self.service.splitter.split_document(doc).chunks
        hits = [
            ScoredChunk(chunk=c, lexical_score=4.0, dense_score=0.8, lexical_rank=1,
                        dense_rank=1, fused_score=0.02, raw_logit=2.8)
            for c in chunks
        ]
        verifier = AnswerVerifierService(VerificationConfig(abstain_threshold=0.5))
        result = verifier.verify(
            "TIC-305 超温冒烟时联锁动作和撤离要求是什么？", hits,
            documents=[doc], corpus_chunks=chunks,
        )
        self.assertTrue(result.refused)
        self.assertEqual(result.reason_code, "SAFETY_CLAUSE_COVERAGE_INCOMPLETE")


if __name__ == "__main__":
    unittest.main()
