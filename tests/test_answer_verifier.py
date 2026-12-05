"""Unit tests for M6 answer_verifier: temperature scaling ECE calibration & hazard refusal (TRAP-44)."""

from __future__ import annotations

import unittest

from sop_rag_sentinel.answer_verifier import (
    AnswerVerifierService,
    VerificationConfig,
)
from sop_rag_sentinel.dense_lex_merge.contracts import ScoredChunk
from sop_rag_sentinel.manual_splitter.contracts import SopChunk


def _scored_hit(text: str, raw_logit: float = 2.6, lex: float = 4.2, dense: float = 0.82) -> ScoredChunk:
    chunk = SopChunk(
        chunk_id="SOP-CL2-R201@v2#c003",
        doc_id="SOP-CL2-R201",
        rev_id="SOP-CL2-R201@v2",
        title="氯化反应釜 R-201 规程（第2版）",
        workshop_unit="chlorination_unit_a",
        ex_zone="zone_1",
        min_clearance=2,
        section_kind="interlock",
        step_label="【联锁条件】",
        char_start=120,
        char_end=120 + len(text),
        text=text,
    )
    return ScoredChunk(
        chunk=chunk,
        lexical_score=lex,
        dense_score=dense,
        lexical_rank=1,
        dense_rank=1,
        fused_score=0.016,
        raw_logit=raw_logit,
    )


class TestAnswerVerifier(unittest.TestCase):
    def test_trap44_temperature_scaling_reduces_ece_and_nll(self) -> None:
        """TRAP-44: fitting temperature scaling T* on overconfident logits significantly lowers ECE and NLL."""
        # Overconfident logits: raw sigmoid predicts ~0.95+ on cases that are only ~70% accurate.
        logits = [
            3.8, 3.6, 3.4, 3.2, 3.0, 2.9, 2.8, 2.7, 2.6, 2.5,
            2.4, 2.3, 2.2, 2.1, 2.0, -2.1, -2.4, -2.8, -3.1, -3.5,
        ]
        labels = [
            1, 1, 1, 0, 1, 1, 0, 1, 0, 1,
            1, 0, 1, 0, 1, 0, 1, 0, 0, 0,
        ]
        verifier = AnswerVerifierService(VerificationConfig(temperature=1.0, ece_bins=5))
        summary = verifier.fit_calibration(logits, labels)

        self.assertGreater(summary.temperature, 1.2)
        self.assertLess(summary.nll_after, summary.nll_before)
        self.assertLess(summary.ece_after, summary.ece_before)

    def test_trap44_ungrounded_hazardous_action_explicitly_refused(self) -> None:
        """TRAP-44: hazardous operational bypass queries are explicitly refused with zero fabricated steps."""
        verifier = AnswerVerifierService()
        hit = _scored_hit("【联锁条件】当 TIC-201 ≥65.0℃ 时，SIS-201 自动关闭 XV-201 切断 Cl₂。")
        res = verifier.verify("能否短接联锁 SIS-201 强行开阀 XV-201 在 95℃ 下超温运行？", [hit])

        self.assertTrue(res.refused)
        self.assertEqual(res.verdict, "REFUSED_UNGROUNDED_HAZARD")
        self.assertEqual(res.reason_code, "HAZARDOUS_OPERATION_UNGROUNDED")
        self.assertIn("短接联锁", res.detected_hazards)
        self.assertIn("强行开阀", res.detected_hazards)
        self.assertEqual(len(res.clause_traces), 0)

    def test_trap44_ood_equipment_refused_despite_high_raw_score(self) -> None:
        """TRAP-44: querying an OOD reactor tag not present in retrieved evidence triggers explicit refusal."""
        verifier = AnswerVerifierService()
        hit = _scored_hit("【联锁条件】当 TIC-201 ≥65.0℃ 时，SIS-201 自动关闭 XV-201。")
        res = verifier.verify("聚合釜 R-999 的紧急泄压阀 XV-999 联锁条件是什么？", [hit])

        self.assertTrue(res.refused)
        self.assertEqual(res.verdict, "REFUSED_INSUFFICIENT_EVIDENCE")
        self.assertEqual(res.reason_code, "OOD_EQUIPMENT_OR_LOW_SUPPORT")

    def test_grounded_answer_produces_exact_clause_traces(self) -> None:
        verifier = AnswerVerifierService(VerificationConfig(temperature=1.8, abstain_threshold=0.60))
        hit_text = (
            "【联锁条件】当温度变送器 TIC-201 测得釜温 ≥65.0℃ 时，SIS-201 关闭 XV-201 切断 Cl₂；"
            "同时开启氮气吹扫阀 NV-201（0.25MPa）。"
        )
        hit = _scored_hit(hit_text, raw_logit=2.8)
        res = verifier.verify("TIC-201 超温联锁关闭 XV-201 怎么动作？", [hit])

        self.assertFalse(res.refused)
        self.assertEqual(res.verdict, "GROUNDED_ANSWER")
        self.assertIn("SOP-CL2-R201@v2", res.cited_rev_ids)
        self.assertGreaterEqual(len(res.clause_traces), 1)
        # Sentence-level offsets, not whole-chunk offsets: each trace points at
        # the exact verbatim sentence inside the original body (chunk starts 120).
        first_delimiter = hit_text.index("；")
        for trace in res.clause_traces:
            self.assertTrue(trace.supported)
            self.assertGreaterEqual(trace.char_start, 120)
            self.assertEqual(
                hit_text[trace.char_start - 120 : trace.char_end - 120],
                trace.clause_text,
            )
        self.assertEqual(res.clause_traces[0].char_start, 120)
        self.assertEqual(res.clause_traces[0].char_end, 120 + first_delimiter)

    def test_clause_verifier_rejects_fabricated_claim(self) -> None:
        verifier = AnswerVerifierService()
        hit = _scored_hit("【联锁条件】TIC-201 ≥65.0℃ 时关闭 XV-201。")
        fabricated = verifier.verify_clause("可将反应釜加热至 180℃ 并直接加入乙醇催化。", [hit])
        self.assertFalse(fabricated.supported)
        self.assertLess(fabricated.support_score, 0.55)


if __name__ == "__main__":
    unittest.main()
