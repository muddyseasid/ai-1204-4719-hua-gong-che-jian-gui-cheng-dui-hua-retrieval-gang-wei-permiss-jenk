"""Unit tests for the clause_ledger (M8): atomic body-anchored sentences and overlap dedup."""

from __future__ import annotations

import unittest

from sop_rag_sentinel.clause_ledger import (
    CLAUSE_KIND_EMERGENCY,
    CLAUSE_KIND_EX_SAFETY,
    CLAUSE_KIND_INTERLOCK,
    ClauseLedgerService,
    locate_clause_in_body,
)
from sop_rag_sentinel.manual_splitter import ManualSplitterService, SopDocument, SplitPolicy


def _doc(body: str, rev_id: str = "SOP-NIT-R305@v1") -> SopDocument:
    return SopDocument(
        doc_id="SOP-NIT-R305",
        rev_id=rev_id,
        title="硝化釜 R-305 规程",
        workshop_unit="nitration_ex_zone_1",
        ex_zone="zone_1",
        min_clearance=3,
        effective_from="2026-01-01T00:00:00Z",
        effective_to=None,
        status="ACTIVE",
        lock_version=1,
        body=body,
    )


FULL_BODY = (
    "【防爆要求】本工段属于 1 区爆炸性气体环境（Ex d IIB T4），进入须持防爆一区特种作业证，"
    "严禁携带非防爆通信工具。\n"
    "步骤1：检查混酸高位槽 V-302 中 H₂SO₄ 与 HNO₃ 质量配比（70%：30%）。\n"
    "步骤2：通过计量泵 P-305A 匀速滴加混酸，釜温严格控制在 38.0℃±1.0℃。\n"
    "【联锁条件】当 TIC-305 ≥44.0℃ 或搅拌 M-305 停转超过 3 秒时，SIS-305 立即联锁关闭 XV-305，"
    "并延时 2 秒开启底阀 XV-305D 将物料紧急排入事故稀释槽 V-399。\n"
    "【应急处置】发生冒黄烟（NOₓ 逸散）时，立即启动水幕隔离阀 XV-310 并佩戴正压式空气呼吸器"
    "撤至上风向集合点。"
)


class TestClauseLedger(unittest.TestCase):
    def test_every_clause_offset_roundtrips_against_original_body(self) -> None:
        doc = _doc(FULL_BODY)
        chunks = ManualSplitterService().split_document(doc).chunks
        report = ClauseLedgerService().build_for_document(doc, chunks)

        self.assertTrue(report.offset_verified)
        self.assertGreater(report.clause_count, 4)
        for clause in report.clauses:
            self.assertEqual(doc.body[clause.char_start : clause.char_end], clause.text)

    def test_safety_clause_classification_covers_three_families(self) -> None:
        doc = _doc(FULL_BODY)
        chunks = ManualSplitterService().split_document(doc).chunks
        report = ClauseLedgerService().build_for_document(doc, chunks)
        kinds = {c.clause_kind for c in report.clauses}
        self.assertIn(CLAUSE_KIND_INTERLOCK, kinds)
        self.assertIn(CLAUSE_KIND_EX_SAFETY, kinds)
        self.assertIn(CLAUSE_KIND_EMERGENCY, kinds)

        ex_clauses = [c for c in report.clauses if c.clause_kind == CLAUSE_KIND_EX_SAFETY]
        self.assertTrue(all("防爆" in c.text for c in ex_clauses))
        step_clauses = [c for c in report.clauses if c.clause_kind == "operation_step"]
        self.assertTrue(step_clauses)
        self.assertTrue(all(c.text.startswith("步骤") for c in step_clauses))

    def test_overlapping_chunks_merge_into_single_sentence_entries(self) -> None:
        doc = _doc(FULL_BODY)
        splitter = ManualSplitterService(SplitPolicy(max_chars=64, overlap_chars=24))
        chunks = splitter.split_document(doc).chunks
        self.assertGreater(len(chunks), 4)

        report = ClauseLedgerService().build_for_document(doc, chunks)
        # No duplicate clause text despite overlapping source chunks.
        texts = [c.text for c in report.clauses]
        self.assertEqual(len(texts), len(set(texts)))
        # No overlapping spans inside the ledger itself.
        spans = sorted((c.char_start, c.char_end) for c in report.clauses)
        for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
            self.assertLessEqual(e1, s2, f"ledger spans overlap: {s1}:{e1} vs {s2}:{e2}")
        # Overlap provenance is preserved.
        self.assertTrue(any(len(c.source_chunk_ids) >= 2 for c in report.clauses))

    def test_locate_clause_in_body_returns_absolute_offsets(self) -> None:
        doc = _doc(FULL_BODY)
        target = "SIS-305 立即联锁关闭 XV-305"
        located = locate_clause_in_body(doc.body, target)
        self.assertIsNotNone(located)
        start, end = located
        self.assertEqual(doc.body[start:end], target)
        self.assertIsNone(locate_clause_in_body(doc.body, "不存在的规程句子XYZ"))

    def test_protected_chemical_tokens_remain_intact_in_clauses(self) -> None:
        doc = _doc(FULL_BODY)
        chunks = ManualSplitterService().split_document(doc).chunks
        report = ClauseLedgerService().build_for_document(doc, chunks)
        joined = " ".join(c.text for c in report.clauses)
        for token in ("H₂SO₄", "HNO₃", "NOₓ", "44.0℃", "38.0℃"):
            self.assertIn(token, joined)

    def test_empty_and_whitespace_bodies_produce_empty_ledger(self) -> None:
        doc = _doc("  \n  ")
        chunks = ManualSplitterService().split_document(doc).chunks
        report = ClauseLedgerService().build_for_document(doc, chunks)
        self.assertEqual(report.clause_count, 0)
        self.assertTrue(report.offset_verified)


if __name__ == "__main__":
    unittest.main()
