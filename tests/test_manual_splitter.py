"""Unit tests for M1 manual_splitter: step/interlock splitting and exact Unicode offsets (TRAP-45)."""

from __future__ import annotations

import unittest

from sop_rag_sentinel.manual_splitter import (
    ManualSplitterService,
    SopDocument,
    SplitPolicy,
)


def _sample_doc(body: str, rev_id: str = "SOP-CL2-R201@v1") -> SopDocument:
    return SopDocument(
        doc_id="SOP-CL2-R201",
        rev_id=rev_id,
        title="氯化反应釜 R-201 规程",
        workshop_unit="chlorination_unit_a",
        ex_zone="zone_1",
        min_clearance=2,
        effective_from="2026-01-01T00:00:00Z",
        effective_to=None,
        status="ACTIVE",
        lock_version=1,
        body=body,
    )


class TestManualSplitter(unittest.TestCase):
    def test_trap45_fullwidth_chemical_exact_offset_roundtrip(self) -> None:
        """TRAP-45: fullwidth punctuation, ℃, and chemical formulas preserve exact [start, end) slices."""
        raw = (
            "【适用设备】反应釜 R-201（容积 5.0m³；耐压 0.60MPa）：配 XV-201。\n"
            "步骤1：通入 N₂ 置换至露点≤-40.0℃，确认盐水温度 -5.0℃～2.0℃。\n"
            "【联锁条件】当 Cl₂＋C₂H₄ 反应温升≥65.0℃、或尾气 H₂S/SO₂≥20mg/Nm³ 时，"
            "SIS-201 在 1.5s 内关闭 XV-201，并注入 15% NaOH 与 H₂SO₄ 中和缓冲；严禁超压 0.42MPa。"
        )
        splitter = ManualSplitterService(SplitPolicy(max_chars=90, overlap_chars=18))
        report = splitter.split_document(_sample_doc(raw))

        self.assertTrue(report.offset_verified)
        self.assertGreaterEqual(report.chunk_count, 3)
        for chunk in report.chunks:
            self.assertEqual(raw[chunk.char_start : chunk.char_end], chunk.text)
            self.assertEqual(splitter.slice_evidence(raw, chunk.char_start, chunk.char_end), chunk.text)

    def test_protected_formulas_and_units_never_split_mid_token(self) -> None:
        """TRAP-45: splitting a long paragraph snaps outside H₂SO₄, 65.0℃, and R-201 boundaries."""
        raw = (
            "步骤1：向反应釜 R-201 连续通入高纯 Cl₂ 并配合 H₂SO₄/HNO₃ 催化剂维持 65.0℃±1.5℃ 与 0.35MPa，"
            "若温度计 TIC-201 读数高于 72.0℃ 或尾气 NH₃ 浓度大于 15mg/Nm³ 则立即触发 SIS-201 关闭 XV-201。"
        )
        splitter = ManualSplitterService(SplitPolicy(max_chars=48, overlap_chars=10))
        report = splitter.split_document(_sample_doc(raw))
        self.assertTrue(report.offset_verified)
        self.assertGreaterEqual(report.chunk_count, 2)
        for chunk in report.chunks:
            self.assertNotIn("H₂SO", chunk.text.replace("H₂SO₄", ""))
            self.assertFalse(chunk.text.endswith("H₂"))
            self.assertFalse(chunk.text.startswith("SO₄"))

    def test_interlock_and_step_classification(self) -> None:
        raw = (
            "【适用设备】氯化反应釜 R-201、XV-201。\n"
            "步骤1：缓慢开启 FV-201 控制流量 150Nm³/h。\n"
            "【联锁条件】TIC-201 ≥65.0℃ 时 SIS-201 关闭 XV-201。\n"
            "【应急处置】拍下 ESD-201 并启动 P-209A 碱液喷淋。"
        )
        splitter = ManualSplitterService(SplitPolicy(max_chars=220, overlap_chars=20))
        report = splitter.split_document(_sample_doc(raw))
        kinds = [c.section_kind for c in report.chunks]
        self.assertIn("equipment_scope", kinds)
        self.assertIn("operation_step", kinds)
        self.assertIn("interlock", kinds)
        self.assertIn("emergency", kinds)
        self.assertGreaterEqual(report.interlock_chunk_count, 1)

    def test_entity_extraction_equipment_chemicals_thresholds(self) -> None:
        text = "TIC-201 ≥65.0℃ 时 SIS-201 关闭 XV-201，停止 Cl₂ 进料并通入 0.25MPa 的 N₂。"
        splitter = ManualSplitterService()
        entities = splitter.inspect_entities(text)
        self.assertIn("TIC-201", entities["equipment_tags"])
        self.assertIn("SIS-201", entities["equipment_tags"])
        self.assertIn("XV-201", entities["equipment_tags"])
        self.assertIn("Cl₂", entities["chemical_formulas"])
        self.assertIn("N₂", entities["chemical_formulas"])
        self.assertTrue(any("65.0℃" in t for t in entities["thresholds"]))
        self.assertTrue(any("0.25MPa" in t for t in entities["thresholds"]))

    def test_policy_validation_and_empty_body_handling(self) -> None:
        with self.assertRaises(ValueError):
            SplitPolicy(max_chars=16).validate()
        with self.assertRaises(ValueError):
            SplitPolicy(max_chars=60, overlap_chars=35).validate()
        splitter = ManualSplitterService()
        empty_report = splitter.split_document(_sample_doc("   \n  "))
        self.assertEqual(empty_report.chunk_count, 0)
        self.assertTrue(empty_report.offset_verified)


if __name__ == "__main__":
    unittest.main()
