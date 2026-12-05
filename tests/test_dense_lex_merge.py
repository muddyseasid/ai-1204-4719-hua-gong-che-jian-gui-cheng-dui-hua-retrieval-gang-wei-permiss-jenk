"""Unit tests for M4 dense_lex_merge: BM25 + process dense hybrid scale-invariant fusion (TRAP-50)."""

from __future__ import annotations

import unittest

from sop_rag_sentinel.dense_lex_merge import DenseLexMergeService, RetrievalConfig
from sop_rag_sentinel.manual_splitter.contracts import SopChunk


def _make_chunks() -> list[SopChunk]:
    return [
        SopChunk(
            chunk_id="SOP-CL2@v2#c001",
            doc_id="SOP-CL2-R201",
            rev_id="SOP-CL2-R201@v2",
            title="氯化反应釜 R-201 规程",
            workshop_unit="chlorination_unit_a",
            ex_zone="zone_1",
            min_clearance=2,
            section_kind="interlock",
            step_label="【联锁条件】",
            char_start=0,
            char_end=54,
            text="当 TIC-201 ≥65.0℃ 时，SIS-201 自动联锁关闭 XV-201 切断 Cl₂ 并开启氮气吹扫 NV-201。",
        ),
        SopChunk(
            chunk_id="SOP-NIT@v1#c001",
            doc_id="SOP-NIT-R305",
            rev_id="SOP-NIT-R305@v1",
            title="硝化釜 R-305 混酸规程",
            workshop_unit="nitration_ex_zone_1",
            ex_zone="zone_1",
            min_clearance=3,
            section_kind="interlock",
            step_label="【联锁条件】",
            char_start=0,
            char_end=50,
            text="当 TIC-305 ≥44.0℃ 或搅拌 M-305 停转，SIS-305 关闭混酸切断阀 XV-305 排入 V-399。",
        ),
        SopChunk(
            chunk_id="SOP-ABS@v1#c001",
            doc_id="SOP-ABS-T402",
            rev_id="SOP-ABS-T402@v1",
            title="氨气尾气吸收塔 T-402 规程",
            workshop_unit="tailgas_unit_c",
            ex_zone="zone_2",
            min_clearance=1,
            section_kind="operation_step",
            step_label="步骤2",
            char_start=0,
            char_end=46,
            text="切换备用喷淋泵 P-402B 先开入口阀排气灌泵，出口压力升至 0.28MPa 后停运 P-402A。",
        ),
    ]


class TestDenseLexMerge(unittest.TestCase):
    def test_trap50_rrf_scaling_invariance_vs_naive_linear_failure(self) -> None:
        """TRAP-50: scaling lexical scores by 1000x leaves RRF order & scores identical, while naive linear sum flips."""
        service = DenseLexMergeService(RetrievalConfig(fusion_method="rrf", rrf_k=60))
        lex_raw = {"doc_a": 1.2, "doc_b": 1.0, "doc_c": 0.4}
        dense_raw = {"doc_a": 0.15, "doc_b": 0.92, "doc_c": 0.60}

        rrf_base = service.fuse_scores(lex_raw, dense_raw)
        lex_scaled = {k: v * 1000.0 for k, v in lex_raw.items()}
        rrf_scaled = service.fuse_scores(lex_scaled, dense_raw)

        self.assertEqual([x[0] for x in rrf_base], [x[0] for x in rrf_scaled])
        for (_, s1, rl1, rd1), (_, s2, rl2, rd2) in zip(rrf_base, rrf_scaled):
            self.assertAlmostEqual(s1, s2, places=10)
            self.assertEqual((rl1, rd1), (rl2, rd2))

        # Anti-naive contrast: linear weighted sum flips winner under 1000x lexical scale.
        naive_base = service.fuse_naive_linear(lex_raw, dense_raw)
        naive_scaled = service.fuse_naive_linear(lex_scaled, dense_raw)
        self.assertEqual(naive_base[0][0], "doc_b")
        self.assertEqual(naive_scaled[0][0], "doc_a")

    def test_trap50_quantile_fusion_constant_scale_invariance(self) -> None:
        """TRAP-50: empirical quantile fusion is strictly invariant to positive multiplicative scaling."""
        cfg = RetrievalConfig(fusion_method="quantile", lexical_weight=0.5, dense_weight=0.5)
        service = DenseLexMergeService(cfg)
        lex = {"c1": 2.4, "c2": 1.8, "c3": 0.9, "c4": 0.2}
        dense = {"c1": 0.31, "c2": 0.88, "c3": 0.72, "c4": 0.12}

        q_base = service.fuse_scores(lex, dense)
        q_scaled = service.fuse_scores(
            {k: v * 500.0 for k, v in lex.items()},
            {k: v * 0.01 for k, v in dense.items()},
        )
        self.assertEqual([x[0] for x in q_base], [x[0] for x in q_scaled])
        for (_, s1, _, _), (_, s2, _, _) in zip(q_base, q_scaled):
            self.assertAlmostEqual(s1, s2, places=10)

    def test_hybrid_retrieve_ranks_chlorination_interlock_first(self) -> None:
        service = DenseLexMergeService()
        chunks = _make_chunks()
        res_base = service.retrieve("氯化釜 R-201 超温联锁 XV-201 怎么动作？", chunks)
        res_scaled = service.retrieve(
            "氯化釜 R-201 超温联锁 XV-201 怎么动作？",
            chunks,
            lexical_scale=250.0,
            dense_scale=0.05,
        )
        self.assertEqual(res_base.hits[0].chunk.chunk_id, "SOP-CL2@v2#c001")
        self.assertEqual(
            [h.chunk.chunk_id for h in res_base.hits],
            [h.chunk.chunk_id for h in res_scaled.hits],
        )

    def test_dense_process_vector_groups_chemical_concepts(self) -> None:
        service = DenseLexMergeService()
        v_cl2_q = service.encode_text("R-201 氯气超温联锁切断 XV-201")
        v_cl2_doc = service.encode_text("TIC-201 超温 SIS-201 关闭 XV-201 切断 Cl₂")
        v_abs_doc = service.encode_text("氨气吸收塔 T-402 喷淋泵 P-402B 灌泵切换")
        sim_same = sum(a * b for a, b in zip(v_cl2_q, v_cl2_doc))
        sim_diff = sum(a * b for a, b in zip(v_cl2_q, v_abs_doc))
        self.assertGreater(sim_same, sim_diff)

    def test_empty_pool_and_invalid_config_validation(self) -> None:
        service = DenseLexMergeService()
        res = service.retrieve("R-201 联锁", [])
        self.assertEqual(res.candidate_pool_size, 0)
        self.assertEqual(len(res.hits), 0)
        with self.assertRaises(ValueError):
            RetrievalConfig(fusion_method="linear").validate()


if __name__ == "__main__":
    unittest.main()
