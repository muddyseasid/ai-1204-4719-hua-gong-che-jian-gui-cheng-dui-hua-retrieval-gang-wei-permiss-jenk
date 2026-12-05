"""Service facade for scale-invariant hybrid BM25 and process-vector SOP retrieval."""

from __future__ import annotations

from typing import Any

from sop_rag_sentinel.dense_lex_merge.contracts import (
    HybridRetrievalResult,
    RetrievalConfig,
)
from sop_rag_sentinel.dense_lex_merge.hybrid_ranker import (
    encode_process_vector,
    fuse_heterogeneous_scores,
    hybrid_retrieve_chunks,
    naive_linear_fuse,
)
from sop_rag_sentinel.manual_splitter.contracts import SopChunk


class DenseLexMergeService:
    """Combines BM25 lexical matching with chemical process-feature dense retrieval."""

    def __init__(self, config: RetrievalConfig | None = None) -> None:
        self.config = config if config is not None else RetrievalConfig()
        self.config.validate()

    @classmethod
    def from_policy(cls, policy_config: dict[str, Any]) -> "DenseLexMergeService":
        cfg = policy_config.get("retrieval", {})
        ret_cfg = RetrievalConfig(
            bm25_k1=float(cfg.get("bm25_k1", 1.5)),
            bm25_b=float(cfg.get("bm25_b", 0.75)),
            fusion_method=str(cfg.get("fusion_method", "rrf")),
            rrf_k=int(cfg.get("rrf_k", 60)),
            lexical_weight=float(cfg.get("lexical_weight", 0.52)),
            dense_weight=float(cfg.get("dense_weight", 0.48)),
            top_k=int(cfg.get("top_k", 5)),
            feature_dim=int(cfg.get("feature_dim", 64)),
        )
        return cls(config=ret_cfg)

    def retrieve(
        self,
        query: str,
        chunks: list[SopChunk],
        config_override: RetrievalConfig | None = None,
        lexical_scale: float = 1.0,
        dense_scale: float = 1.0,
    ) -> HybridRetrievalResult:
        active_cfg = config_override if config_override is not None else self.config
        return hybrid_retrieve_chunks(
            query=query,
            chunks=chunks,
            config=active_cfg,
            lexical_scale=lexical_scale,
            dense_scale=dense_scale,
        )

    def fuse_scores(
        self,
        lexical_scores: dict[str, float],
        dense_scores: dict[str, float],
        config_override: RetrievalConfig | None = None,
    ) -> list[tuple[str, float, int, int]]:
        active_cfg = config_override if config_override is not None else self.config
        fused = fuse_heterogeneous_scores(lexical_scores, dense_scores, active_cfg)
        ordered = [(cid, vals[0], vals[1], vals[2]) for cid, vals in fused.items()]
        ordered.sort(key=lambda item: (-item[1], item[0]))
        return ordered

    def fuse_naive_linear(
        self,
        lexical_scores: dict[str, float],
        dense_scores: dict[str, float],
    ) -> list[tuple[str, float]]:
        raw = naive_linear_fuse(
            lexical_scores,
            dense_scores,
            lexical_weight=self.config.lexical_weight,
            dense_weight=self.config.dense_weight,
        )
        return sorted(raw.items(), key=lambda kv: (-kv[1], kv[0]))

    def encode_text(self, text: str) -> list[float]:
        return encode_process_vector(text, feature_dim=self.config.feature_dim)
