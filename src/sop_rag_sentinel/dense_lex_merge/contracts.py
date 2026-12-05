"""Data contracts for scale-invariant BM25 and process-vector hybrid SOP retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sop_rag_sentinel.manual_splitter.contracts import SopChunk


@dataclass(frozen=True)
class RetrievalConfig:
    """Parameters controlling BM25, dense process embeddings, and rank/quantile fusion."""

    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    fusion_method: str = "rrf"
    rrf_k: int = 60
    lexical_weight: float = 0.52
    dense_weight: float = 0.48
    top_k: int = 5
    feature_dim: int = 64

    def validate(self) -> None:
        if self.fusion_method not in {"rrf", "quantile"}:
            raise ValueError(f"Unsupported fusion_method: {self.fusion_method}")
        if self.rrf_k < 1:
            raise ValueError(f"rrf_k must be >= 1, got {self.rrf_k}")
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if self.lexical_weight < 0.0 or self.dense_weight < 0.0:
            raise ValueError("Fusion weights must be non-negative")
        if self.lexical_weight + self.dense_weight <= 0.0:
            raise ValueError("At least one fusion weight must be positive")


@dataclass(frozen=True)
class ScoredChunk:
    """Single retrieved SOP chunk with modality raw scores, ranks, and fused score."""

    chunk: SopChunk
    lexical_score: float
    dense_score: float
    lexical_rank: int
    dense_rank: int
    fused_score: float
    raw_logit: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "rev_id": self.chunk.rev_id,
            "title": self.chunk.title,
            "workshop_unit": self.chunk.workshop_unit,
            "step_label": self.chunk.step_label,
            "char_start": self.chunk.char_start,
            "char_end": self.chunk.char_end,
            "text": self.chunk.text,
            "lexical_score": round(self.lexical_score, 6),
            "dense_score": round(self.dense_score, 6),
            "lexical_rank": self.lexical_rank,
            "dense_rank": self.dense_rank,
            "fused_score": round(self.fused_score, 6),
            "raw_logit": round(self.raw_logit, 6),
        }


@dataclass(frozen=True)
class HybridRetrievalResult:
    """Ranked SOP retrieval results after scale-invariant heterogeneous score fusion."""

    query: str
    fusion_method: str
    candidate_pool_size: int
    hits: tuple[ScoredChunk, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "fusion_method": self.fusion_method,
            "candidate_pool_size": self.candidate_pool_size,
            "hits": [h.to_dict() for h in self.hits],
        }
