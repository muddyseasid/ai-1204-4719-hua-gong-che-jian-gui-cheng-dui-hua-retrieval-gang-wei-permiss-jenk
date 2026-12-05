"""Public facade for BM25 lexical and process-feature dense hybrid SOP retrieval."""

from sop_rag_sentinel.dense_lex_merge.contracts import (
    HybridRetrievalResult,
    RetrievalConfig,
    ScoredChunk,
)
from sop_rag_sentinel.dense_lex_merge.service import DenseLexMergeService

__all__ = [
    "DenseLexMergeService",
    "HybridRetrievalResult",
    "RetrievalConfig",
    "ScoredChunk",
]
