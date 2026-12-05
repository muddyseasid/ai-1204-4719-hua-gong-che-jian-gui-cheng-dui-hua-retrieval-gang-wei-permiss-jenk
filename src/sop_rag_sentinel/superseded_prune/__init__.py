"""Public facade for SOP revision window overlap detection, superseding, and cache invalidation."""

from sop_rag_sentinel.superseded_prune.contracts import (
    EffectiveWindowOverlapError,
    PrunedChunkRecord,
    PruneResult,
    RevisionWindow,
    SupersedeReceipt,
    WindowOverlapConflict,
)
from sop_rag_sentinel.superseded_prune.service import SupersededPruneService

__all__ = [
    "EffectiveWindowOverlapError",
    "PruneResult",
    "PrunedChunkRecord",
    "RevisionWindow",
    "SupersedeReceipt",
    "SupersededPruneService",
    "WindowOverlapConflict",
]
