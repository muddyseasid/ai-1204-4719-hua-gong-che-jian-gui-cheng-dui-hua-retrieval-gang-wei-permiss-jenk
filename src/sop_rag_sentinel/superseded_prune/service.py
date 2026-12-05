"""Service facade for SOP revision superseding, overlap guard, and cache invalidation."""

from __future__ import annotations

from typing import Any

from sop_rag_sentinel.core.sop_ledger import SopLedger
from sop_rag_sentinel.manual_splitter.contracts import SopChunk
from sop_rag_sentinel.superseded_prune.contracts import (
    EffectiveWindowOverlapError,
    PruneResult,
    RevisionWindow,
    SupersedeReceipt,
    WindowOverlapConflict,
)
from sop_rag_sentinel.superseded_prune.revision_guard import (
    build_epoch_cache_key,
    detect_window_overlaps,
    normalize_cache_query,
    prune_chunks_by_revision,
)


class SupersededPruneService:
    """Manages SOP effective window integrity, optimistic-lock superseding, and epoch cache."""

    def __init__(self, ledger: SopLedger) -> None:
        self.ledger = ledger

    def load_windows(self, doc_id: str | None = None) -> list[RevisionWindow]:
        return [RevisionWindow.from_record(r) for r in self.ledger.list_revisions(doc_id=doc_id)]

    def detect_conflicts(self, candidate_revision: dict[str, Any] | None = None) -> list[WindowOverlapConflict]:
        windows = self.load_windows(doc_id=candidate_revision["doc_id"] if candidate_revision else None)
        if candidate_revision is not None:
            cand_win = RevisionWindow.from_record(candidate_revision)
            windows = [w for w in windows if w.rev_id != cand_win.rev_id] + [cand_win]
        return detect_window_overlaps(windows)

    def register_revision(self, revision_record: dict[str, Any], allow_overlap: bool = False) -> dict[str, Any]:
        conflicts = self.detect_conflicts(candidate_revision=revision_record)
        if conflicts and not allow_overlap:
            raise EffectiveWindowOverlapError(conflicts)
        self.ledger.upsert_revision(revision_record)
        return {
            "rev_id": revision_record["rev_id"],
            "doc_id": revision_record["doc_id"],
            "conflicts": [c.to_dict() for c in conflicts],
            "policy_epoch_digest": self.ledger.compute_policy_epoch_digest(),
        }

    def supersede_revision(
        self,
        old_rev_id: str,
        expected_lock_version: int,
        reason: str,
        new_revision: dict[str, Any] | None = None,
        superseded_at: str | None = None,
    ) -> SupersedeReceipt:
        if new_revision is not None:
            existing = [
                w
                for w in self.load_windows(doc_id=new_revision["doc_id"])
                if w.rev_id != old_rev_id and w.rev_id != new_revision["rev_id"]
            ]
            conflicts = detect_window_overlaps(existing + [RevisionWindow.from_record(new_revision)])
            if conflicts:
                raise EffectiveWindowOverlapError(conflicts)
            effective_cut = superseded_at or new_revision["effective_from"]
        else:
            effective_cut = superseded_at

        receipt_dict = self.ledger.supersede_revision_tx(
            old_rev_id=old_rev_id,
            expected_lock_version=expected_lock_version,
            reason=reason,
            new_revision=new_revision,
            superseded_at=effective_cut,
        )
        return SupersedeReceipt(
            superseded_rev_id=receipt_dict["superseded_rev_id"],
            new_lock_version=int(receipt_dict["new_lock_version"]),
            replaced_by_rev_id=receipt_dict["replaced_by_rev_id"],
            invalidated_cache_entries=int(receipt_dict["invalidated_cache_entries"]),
            policy_epoch_digest=str(receipt_dict["policy_epoch_digest"]),
        )

    def prune_chunks(self, chunks: list[SopChunk], query_time: str) -> PruneResult:
        windows_by_rev = {w.rev_id: w for w in self.load_windows()}
        tombstones_by_rev = {
            t["rev_id"]: t.get("replaced_by_rev_id") for t in self.ledger.list_tombstones()
        }
        epoch_digest = self.ledger.compute_policy_epoch_digest()
        return prune_chunks_by_revision(
            chunks=chunks,
            windows_by_rev=windows_by_rev,
            tombstones_by_rev=tombstones_by_rev,
            query_time=query_time,
            policy_epoch_digest=epoch_digest,
        )

    def lookup_cache(
        self,
        rewritten_query: str,
        operator_id: str,
        acl_context_digest: str,
        query_time: str,
    ) -> tuple[str, str, dict[str, Any] | None]:
        epoch_digest = self.ledger.compute_policy_epoch_digest()
        date_bucket = query_time[:13] if len(query_time) >= 13 else query_time
        cache_key = build_epoch_cache_key(
            rewritten_query=rewritten_query,
            operator_id=operator_id,
            acl_context_digest=acl_context_digest,
            policy_epoch_digest=epoch_digest,
            query_date_bucket=date_bucket,
        )
        hit = self.ledger.get_cache_entry(cache_key, expected_epoch=epoch_digest)
        return cache_key, epoch_digest, hit

    def store_cache(
        self,
        cache_key: str,
        rewritten_query: str,
        operator_id: str,
        policy_epoch_digest: str,
        payload: dict[str, Any],
    ) -> None:
        self.ledger.put_cache_entry(
            cache_key=cache_key,
            normalized_query=normalize_cache_query(rewritten_query),
            operator_id=operator_id,
            policy_epoch_digest=policy_epoch_digest,
            payload=payload,
        )
