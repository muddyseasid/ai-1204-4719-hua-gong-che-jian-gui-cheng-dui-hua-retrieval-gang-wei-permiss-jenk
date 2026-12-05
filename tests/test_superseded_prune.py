"""Unit tests for M5 superseded_prune: window overlaps, optimistic locks, tombstones, and cache invalidation (TRAP-25, TRAP-26, TRAP-54)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sop_rag_sentinel.core.sop_ledger import OptimisticLockConflictError, SopLedger
from sop_rag_sentinel.manual_splitter.contracts import SopChunk
from sop_rag_sentinel.superseded_prune import (
    EffectiveWindowOverlapError,
    SupersededPruneService,
)


def _rev(
    rev_id: str,
    effective_from: str,
    effective_to: str | None = None,
    status: str = "ACTIVE",
    doc_id: str = "SOP-CL2-R201",
    body: str = "步骤1：R-201 联锁温度 72.0℃。",
) -> dict:
    return {
        "doc_id": doc_id,
        "rev_id": rev_id,
        "title": f"{doc_id} ({rev_id})",
        "workshop_unit": "chlorination_unit_a",
        "ex_zone": "zone_1",
        "min_clearance": 2,
        "effective_from": effective_from,
        "effective_to": effective_to,
        "status": status,
        "lock_version": 1,
        "body": body,
    }


def _chunk_for(rev_id: str, doc_id: str = "SOP-CL2-R201") -> SopChunk:
    return SopChunk(
        chunk_id=f"{rev_id}#c000",
        doc_id=doc_id,
        rev_id=rev_id,
        title=f"{doc_id} title",
        workshop_unit="chlorination_unit_a",
        ex_zone="zone_1",
        min_clearance=2,
        section_kind="interlock",
        step_label="【联锁条件】",
        char_start=0,
        char_end=15,
        text="SIS-201 联锁切断 Cl₂",
    )


class TestSupersededPrune(unittest.TestCase):
    def test_trap25_effective_window_overlap_detected_and_blocked(self) -> None:
        """TRAP-25: overlapping active revision windows on the same SOP doc raise EffectiveWindowOverlapError."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = SopLedger(Path(tmp) / "rev.sqlite3")
            pruner = SupersededPruneService(ledger)
            pruner.register_revision(_rev("SOP-CL2-R201@v1", "2026-01-01T00:00:00Z", "2026-12-01T00:00:00Z"))

            overlapping = _rev("SOP-CL2-R201@v2-conflict", "2026-06-01T00:00:00Z", "2027-01-01T00:00:00Z")
            conflicts = pruner.detect_conflicts(candidate_revision=overlapping)
            self.assertEqual(len(conflicts), 1)
            self.assertEqual(conflicts[0].overlap_start, "2026-06-01T00:00:00Z")
            self.assertEqual(conflicts[0].overlap_end, "2026-12-01T00:00:00Z")

            with self.assertRaises(EffectiveWindowOverlapError):
                pruner.register_revision(overlapping, allow_overlap=False)

    def test_trap26_optimistic_lock_rejects_stale_supersede_commit(self) -> None:
        """TRAP-26: stale lock_version cannot overwrite an already-updated SOP revision."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = SopLedger(Path(tmp) / "rev.sqlite3")
            pruner = SupersededPruneService(ledger)
            pruner.register_revision(_rev("SOP-CL2-R201@v1", "2025-01-01T00:00:00Z", None))

            v2 = _rev("SOP-CL2-R201@v2", "2026-11-25T10:00:00Z", None, body="步骤1：R-201 联锁温度 65.0℃。")
            receipt = pruner.supersede_revision(
                old_rev_id="SOP-CL2-R201@v1",
                expected_lock_version=1,
                reason="下调联锁阈值至 65.0℃",
                new_revision=v2,
            )
            self.assertEqual(receipt.new_lock_version, 2)
            self.assertEqual(receipt.replaced_by_rev_id, "SOP-CL2-R201@v2")

            with self.assertRaises(OptimisticLockConflictError) as ctx:
                pruner.supersede_revision(
                    old_rev_id="SOP-CL2-R201@v1",
                    expected_lock_version=1,
                    reason="stale duplicate supersede",
                )
            self.assertEqual(ctx.exception.expected_version, 1)
            self.assertEqual(ctx.exception.actual_version, 2)

    def test_trap54_superseded_tombstone_prunes_obsolete_chunks(self) -> None:
        """TRAP-54: superseded SOP chunks are strictly pruned by tombstone while replacement remains active."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = SopLedger(Path(tmp) / "rev.sqlite3")
            pruner = SupersededPruneService(ledger)
            pruner.register_revision(_rev("SOP-CL2-R201@v1", "2025-01-01T00:00:00Z", None))
            v2 = _rev("SOP-CL2-R201@v2", "2026-11-25T10:00:00Z", None)
            pruner.supersede_revision("SOP-CL2-R201@v1", 1, "安全修订", new_revision=v2)

            chunks = [_chunk_for("SOP-CL2-R201@v1"), _chunk_for("SOP-CL2-R201@v2")]
            pruned = pruner.prune_chunks(chunks, query_time="2026-11-26T08:00:00Z")
            self.assertEqual([c.rev_id for c in pruned.active_chunks], ["SOP-CL2-R201@v2"])
            self.assertEqual(len(pruned.pruned_records), 1)
            self.assertEqual(pruned.pruned_records[0].rev_id, "SOP-CL2-R201@v1")
            self.assertEqual(pruned.pruned_records[0].reason_code, "PRUNED_SUPERSEDED_TOMBSTONE")
            self.assertEqual(pruned.pruned_records[0].replaced_by_rev_id, "SOP-CL2-R201@v2")

    def test_trap54_cache_auto_invalidated_on_revision_supersede(self) -> None:
        """TRAP-54: superseding a revision flips policy_epoch_digest and invalidates stale retrieval cache."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = SopLedger(Path(tmp) / "rev.sqlite3")
            pruner = SupersededPruneService(ledger)
            pruner.register_revision(_rev("SOP-CL2-R201@v1", "2025-01-01T00:00:00Z", None))

            key1, epoch1, hit1 = pruner.lookup_cache("R-201 联锁", "OP-204", "acl-h1", "2026-11-26T08:00:00Z")
            self.assertIsNone(hit1)
            pruner.store_cache(key1, "R-201 联锁", "OP-204", epoch1, {"cited_rev_ids": ["SOP-CL2-R201@v1"]})

            _, _, hit_before = pruner.lookup_cache("R-201 联锁", "OP-204", "acl-h1", "2026-11-26T08:00:00Z")
            self.assertIsNotNone(hit_before)

            v2 = _rev("SOP-CL2-R201@v2", "2026-11-25T10:00:00Z", None)
            receipt = pruner.supersede_revision("SOP-CL2-R201@v1", 1, "下调温度", new_revision=v2)
            self.assertEqual(receipt.invalidated_cache_entries, 1)
            self.assertNotEqual(epoch1, receipt.policy_epoch_digest)

            key2, epoch2, hit_after = pruner.lookup_cache("R-201 联锁", "OP-204", "acl-h1", "2026-11-26T08:00:00Z")
            self.assertNotEqual(key1, key2)
            self.assertEqual(epoch2, receipt.policy_epoch_digest)
            self.assertIsNone(hit_after)

    def test_not_yet_effective_and_expired_windows_pruned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = SopLedger(Path(tmp) / "rev.sqlite3")
            pruner = SupersededPruneService(ledger)
            pruner.register_revision(_rev("SOP-CL2-R201@old", "2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"))
            pruner.register_revision(_rev("SOP-CL2-R201@future", "2027-01-01T00:00:00Z", None))

            chunks = [_chunk_for("SOP-CL2-R201@old"), _chunk_for("SOP-CL2-R201@future")]
            res = pruner.prune_chunks(chunks, query_time="2026-06-01T00:00:00Z")
            self.assertEqual(len(res.active_chunks), 0)
            reasons = {p.rev_id: p.reason_code for p in res.pruned_records}
            self.assertEqual(reasons["SOP-CL2-R201@old"], "PRUNED_EXPIRED_WINDOW")
            self.assertEqual(reasons["SOP-CL2-R201@future"], "PRUNED_NOT_YET_EFFECTIVE")


if __name__ == "__main__":
    unittest.main()
