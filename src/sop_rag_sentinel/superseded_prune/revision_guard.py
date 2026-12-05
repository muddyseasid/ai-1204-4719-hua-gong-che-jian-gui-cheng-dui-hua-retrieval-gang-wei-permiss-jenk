"""Effective window overlap detection, tombstone pruning, and epoch cache key builder."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone

from sop_rag_sentinel.manual_splitter.contracts import SopChunk
from sop_rag_sentinel.superseded_prune.contracts import (
    PrunedChunkRecord,
    PruneResult,
    RevisionWindow,
    WindowOverlapConflict,
)

FAR_FUTURE_DT = datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone.utc)


def parse_iso_utc(value: str | None) -> datetime:
    """Parse an ISO-8601 timestamp into timezone-aware UTC datetime; None maps to FAR_FUTURE_DT."""
    if value is None or not str(value).strip():
        return FAR_FUTURE_DT
    raw = str(value).strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_iso_utc(dt: datetime) -> str | None:
    if dt >= FAR_FUTURE_DT:
        return None
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def intervals_overlap(
    start_a: datetime,
    end_a: datetime,
    start_b: datetime,
    end_b: datetime,
) -> tuple[bool, datetime | None, datetime | None]:
    """Check half-open interval overlap [start_a, end_a) n [start_b, end_b) != empty."""
    if start_a < end_b and start_b < end_a:
        ov_start = max(start_a, start_b)
        ov_end = min(end_a, end_b)
        return True, ov_start, ov_end
    return False, None, None


def detect_window_overlaps(windows: list[RevisionWindow]) -> list[WindowOverlapConflict]:
    """Detect all overlapping ACTIVE effective windows within each SOP document family."""
    active_by_doc: dict[str, list[RevisionWindow]] = {}
    for win in windows:
        if win.status.upper() != "ACTIVE":
            continue
        active_by_doc.setdefault(win.doc_id, []).append(win)

    conflicts: list[WindowOverlapConflict] = []
    for doc_id in sorted(active_by_doc):
        doc_wins = sorted(active_by_doc[doc_id], key=lambda w: (parse_iso_utc(w.effective_from), w.rev_id))
        for i in range(len(doc_wins)):
            win_a = doc_wins[i]
            start_a = parse_iso_utc(win_a.effective_from)
            end_a = parse_iso_utc(win_a.effective_to)
            for j in range(i + 1, len(doc_wins)):
                win_b = doc_wins[j]
                start_b = parse_iso_utc(win_b.effective_from)
                end_b = parse_iso_utc(win_b.effective_to)
                overlapped, ov_start, ov_end = intervals_overlap(start_a, end_a, start_b, end_b)
                if overlapped and ov_start is not None and ov_end is not None:
                    conflicts.append(
                        WindowOverlapConflict(
                            doc_id=doc_id,
                            rev_a=win_a.rev_id,
                            rev_b=win_b.rev_id,
                            overlap_start=format_iso_utc(ov_start) or win_a.effective_from,
                            overlap_end=format_iso_utc(ov_end),
                        )
                    )
    return conflicts


def is_window_active_at(window: RevisionWindow, query_dt: datetime) -> tuple[bool, str]:
    """Return (is_active, reason_code) for a single revision window at query_dt."""
    if window.status.upper() == "SUPERSEDED":
        return False, "PRUNED_SUPERSEDED_STATUS"
    if window.status.upper() != "ACTIVE":
        return False, "PRUNED_INACTIVE_STATUS"
    start_dt = parse_iso_utc(window.effective_from)
    end_dt = parse_iso_utc(window.effective_to)
    if query_dt < start_dt:
        return False, "PRUNED_NOT_YET_EFFECTIVE"
    if query_dt >= end_dt:
        return False, "PRUNED_EXPIRED_WINDOW"
    return True, "ACTIVE_WINDOW_MATCH"


def prune_chunks_by_revision(
    chunks: list[SopChunk],
    windows_by_rev: dict[str, RevisionWindow],
    tombstones_by_rev: dict[str, str | None],
    query_time: str,
    policy_epoch_digest: str,
) -> PruneResult:
    """Strictly exclude chunks belonging to superseded tombstones or out-of-window revisions."""
    query_dt = parse_iso_utc(query_time)
    conflicts = detect_window_overlaps(list(windows_by_rev.values()))
    active: list[SopChunk] = []
    pruned: list[PrunedChunkRecord] = []

    for chunk in chunks:
        if chunk.rev_id in tombstones_by_rev:
            pruned.append(
                PrunedChunkRecord(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    rev_id=chunk.rev_id,
                    reason_code="PRUNED_SUPERSEDED_TOMBSTONE",
                    replaced_by_rev_id=tombstones_by_rev[chunk.rev_id],
                )
            )
            continue
        win = windows_by_rev.get(chunk.rev_id)
        if win is None:
            pruned.append(
                PrunedChunkRecord(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    rev_id=chunk.rev_id,
                    reason_code="PRUNED_UNKNOWN_REVISION",
                )
            )
            continue
        ok, reason = is_window_active_at(win, query_dt)
        if ok:
            active.append(chunk)
        else:
            pruned.append(
                PrunedChunkRecord(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    rev_id=chunk.rev_id,
                    reason_code=reason,
                )
            )

    return PruneResult(
        query_time=query_time,
        policy_epoch_digest=policy_epoch_digest,
        active_chunks=tuple(active),
        pruned_records=tuple(pruned),
        window_conflicts=tuple(conflicts),
    )


def normalize_cache_query(query: str) -> str:
    return re.sub(r"\s+", " ", query.strip().lower())


def build_epoch_cache_key(
    rewritten_query: str,
    operator_id: str,
    acl_context_digest: str,
    policy_epoch_digest: str,
    query_date_bucket: str,
) -> str:
    """Build deterministic retrieval cache key bound to operator ACL and revision epoch."""
    norm_q = normalize_cache_query(rewritten_query)
    material = "|".join([norm_q, operator_id, acl_context_digest, policy_epoch_digest, query_date_bucket])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]
