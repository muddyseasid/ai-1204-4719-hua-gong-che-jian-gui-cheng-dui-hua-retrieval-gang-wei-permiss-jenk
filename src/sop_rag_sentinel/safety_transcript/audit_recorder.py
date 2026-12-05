"""Tamper-evident safety transcript builder, chain verifier, and audit aggregator."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections import Counter
from typing import Any

from sop_rag_sentinel.safety_transcript.contracts import (
    ChainVerificationReport,
    SafetyTranscriptEntry,
)


def make_transcript_id(session_id: str) -> str:
    suffix = uuid.uuid4().hex[:10].upper()
    prefix = "".join(ch for ch in session_id if ch.isalnum() or ch == "-")[:16] or "SHIFT"
    return f"TR-{prefix}-{suffix}"


def build_transcript_payload(
    coref_dict: dict[str, Any],
    acl_summary: dict[str, Any],
    prune_summary: dict[str, Any],
    verification_dict: dict[str, Any],
    denied_chunk_samples: list[dict[str, Any]],
    pruned_chunk_samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble structured audit evidence covering coref, ACL blocks, superseded prunes, and citations."""
    return {
        "coref": {
            "rewritten_query": coref_dict.get("rewritten_query", ""),
            "resolved_entities": coref_dict.get("resolved_entities", []),
            "blocked_repeat_count": coref_dict.get("blocked_repeat_count", 0),
        },
        "acl_audit": {
            **acl_summary,
            "denied_samples": denied_chunk_samples[:6],
        },
        "revision_audit": {
            **prune_summary,
            "pruned_samples": pruned_chunk_samples[:6],
        },
        "verification": {
            "verdict": verification_dict.get("verdict", ""),
            "reason_code": verification_dict.get("reason_code", ""),
            "refused": bool(verification_dict.get("refused", False)),
            "raw_confidence": verification_dict.get("raw_confidence", 0.0),
            "calibrated_confidence": verification_dict.get("calibrated_confidence", 0.0),
            "temperature": verification_dict.get("temperature", 1.0),
            "detected_hazards": verification_dict.get("detected_hazards", []),
            "cited_rev_ids": verification_dict.get("cited_rev_ids", []),
            "clause_traces": verification_dict.get("clause_traces", []),
        },
    }


def compute_expected_record_hash(
    prev_hash: str,
    transcript_id: str,
    session_id: str,
    operator_id: str,
    verdict: str,
    reason_code: str,
    policy_epoch_digest: str,
    payload: dict[str, Any],
) -> str:
    payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    material = "|".join(
        [
            prev_hash,
            transcript_id,
            session_id,
            operator_id,
            verdict,
            reason_code,
            policy_epoch_digest,
            payload_json,
        ]
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]


def verify_transcript_chain(chronological_records: list[dict[str, Any]]) -> ChainVerificationReport:
    """Verify unbroken SHA-256 chaining from GENESIS across all persisted safety transcripts."""
    expected_prev = "GENESIS"
    for rec in chronological_records:
        tid = str(rec["transcript_id"])
        if str(rec["prev_hash"]) != expected_prev:
            return ChainVerificationReport(
                total_records=len(chronological_records),
                intact=False,
                broken_transcript_id=tid,
                reason=f"prev_hash mismatch: expected {expected_prev}, got {rec['prev_hash']}",
            )
        recomputed = compute_expected_record_hash(
            prev_hash=expected_prev,
            transcript_id=tid,
            session_id=str(rec["session_id"]),
            operator_id=str(rec["operator_id"]),
            verdict=str(rec["verdict"]),
            reason_code=str(rec["reason_code"]),
            policy_epoch_digest=str(rec["policy_epoch_digest"]),
            payload=rec["payload"],
        )
        if str(rec["record_hash"]) != recomputed:
            return ChainVerificationReport(
                total_records=len(chronological_records),
                intact=False,
                broken_transcript_id=tid,
                reason="record_hash mismatch: payload or verdict altered",
            )
        expected_prev = str(rec["record_hash"])

    return ChainVerificationReport(
        total_records=len(chronological_records),
        intact=True,
        broken_transcript_id=None,
        reason="OK",
    )


def summarize_transcripts(entries: list[SafetyTranscriptEntry]) -> dict[str, Any]:
    """Aggregate verdict counts, ACL denial codes, cache hit rate, and superseded intercepts."""
    verdict_counts = Counter(e.verdict for e in entries)
    reason_counts = Counter(e.reason_code for e in entries)
    cache_hits = sum(1 for e in entries if e.cache_hit)
    superseded_intercepts = sum(
        1
        for e in entries
        if e.payload.get("revision_audit", {}).get("pruned_chunk_count", 0) > 0
    )
    acl_blocks = sum(1 for e in entries if e.verdict == "DENIED_BY_ACL")
    hazard_refusals = sum(1 for e in entries if e.verdict == "REFUSED_UNGROUNDED_HAZARD")
    return {
        "total_transcripts": len(entries),
        "verdict_counts": dict(verdict_counts),
        "reason_counts": dict(reason_counts),
        "cache_hits": cache_hits,
        "acl_block_count": acl_blocks,
        "hazard_refusal_count": hazard_refusals,
        "superseded_intercept_queries": superseded_intercepts,
    }
