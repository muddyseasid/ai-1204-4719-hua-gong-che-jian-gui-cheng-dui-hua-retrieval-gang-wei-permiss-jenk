"""Service facade coordinating M1-M6 retrieval pipeline with tamper-evident safety transcripts."""

from __future__ import annotations

import re
from typing import Any

from sop_rag_sentinel.answer_verifier.contracts import VerificationResult
from sop_rag_sentinel.answer_verifier.service import AnswerVerifierService
from sop_rag_sentinel.core.sop_ledger import SopLedger
from sop_rag_sentinel.coref_resolver.service import CorefResolverService
from sop_rag_sentinel.dense_lex_merge.service import DenseLexMergeService
from sop_rag_sentinel.manual_splitter.contracts import SopChunk, SopDocument
from sop_rag_sentinel.manual_splitter.service import ManualSplitterService
from sop_rag_sentinel.role_gatekeeper.contracts import ClearanceDecision
from sop_rag_sentinel.role_gatekeeper.service import RoleGatekeeperService
from sop_rag_sentinel.safety_transcript.audit_recorder import (
    build_transcript_payload,
    make_transcript_id,
    summarize_transcripts,
    verify_transcript_chain,
)
from sop_rag_sentinel.safety_transcript.contracts import (
    ChainVerificationReport,
    SafetyTranscriptEntry,
    ShiftQueryRequest,
    ShiftQueryResponse,
)
from sop_rag_sentinel.superseded_prune.service import SupersededPruneService

QUERY_ENTITY_RE = re.compile(
    r"(?:R|V|T|P|M|FV|XV|TV|NV|TIC|PIC|SIS|ESD|AT)-[0-9]{2,4}[A-Z]?|"
    r"H₂SO₄|HNO₃|Cl₂|NH₃|硝化釜|氯化釜|氯化反应釜|稀释槽|吸收塔"
)


class SafetyTranscriptService:
    """Orchestrates end-to-end SOP conversational retrieval and persists safety transcripts."""

    def __init__(self, ledger: SopLedger) -> None:
        self.ledger = ledger
        self.splitter = ManualSplitterService.from_config(ledger.config)
        self.coref = CorefResolverService.from_policy(ledger.config)
        self.gatekeeper = RoleGatekeeperService(ledger)
        self.pruner = SupersededPruneService(ledger)
        self.ranker = DenseLexMergeService.from_policy(ledger.config)
        self.verifier = AnswerVerifierService.from_policy(ledger.config)

    @staticmethod
    def _find_targeted_denied_decision(
        rewritten_query: str,
        authorized_chunks: tuple[SopChunk, ...],
        denied_decisions: tuple[ClearanceDecision, ...],
        all_chunks_by_id: dict[str, SopChunk],
    ) -> ClearanceDecision | None:
        """Detect when the query explicitly targets equipment/units blocked by ACL."""
        if not denied_decisions:
            return None
        if not authorized_chunks:
            return max(denied_decisions, key=lambda d: (d.priority, d.reason_code))

        query_targets = set(QUERY_ENTITY_RE.findall(rewritten_query))
        if not query_targets:
            return None
        auth_corpus = " ".join(f"{c.title} {c.text}" for c in authorized_chunks)
        missing_in_auth = [tok for tok in query_targets if tok not in auth_corpus]
        if not missing_in_auth:
            return None

        matching_denied: list[ClearanceDecision] = []
        for decision in denied_decisions:
            chunk = all_chunks_by_id.get(decision.chunk_id)
            if chunk is None:
                continue
            haystack = f"{chunk.title} {chunk.text}"
            if any(tok in haystack for tok in missing_in_auth):
                matching_denied.append(decision)
        if not matching_denied:
            return None
        return max(matching_denied, key=lambda d: (d.priority, d.reason_code))

    def ask_shift_question(self, request: ShiftQueryRequest) -> ShiftQueryResponse:
        coref_res = self.coref.resolve(request.query, list(request.history))
        rewritten = coref_res.rewritten_query
        acl_digest = self.gatekeeper.operator_context_digest(request.operator_id)

        cache_key, epoch_digest, cached = self.pruner.lookup_cache(
            rewritten_query=rewritten,
            operator_id=request.operator_id,
            acl_context_digest=acl_digest,
            query_time=request.query_time,
        )
        if cached is not None:
            return self._record_and_return(
                request=request,
                rewritten_query=rewritten,
                epoch_digest=epoch_digest,
                cache_hit=True,
                cached_payload=cached,
            )

        revisions = self.ledger.list_revisions()
        all_chunks = self.splitter.split_corpus(revisions)
        chunks_by_id = {c.chunk_id: c for c in all_chunks}

        gate_result = self.gatekeeper.filter_chunks_for_operator(request.operator_id, all_chunks)
        targeted_deny = self._find_targeted_denied_decision(
            rewritten_query=rewritten,
            authorized_chunks=gate_result.authorized_chunks,
            denied_decisions=gate_result.denied_decisions,
            all_chunks_by_id=chunks_by_id,
        )

        prune_result = self.pruner.prune_chunks(list(gate_result.authorized_chunks), request.query_time)

        if targeted_deny is not None:
            verification = VerificationResult(
                verdict="DENIED_BY_ACL",
                reason_code=targeted_deny.reason_code,
                refused=True,
                answer_text=(
                    f"权限拦截（{targeted_deny.reason_code}）：操作员 {request.operator_id} "
                    f"无权访问工段 {targeted_deny.workshop_unit}（防爆区 {targeted_deny.ex_zone}）规程，"
                    f"命中规则 {targeted_deny.matched_rule_id}（优先级 {targeted_deny.priority}）。"
                ),
                raw_confidence=1.0,
                calibrated_confidence=1.0,
                temperature=self.verifier.config.temperature,
                cited_rev_ids=(),
            )
        else:
            retrieval = self.ranker.retrieve(rewritten, list(prune_result.active_chunks))
            # Clause ledger needs the original revision bodies so every citation
            # offset can be read back verbatim, plus the full active authorized
            # corpus so mandatory sibling safety clauses (ex-proof/evacuation)
            # can be expanded even when the retriever only surfaced interlock.
            # Documents are restricted to revisions present in the ACL-passed,
            # time-valid active chunk set: no denied or superseded clause can
            # enter the answer through this path.
            active_rev_ids = {c.rev_id for c in prune_result.active_chunks}
            ledger_documents = [
                SopDocument.from_record(rev)
                for rev in revisions
                if rev.get("status") == "ACTIVE" and rev["rev_id"] in active_rev_ids
            ]
            verification = self.verifier.verify(
                rewritten,
                list(retrieval.hits),
                documents=ledger_documents,
                corpus_chunks=list(prune_result.active_chunks),
            )

        payload = build_transcript_payload(
            coref_dict=coref_res.to_dict(),
            acl_summary=gate_result.to_summary(),
            prune_summary=prune_result.to_summary(),
            verification_dict=verification.to_dict(),
            denied_chunk_samples=[d.to_dict() for d in gate_result.denied_decisions[:6]],
            pruned_chunk_samples=[p.to_dict() for p in prune_result.pruned_records[:6]],
        )
        cacheable = {
            "verdict": verification.verdict,
            "reason_code": verification.reason_code,
            "refused": verification.refused,
            "answer_text": verification.answer_text,
            "calibrated_confidence": verification.calibrated_confidence,
            "cited_rev_ids": list(verification.cited_rev_ids),
            "acl_blocked_count": len(gate_result.denied_decisions),
            "superseded_pruned_rev_ids": sorted({p.rev_id for p in prune_result.pruned_records}),
            "clause_traces": [c.to_dict() for c in verification.clause_traces],
            "emergency_sections": [dict(s) for s in verification.emergency_sections],
            "routine_sections": [dict(s) for s in verification.routine_sections],
            "truncated_routine_count": verification.truncated_routine_count,
            "high_risk_query": verification.high_risk_query,
            "audit_payload": payload,
        }
        self.pruner.store_cache(
            cache_key=cache_key,
            rewritten_query=rewritten,
            operator_id=request.operator_id,
            policy_epoch_digest=epoch_digest,
            payload=cacheable,
        )
        return self._record_and_return(
            request=request,
            rewritten_query=rewritten,
            epoch_digest=epoch_digest,
            cache_hit=False,
            cached_payload=cacheable,
        )

    def _record_and_return(
        self,
        request: ShiftQueryRequest,
        rewritten_query: str,
        epoch_digest: str,
        cache_hit: bool,
        cached_payload: dict[str, Any],
    ) -> ShiftQueryResponse:
        transcript_id = make_transcript_id(request.session_id)
        stored = self.ledger.append_transcript(
            {
                "transcript_id": transcript_id,
                "session_id": request.session_id,
                "operator_id": request.operator_id,
                "query_text": request.query,
                "rewritten_query": rewritten_query,
                "verdict": cached_payload["verdict"],
                "reason_code": cached_payload["reason_code"],
                "policy_epoch_digest": epoch_digest,
                "cache_hit": cache_hit,
                "calibrated_confidence": float(cached_payload["calibrated_confidence"]),
                "payload": cached_payload["audit_payload"],
            }
        )
        return ShiftQueryResponse(
            transcript_id=transcript_id,
            session_id=request.session_id,
            operator_id=request.operator_id,
            original_query=request.query,
            rewritten_query=rewritten_query,
            verdict=str(cached_payload["verdict"]),
            reason_code=str(cached_payload["reason_code"]),
            refused=bool(cached_payload["refused"]),
            answer_text=str(cached_payload["answer_text"]),
            calibrated_confidence=float(cached_payload["calibrated_confidence"]),
            cache_hit=cache_hit,
            policy_epoch_digest=epoch_digest,
            cited_rev_ids=tuple(cached_payload.get("cited_rev_ids", [])),
            acl_blocked_count=int(cached_payload.get("acl_blocked_count", 0)),
            superseded_pruned_rev_ids=tuple(cached_payload.get("superseded_pruned_rev_ids", [])),
            clause_traces=tuple(cached_payload.get("clause_traces", [])),
            record_hash=str(stored["record_hash"]),
            emergency_sections=tuple(cached_payload.get("emergency_sections", [])),
            routine_sections=tuple(cached_payload.get("routine_sections", [])),
            truncated_routine_count=int(cached_payload.get("truncated_routine_count", 0)),
            high_risk_query=bool(cached_payload.get("high_risk_query", False)),
        )

    def list_transcripts(self, limit: int = 50, session_id: str | None = None) -> list[SafetyTranscriptEntry]:
        rows = self.ledger.list_transcripts(limit=limit, session_id=session_id)
        return [
            SafetyTranscriptEntry(
                transcript_id=r["transcript_id"],
                session_id=r["session_id"],
                operator_id=r["operator_id"],
                query_text=r["query_text"],
                rewritten_query=r["rewritten_query"],
                verdict=r["verdict"],
                reason_code=r["reason_code"],
                policy_epoch_digest=r["policy_epoch_digest"],
                cache_hit=bool(r["cache_hit"]),
                calibrated_confidence=float(r["calibrated_confidence"]),
                prev_hash=r["prev_hash"],
                record_hash=r["record_hash"],
                created_at=r["created_at"],
                payload=r["payload"],
            )
            for r in rows
        ]

    def verify_audit_chain(self) -> ChainVerificationReport:
        rows_desc = self.ledger.list_transcripts(limit=10000)
        chronological = list(reversed(rows_desc))
        return verify_transcript_chain(chronological)

    def audit_summary(self, limit: int = 200) -> dict[str, Any]:
        entries = self.list_transcripts(limit=limit)
        chain = self.verify_audit_chain()
        summary = summarize_transcripts(entries)
        summary["chain_intact"] = chain.intact
        summary["cache_stats"] = self.ledger.cache_stats()
        summary["policy_epoch_digest"] = self.ledger.compute_policy_epoch_digest()
        return summary
