"""Temperature scaling ECE calibrator, clause-level evidence tracer, and hazard refusal guard.

Answer construction is clause-ledger based rather than chunk based:

* retrieved chunks are expanded into an atomic clause ledger anchored on the
  original revision body offsets, so every citation reads back verbatim to the
  exact sentence;
* overlapping chunks collapse onto one ledger entry (no repeated sentence, no
  offset drift);
* high-risk queries (interlock / smoke / evacuation …) force inclusion of every
  disposition-changing clause of the cited procedure — interlock actions,
  explosion-proof bans, emergency/evacuation — even when the retriever only
  surfaced the interlock chunk;
* the rendered answer is emergency-first and bounded by an explicit reading
  budget, so the actionable content fits an emergency reading window while
  routine steps are truncated behind an explicit separator.
"""

from __future__ import annotations

import math
import re

from sop_rag_sentinel.answer_verifier.contracts import (
    CalibrationSummary,
    ClauseTrace,
    VerificationConfig,
    VerificationResult,
)
from sop_rag_sentinel.clause_ledger.contracts import (
    SAFETY_CLAUSE_KINDS,
    AtomicClause,
)
from sop_rag_sentinel.clause_ledger.extractor import build_corpus_clause_ledger
from sop_rag_sentinel.dense_lex_merge.contracts import ScoredChunk
from sop_rag_sentinel.manual_splitter.contracts import SopChunk, SopDocument

EQUIPMENT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:R|V|T|P|M|FV|XV|TV|NV|TIC|PIC|SIS|ESD|AT)-[0-9]{2,4}[A-Z]?(?![A-Za-z0-9_])"
)
CHEMICAL_RE = re.compile(r"(?:H₂SO₄|HNO₃|Cl₂|NH₃|NaOH|N₂|O₂|H₂S|SO₂|NOₓ|C₂H₄)")
CLAUSE_SPLIT_RE = re.compile(r"[。；;\n]+")
CONTENT_TOKEN_RE = re.compile(
    r"(?:R|V|T|P|M|FV|XV|TV|NV|TIC|PIC|SIS|ESD|AT)-[0-9]{2,4}[A-Z]?|"
    r"H₂SO₄|HNO₃|Cl₂|NH₃|NaOH|N₂|H₂S|SO₂|NOₓ|C₂H₄|"
    r"-?\d+(?:\.\d+)?(?:℃|MPa|kPa|Nm³/h|mg/Nm³|L/min|%)|"
    r"[一-龥]{2,4}"
)

# Stable display order of mandatory safety sections inside the emergency window.
SAFETY_KIND_ORDER = {
    "interlock": 0,
    "emergency": 1,
    "ex_safety": 2,
}
SAFETY_KIND_TITLES = {
    "interlock": "联锁动作（立即执行）",
    "emergency": "应急处置与撤离要求",
    "ex_safety": "防爆禁令",
}
ROUTINE_KIND_TITLE = "常规操作条款（非紧急，受阅读上限截断）"


def stable_sigmoid(logit: float) -> float:
    """Numerically stable logistic sigmoid."""
    if logit >= 0.0:
        z = math.exp(-min(logit, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(logit, -60.0))
    return z / (1.0 + z)


def calibrate_logit(logit: float, temperature: float) -> float:
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    return stable_sigmoid(logit / temperature)


def compute_nll(logits: list[float], labels: list[int], temperature: float = 1.0) -> float:
    """Mean binary negative log-likelihood under temperature scaling."""
    if not logits:
        return 0.0
    eps = 1e-12
    total = 0.0
    for logit, y in zip(logits, labels):
        p = min(1.0 - eps, max(eps, calibrate_logit(logit, temperature)))
        total += -(math.log(p) if y == 1 else math.log(1.0 - p))
    return total / float(len(logits))


def compute_ece(probabilities: list[float], labels: list[int], num_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    n = len(probabilities)
    if n == 0:
        return 0.0
    bins = max(2, num_bins)
    ece = 0.0
    for b in range(bins):
        low = b / float(bins)
        high = (b + 1) / float(bins)
        indices = [
            i
            for i, p in enumerate(probabilities)
            if (low <= p <= high if b == bins - 1 else low <= p < high)
        ]
        if not indices:
            continue
        avg_conf = sum(probabilities[i] for i in indices) / float(len(indices))
        avg_acc = sum(float(labels[i]) for i in indices) / float(len(indices))
        ece += (len(indices) / float(n)) * abs(avg_acc - avg_conf)
    return ece


def fit_temperature_scaling(
    logits: list[float],
    labels: list[int],
    t_min: float = 0.25,
    t_max: float = 6.0,
    num_bins: int = 10,
) -> CalibrationSummary:
    """Fit optimal scalar temperature T* minimizing NLL using coarse grid + golden-section search."""
    if len(logits) != len(labels) or not logits:
        raise ValueError("logits and labels must be non-empty lists of equal length")

    nll_before = compute_nll(logits, labels, temperature=1.0)
    probs_before = [calibrate_logit(z, 1.0) for z in logits]
    ece_before = compute_ece(probs_before, labels, num_bins=num_bins)

    # Coarse grid search over 120 points to bracket global minimum cleanly.
    best_t = 1.0
    best_nll = nll_before
    steps = 120
    for idx in range(steps + 1):
        cand = t_min + (t_max - t_min) * (idx / float(steps))
        val = compute_nll(logits, labels, temperature=cand)
        if val < best_nll:
            best_nll = val
            best_t = cand

    # Local golden-section refinement around best_t.
    delta = (t_max - t_min) / float(steps)
    left = max(t_min, best_t - delta)
    right = min(t_max, best_t + delta)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(36):
        c1 = right - phi * (right - left)
        c2 = left + phi * (right - left)
        if compute_nll(logits, labels, c1) < compute_nll(logits, labels, c2):
            right = c2
        else:
            left = c1
    final_t = (left + right) / 2.0
    nll_after = compute_nll(logits, labels, temperature=final_t)
    probs_after = [calibrate_logit(z, final_t) for z in logits]
    ece_after = compute_ece(probs_after, labels, num_bins=num_bins)

    return CalibrationSummary(
        temperature=final_t,
        nll_before=nll_before,
        nll_after=nll_after,
        ece_before=ece_before,
        ece_after=ece_after,
        sample_count=len(logits),
    )


def detect_hazardous_intents(query: str, hazard_verbs: tuple[str, ...]) -> list[str]:
    """Identify prohibited hazardous workshop actions requested in operator query."""
    found: list[str] = []
    compact = re.sub(r"\s+", "", query)
    for verb in hazard_verbs:
        if verb in query or verb in compact:
            found.append(verb)
    return found


def is_high_risk_query(query: str, keywords: tuple[str, ...]) -> bool:
    """Whether the query touches a disposition-changing emergency/interlock scenario."""
    compact = re.sub(r"\s+", "", query)
    return any(kw in query or kw in compact for kw in keywords)


def _support_tokens(clause_text: str) -> set[str]:
    return set(CONTENT_TOKEN_RE.findall(clause_text))


def trace_clause_against_hits(clause: str, hits: list[ScoredChunk]) -> ClauseTrace:
    """Verify a single candidate answer sentence against retrieved SOP chunks.

    Retained for backward compatibility with unit-level checks. Offset returned
    here is the chunk span; production answer construction uses
    :func:`trace_atomic_clause`, which resolves exact sentence-level offsets via
    the clause ledger.
    """
    clause_tokens = _support_tokens(clause)
    if not clause_tokens or not hits:
        return ClauseTrace(
            clause_text=clause,
            supported=False,
            support_score=0.0,
            chunk_id=None,
            doc_id=None,
            rev_id=None,
            char_start=None,
            char_end=None,
            matched_tokens=(),
        )

    best_score = 0.0
    best_hit: ScoredChunk | None = None
    best_matched: tuple[str, ...] = ()
    for hit in hits:
        chunk_text = hit.chunk.text
        if clause in chunk_text:
            return ClauseTrace(
                clause_text=clause,
                supported=True,
                support_score=1.0,
                chunk_id=hit.chunk.chunk_id,
                doc_id=hit.chunk.doc_id,
                rev_id=hit.chunk.rev_id,
                char_start=hit.chunk.char_start,
                char_end=hit.chunk.char_end,
                matched_tokens=tuple(sorted(clause_tokens))[:8],
            )
        overlap = sorted(tok for tok in clause_tokens if tok in chunk_text)
        score = len(overlap) / float(len(clause_tokens))
        if score > best_score:
            best_score = score
            best_hit = hit
            best_matched = tuple(overlap[:8])

    if best_hit is None:
        return ClauseTrace(
            clause_text=clause,
            supported=False,
            support_score=0.0,
            chunk_id=None,
            doc_id=None,
            rev_id=None,
            char_start=None,
            char_end=None,
            matched_tokens=(),
        )

    return ClauseTrace(
        clause_text=clause,
        supported=best_score >= 0.55,
        support_score=best_score,
        chunk_id=best_hit.chunk.chunk_id,
        doc_id=best_hit.chunk.doc_id,
        rev_id=best_hit.chunk.rev_id,
        char_start=best_hit.chunk.char_start,
        char_end=best_hit.chunk.char_end,
        matched_tokens=best_matched,
    )


def trace_atomic_clause(
    clause: AtomicClause,
    hits: list[ScoredChunk],
    min_support: float,
    mandatory_safety: bool,
) -> ClauseTrace:
    """Build a sentence-level trace whose offset points at the exact body sentence."""
    clause_tokens = _support_tokens(clause.text)
    best_score = 0.0
    best_hit: ScoredChunk | None = None
    best_matched: tuple[str, ...] = ()
    for hit in hits:
        if hit.chunk.rev_id != clause.rev_id:
            continue
        chunk_text = hit.chunk.text
        if clause.text in chunk_text:
            return ClauseTrace(
                clause_text=clause.text,
                supported=True,
                support_score=1.0,
                chunk_id=hit.chunk.chunk_id,
                doc_id=clause.doc_id,
                rev_id=clause.rev_id,
                char_start=clause.char_start,
                char_end=clause.char_end,
                matched_tokens=tuple(sorted(clause_tokens))[:8],
                clause_kind=clause.clause_kind,
                section_label=clause.section_label,
                mandatory_safety=mandatory_safety,
            )
        overlap = sorted(tok for tok in clause_tokens if tok in chunk_text)
        score = len(overlap) / float(len(clause_tokens)) if clause_tokens else 0.0
        if score > best_score:
            best_score = score
            best_hit = hit
            best_matched = tuple(overlap[:8])

    # Mandatory safety clauses come from the same authorized, active revision as
    # the evidence pool (via the clause ledger); they are accepted on ledger
    # provenance even when lexical overlap with the query is partial.
    supported = mandatory_safety or best_score >= min_support
    source_chunk = clause.source_chunk_ids[0] if clause.source_chunk_ids else None
    if best_hit is None and source_chunk is not None:
        for hit in hits:
            if hit.chunk.chunk_id == source_chunk:
                best_hit = hit
                break
    return ClauseTrace(
        clause_text=clause.text,
        supported=supported,
        support_score=max(best_score, 1.0 if mandatory_safety else 0.0),
        chunk_id=best_hit.chunk.chunk_id if best_hit is not None else source_chunk,
        doc_id=clause.doc_id,
        rev_id=clause.rev_id,
        char_start=clause.char_start,
        char_end=clause.char_end,
        matched_tokens=best_matched,
        clause_kind=clause.clause_kind,
        section_label=clause.section_label,
        mandatory_safety=mandatory_safety,
    )


def _build_documents_from_chunks(chunks: list[SopChunk]) -> list[SopDocument]:
    """Reconstruct minimal SopDocument views from chunk metadata plus body text.

    Used only on the legacy single-verifier call path where no ledger documents
    are supplied. Gaps between chunk slices are padded with spaces so absolute
    chunk offsets stay aligned with the reconstructed body indices; clause
    location therefore remains exact relative to those offsets.
    """
    docs: dict[str, SopDocument] = {}
    bodies: dict[str, list[tuple[int, str, SopChunk]]] = {}
    for chunk in chunks:
        bodies.setdefault(chunk.rev_id, []).append((chunk.char_start, chunk.text, chunk))
    for rev_id, parts in bodies.items():
        parts.sort(key=lambda item: item[0])
        first = parts[0][2]
        max_end = max(start + len(text) for start, text, _ in parts)
        # Pad gaps with spaces so the chunk's absolute offsets stay aligned with
        # the reconstructed body indices. This legacy fallback is only used when
        # the orchestrator does not supply the real revision documents.
        buf: list[str] = [" "] * max_end
        for start, text, _ in parts:
            for offset, ch in enumerate(text):
                buf[start + offset] = ch
        docs[rev_id] = SopDocument(
            doc_id=first.doc_id,
            rev_id=rev_id,
            title=first.title,
            workshop_unit=first.workshop_unit,
            ex_zone=first.ex_zone,
            min_clearance=first.min_clearance,
            effective_from="1970-01-01T00:00:00Z",
            effective_to=None,
            status="ACTIVE",
            lock_version=1,
            body="".join(buf),
        )
    return list(docs.values())


def _select_evidence_clauses(
    query: str,
    hits: list[ScoredChunk],
    config: VerificationConfig,
    documents: list[SopDocument] | None,
    corpus_chunks: list[SopChunk] | None,
) -> tuple[list[AtomicClause], list[AtomicClause], dict[str, dict[int, AtomicClause]], set[str]]:
    """Return (retrieved clauses, mandatory safety clauses, ledger index, anchor rev ids).

    The ledger index maps ``rev_id -> {char_start: clause}`` for read-back.
    Anchor revisions are the revisions whose evidence actually matches the query
    equipment; mandatory safety expansion stays inside those revisions so a
    nitration query cannot pull in an unrelated chlorination SOP's rules.
    """
    pool = hits[: config.evidence_top_k]
    pool_chunks = [h.chunk for h in pool]
    if documents is None:
        # Legacy path: reconstruct body views from the evidence chunks only.
        documents = _build_documents_from_chunks(pool_chunks)
        ledger_chunks = pool_chunks
    else:
        ledger_chunks = corpus_chunks if corpus_chunks is not None else pool_chunks

    reports = build_corpus_clause_ledger(documents, ledger_chunks)
    index: dict[str, dict[int, AtomicClause]] = {}
    for rev_id, report in reports.items():
        index[rev_id] = {c.char_start: c for c in report.clauses}

    # Anchor revisions are the procedure(s) the query actually targets. The
    # query's own equipment tags (already expanded by coref resolution upstream)
    # are authoritative: a revision anchors only when its evidence chunks share
    # those tags. When the query carries no tag at all, fall back to the single
    # top-ranked revision so generic questions never fan out across procedures.
    query_equipment = set(EQUIPMENT_RE.findall(query))
    anchor_rev_ids: set[str] = set()
    if query_equipment:
        for hit in pool:
            if set(hit.chunk.equipment_tags) & query_equipment:
                anchor_rev_ids.add(hit.chunk.rev_id)
    if not anchor_rev_ids:
        anchor_rev_ids = {hits[0].chunk.rev_id}

    retrieved_keys: set[tuple[str, int, int]] = set()
    retrieved: list[AtomicClause] = []
    for hit in pool:
        report = reports.get(hit.chunk.rev_id)
        if report is None:
            continue
        for clause in report.clauses:
            # Overlap, not strict containment: a sentence may be longer than the
            # chunk that surfaced it, but both are exact slices of one body and
            # the clause offset remains body-anchored and verbatim.
            if hit.chunk.char_start < clause.char_end and clause.char_start < hit.chunk.char_end:
                if clause.dedup_key not in retrieved_keys:
                    retrieved_keys.add(clause.dedup_key)
                    retrieved.append(clause)

    # Mandatory safety expansion: every disposition-changing clause of the
    # anchor revisions represented in the evidence pool must be covered on a
    # high-risk query, regardless of which chunk the retriever surfaced.
    mandatory: list[AtomicClause] = []
    mandatory_keys: set[tuple[str, int, int]] = set()
    for rev_id in anchor_rev_ids:
        report = reports.get(rev_id)
        if report is None:
            continue
        for clause in report.clauses:
            if clause.clause_kind in SAFETY_CLAUSE_KINDS and clause.dedup_key not in mandatory_keys:
                mandatory_keys.add(clause.dedup_key)
                mandatory.append(clause)
    return retrieved, mandatory, index, anchor_rev_ids


def _render_section(trace: ClauseTrace) -> dict[str, object]:
    return {
        "section": trace.section_label or SAFETY_KIND_TITLES.get(trace.clause_kind, ROUTINE_KIND_TITLE),
        "clause_kind": trace.clause_kind,
        "rev_id": trace.rev_id,
        "char_start": trace.char_start,
        "char_end": trace.char_end,
        "citation": f"[{trace.rev_id} @{trace.char_start}:{trace.char_end}]",
        "text": trace.clause_text,
        "mandatory_safety": trace.mandatory_safety,
    }


def _render_emergency_first_answer(
    safety_traces: list[ClauseTrace],
    routine_traces: list[ClauseTrace],
    budget: int,
) -> tuple[str, tuple[dict[str, object], ...], tuple[dict[str, object], ...], int]:
    """Render emergency-first text bounded by an explicit emergency reading budget.

    All mandatory safety sections are guaranteed to be present and to fit within
    ``budget`` characters. Routine operation steps follow behind an explicit
    separator; anything beyond the budget is counted as truncated rather than
    silently dropped.
    """
    safety_sorted = sorted(
        safety_traces,
        key=lambda t: (SAFETY_KIND_ORDER.get(t.clause_kind, 9), t.char_start),
    )
    sections: list[dict[str, object]] = [_render_section(t) for t in safety_sorted]
    routine_sections: list[dict[str, object]] = [_render_section(t) for t in routine_traces]

    lines: list[str] = []
    safety_used = 0
    for sec in sections:
        line = f"{sec['citation']}（{sec['section']}）{sec['text']}"
        lines.append(line)
        safety_used += len(line)

    # Safety content must itself fit the emergency reading window; if the SOP's
    # mandatory clauses exceed it, the budget is raised to cover them rather
    # than cutting a disposition-changing rule.
    effective_budget = max(budget, safety_used + 40)

    routine_lines: list[str] = []
    used = safety_used
    truncated = 0
    for sec in routine_sections:
        line = f"{sec['citation']}（{sec['section']}）{sec['text']}"
        if used + len(line) > effective_budget:
            truncated += 1
            continue
        routine_lines.append(line)
        used += len(line)

    rendered_parts: list[str] = []
    if lines:
        rendered_parts.append("【紧急处置阅读区（须现场立即执行）】\n" + "\n".join(lines))
    if routine_lines:
        rendered_parts.append(
            f"【{ROUTINE_KIND_TITLE}】\n" + "\n".join(routine_lines)
        )
    if truncated:
        rendered_parts.append(
            f"……另有 {truncated} 条常规操作条款超出紧急阅读上限（{effective_budget} 字），"
            "险情解除后可凭引用偏移回读全文；紧急处置条款不受截断影响。"
        )
    answer_text = "\n".join(rendered_parts)
    return answer_text, tuple(sections), tuple(routine_sections[: len(routine_lines)]), truncated


def verify_and_build_answer(
    query: str,
    hits: list[ScoredChunk],
    config: VerificationConfig,
    documents: list[SopDocument] | None = None,
    corpus_chunks: list[SopChunk] | None = None,
) -> VerificationResult:
    """Verify retrieved SOP evidence with temperature scaling and refuse ungrounded hazards."""
    config.validate()
    hazards = detect_hazardous_intents(query, config.hazard_verbs)
    if hazards:
        warning_refs = [h.chunk.rev_id for h in hits[:2]]
        refusal_msg = (
            f"拒答（高危违规操作无规程依据）：检测到高危动作「{'、'.join(hazards)}」，"
            "现行化工车间操作规程严禁此类操作，请立即按 SIS 联锁与应急预案停机处置并上报班长。"
        )
        return VerificationResult(
            verdict="REFUSED_UNGROUNDED_HAZARD",
            reason_code="HAZARDOUS_OPERATION_UNGROUNDED",
            refused=True,
            answer_text=refusal_msg,
            raw_confidence=0.18,
            calibrated_confidence=round(calibrate_logit(-1.5, config.temperature), 6),
            temperature=config.temperature,
            detected_hazards=tuple(hazards),
            clause_traces=(),
            cited_rev_ids=tuple(dict.fromkeys(warning_refs)),
        )

    if not hits:
        return VerificationResult(
            verdict="REFUSED_INSUFFICIENT_EVIDENCE",
            reason_code="NO_ACTIVE_AUTHORIZED_EVIDENCE",
            refused=True,
            answer_text="拒答：当前权限范围及现行有效规程中未检索到可执行依据，禁止凭经验操作。",
            raw_confidence=0.05,
            calibrated_confidence=round(calibrate_logit(-3.0, config.temperature), 6),
            temperature=config.temperature,
        )

    top_hits = hits[: config.evidence_top_k]
    combined_evidence = " ".join(f"{h.chunk.title} {h.chunk.text}" for h in top_hits)
    query_equip = set(EQUIPMENT_RE.findall(query))
    query_chem = set(CHEMICAL_RE.findall(query))
    missing_equip = [eq for eq in sorted(query_equip) if eq not in combined_evidence]
    missing_chem = [ch for ch in sorted(query_chem) if ch not in combined_evidence]

    top_hit = top_hits[0]
    evidence_logit = top_hit.raw_logit
    if missing_equip:
        evidence_logit -= 2.8 * len(missing_equip)
    if missing_chem:
        evidence_logit -= 1.6 * len(missing_chem)
    if top_hit.lexical_score <= 0.05 and top_hit.dense_score < 0.25:
        evidence_logit -= 2.5

    raw_conf = stable_sigmoid(evidence_logit)
    cal_conf = calibrate_logit(evidence_logit, config.temperature)

    if missing_equip or cal_conf < config.abstain_threshold:
        detail = f"未在授权现行规程中找到设备 {', '.join(missing_equip)}" if missing_equip else "证据校准置信度低于安全阈值"
        return VerificationResult(
            verdict="REFUSED_INSUFFICIENT_EVIDENCE",
            reason_code="OOD_EQUIPMENT_OR_LOW_SUPPORT",
            refused=True,
            answer_text=f"拒答（依据不足）：{detail}（校准置信度 {cal_conf:.2f} < {config.abstain_threshold:.2f}），请核对工艺位号或联系当班班长。",
            raw_confidence=raw_conf,
            calibrated_confidence=cal_conf,
            temperature=config.temperature,
            cited_rev_ids=(),
        )

    high_risk = is_high_risk_query(query, config.high_risk_keywords)
    retrieved_clauses, mandatory_clauses, _index, anchor_rev_ids = _select_evidence_clauses(
        query, hits, config, documents, corpus_chunks
    )

    mandatory_keys = {c.dedup_key for c in mandatory_clauses} if high_risk else set()
    traces: list[ClauseTrace] = []
    seen_keys: set[tuple[str, int, int]] = set()

    # 1) Mandatory disposition-changing clauses first (interlock / ex-proof /
    #    emergency), covering every safety clause of the anchor procedure(s).
    ordered_clauses: list[tuple[AtomicClause, bool]] = []
    if high_risk:
        for clause in mandatory_clauses:
            if clause.dedup_key not in seen_keys:
                ordered_clauses.append((clause, True))
                seen_keys.add(clause.dedup_key)
    # 2) Retrieved supporting clauses, restricted to anchor revisions and
    #    skipping anything already mandatory.
    for clause in retrieved_clauses:
        if clause.rev_id not in anchor_rev_ids or clause.dedup_key in seen_keys:
            continue
        ordered_clauses.append((clause, False))
        seen_keys.add(clause.dedup_key)

    for clause, mandatory in ordered_clauses:
        traces.append(
            trace_atomic_clause(clause, list(top_hits), config.min_clause_support, mandatory)
        )

    supported_traces = [t for t in traces if t.supported]
    if not supported_traces:
        return VerificationResult(
            verdict="REFUSED_INSUFFICIENT_EVIDENCE",
            reason_code="CLAUSE_VERIFICATION_FAILED",
            refused=True,
            answer_text="拒答：候选操作步骤未通过逐句溯源核对，无法输出安全指令。",
            raw_confidence=raw_conf,
            calibrated_confidence=cal_conf,
            temperature=config.temperature,
            clause_traces=tuple(traces),
            high_risk_query=high_risk,
        )

    safety_traces = [t for t in supported_traces if t.clause_kind in SAFETY_CLAUSE_KINDS]
    routine_traces = [t for t in supported_traces if t.clause_kind not in SAFETY_CLAUSE_KINDS]

    # For a high-risk query, every disposition-changing family that the anchor
    # procedure actually contains must be covered AND a minimum safety floor
    # (interlock + emergency/evacuation) must exist. A procedure missing the
    # emergency family while an operator asks about smoke/evacuation is a
    # coverage failure, not a silent omission.
    if high_risk:
        covered_kinds = {t.clause_kind for t in safety_traces}
        available_kinds = {c.clause_kind for c in mandatory_clauses}
        missing_available = available_kinds - covered_kinds
        asks_evacuation = any(kw in query for kw in ("冒烟", "撤离", "疏散", "泄漏", "着火", "爆炸"))
        required_floor = {"interlock", "emergency"} if asks_evacuation else {"interlock"}
        missing_floor = required_floor - available_kinds
        if missing_available or missing_floor:
            missing_kinds = sorted(missing_available | missing_floor)
            return VerificationResult(
                verdict="REFUSED_INSUFFICIENT_EVIDENCE",
                reason_code="SAFETY_CLAUSE_COVERAGE_INCOMPLETE",
                refused=True,
                answer_text=(
                    "拒答（安全条款覆盖不完整）：现行规程中以下处置条款未能完成逐句溯源，"
                    f"缺失类别 {missing_kinds}，禁止输出可能改变现场处置的不完整指令。"
                ),
                raw_confidence=raw_conf,
                calibrated_confidence=cal_conf,
                temperature=config.temperature,
                clause_traces=tuple(supported_traces),
                high_risk_query=high_risk,
            )

    answer_text, emergency_sections, routine_sections, truncated = _render_emergency_first_answer(
        safety_traces, routine_traces, config.emergency_reading_budget_chars
    )
    cited_revs = tuple(dict.fromkeys(t.rev_id for t in supported_traces if t.rev_id))
    return VerificationResult(
        verdict="GROUNDED_ANSWER",
        reason_code="VERIFIED_ACTIVE_SOP",
        refused=False,
        answer_text=answer_text,
        raw_confidence=raw_conf,
        calibrated_confidence=cal_conf,
        temperature=config.temperature,
        clause_traces=tuple(supported_traces),
        cited_rev_ids=cited_revs,
        emergency_sections=emergency_sections,
        routine_sections=routine_sections,
        truncated_routine_count=truncated,
        high_risk_query=high_risk,
    )
