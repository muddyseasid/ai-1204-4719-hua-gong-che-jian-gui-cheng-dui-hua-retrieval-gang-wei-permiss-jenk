"""Temperature scaling ECE calibrator, sentence evidence tracer, and hazard refusal guard."""

from __future__ import annotations

import math
import re

from sop_rag_sentinel.answer_verifier.contracts import (
    CalibrationSummary,
    ClauseTrace,
    VerificationConfig,
    VerificationResult,
)
from sop_rag_sentinel.dense_lex_merge.contracts import ScoredChunk

EQUIPMENT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:R|V|T|P|M|FV|XV|TV|NV|TIC|PIC|SIS|ESD|AT)-[0-9]{2,4}[A-Z]?(?![A-Za-z0-9_])"
)
CHEMICAL_RE = re.compile(r"(?:H₂SO₄|HNO₃|Cl₂|NH₃|NaOH|N₂|O₂|H₂S|SO₂|NOₓ|C₂H₄)")
CLAUSE_SPLIT_RE = re.compile(r"[。；;\n]+")
CONTENT_TOKEN_RE = re.compile(
    r"(?:R|V|T|P|M|FV|XV|TV|NV|TIC|PIC|SIS|ESD|AT)-[0-9]{2,4}[A-Z]?|"
    r"H₂SO₄|HNO₃|Cl₂|NH₃|NaOH|N₂|H₂S|SO₂|NOₓ|C₂H₄|"
    r"-?\d+(?:\.\d+)?(?:℃|MPa|kPa|Nm³/h|mg/Nm³|L/min|%)|"
    r"[\u4e00-\u9fa5]{2,4}"
)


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


def trace_clause_against_hits(clause: str, hits: list[ScoredChunk]) -> ClauseTrace:
    """Verify a single candidate answer sentence against retrieved SOP chunks."""
    clause_tokens = set(CONTENT_TOKEN_RE.findall(clause))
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


def verify_and_build_answer(
    query: str,
    hits: list[ScoredChunk],
    config: VerificationConfig,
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

    top_hits = hits[:2]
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

    # Extract atomic grounded operational clauses verbatim from top retrieved SOP chunks.
    candidate_clauses: list[str] = []
    for hit in top_hits:
        parts = [p.strip() for p in CLAUSE_SPLIT_RE.split(hit.chunk.text) if len(p.strip()) >= 8]
        for part in parts[:2]:
            if part not in candidate_clauses:
                candidate_clauses.append(part)

    traces = [trace_clause_against_hits(clause, list(top_hits)) for clause in candidate_clauses]
    supported_traces = [t for t in traces if t.supported and t.support_score >= config.min_clause_support]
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
        )

    cited_revs = tuple(dict.fromkeys(t.rev_id for t in supported_traces if t.rev_id))
    answer_lines = [
        f"[{t.rev_id} @{t.char_start}:{t.char_end}] {t.clause_text}"
        for t in supported_traces
    ]
    return VerificationResult(
        verdict="GROUNDED_ANSWER",
        reason_code="VERIFIED_ACTIVE_SOP",
        refused=False,
        answer_text="；".join(answer_lines),
        raw_confidence=raw_conf,
        calibrated_confidence=cal_conf,
        temperature=config.temperature,
        clause_traces=tuple(supported_traces),
        cited_rev_ids=cited_revs,
    )
