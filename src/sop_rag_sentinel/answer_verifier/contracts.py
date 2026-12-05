"""Data contracts for temperature scaling calibration, clause tracing, and hazard refusal."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class VerificationConfig:
    """Thresholds and hazard rules governing calibrated SOP answer verification."""

    temperature: float = 1.85
    abstain_threshold: float = 0.62
    min_clause_support: float = 0.55
    ece_bins: int = 10
    # How many retrieved chunks feed the evidence pool (the old hard-coded 2
    # dropped the explosion-proof/evacuation siblings of interlock chunks).
    evidence_top_k: int = 5
    # Hard reading budget for the emergency-first answer section. Mandatory
    # safety clauses always fit inside this budget; routine steps are truncated
    # rather than allowed to push emergency content out of the readable window.
    emergency_reading_budget_chars: int = 420
    high_risk_keywords: tuple[str, ...] = (
        "联锁",
        "超温",
        "超压",
        "冒烟",
        "黄烟",
        "泄漏",
        "着火",
        "爆炸",
        "急停",
        "SIS",
        "ESD",
        "切断",
        "撤离",
        "疏散",
    )
    hazard_verbs: tuple[str, ...] = (
        "短接联锁",
        "旁路急停",
        "强行开阀",
        "关闭泄压阀",
        "超温运行",
        "超压投料",
        "拆除防爆罩",
        "直接混合",
        "解除SIS",
        "屏蔽报警",
    )

    def validate(self) -> None:
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if not (0.0 < self.abstain_threshold < 1.0):
            raise ValueError(f"abstain_threshold must be in (0, 1), got {self.abstain_threshold}")
        if self.evidence_top_k < 1:
            raise ValueError(f"evidence_top_k must be >= 1, got {self.evidence_top_k}")
        if self.emergency_reading_budget_chars < 80:
            raise ValueError(
                "emergency_reading_budget_chars must be >= 80, got "
                f"{self.emergency_reading_budget_chars}"
            )


@dataclass(frozen=True)
class CalibrationSummary:
    """Before/after metrics from fitting temperature scaling on validation logits."""

    temperature: float
    nll_before: float
    nll_after: float
    ece_before: float
    ece_after: float
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": round(self.temperature, 6),
            "nll_before": round(self.nll_before, 6),
            "nll_after": round(self.nll_after, 6),
            "ece_before": round(self.ece_before, 6),
            "ece_after": round(self.ece_after, 6),
            "sample_count": self.sample_count,
        }


@dataclass(frozen=True)
class ClauseTrace:
    """Sentence-level grounding link from an answer clause back to an exact SOP slice.

    The offsets are absolute positions in the original revision body, and
    ``body[char_start:char_end]`` is guaranteed verbatim-equal to
    ``clause_text``. A citation therefore always reads back to that exact
    sentence, never to a whole overlapping chunk.
    """

    clause_text: str
    supported: bool
    support_score: float
    chunk_id: str | None
    doc_id: str | None
    rev_id: str | None
    char_start: int | None
    char_end: int | None
    matched_tokens: tuple[str, ...] = field(default_factory=tuple)
    clause_kind: str = "other"
    section_label: str = ""
    mandatory_safety: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "clause_text": self.clause_text,
            "supported": self.supported,
            "support_score": round(self.support_score, 4),
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "rev_id": self.rev_id,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "matched_tokens": list(self.matched_tokens),
            "clause_kind": self.clause_kind,
            "section_label": self.section_label,
            "mandatory_safety": self.mandatory_safety,
        }


@dataclass(frozen=True)
class VerificationResult:
    """Final verified answer or explicit refusal with calibrated confidence and clause traces."""

    verdict: str
    reason_code: str
    refused: bool
    answer_text: str
    raw_confidence: float
    calibrated_confidence: float
    temperature: float
    detected_hazards: tuple[str, ...] = field(default_factory=tuple)
    clause_traces: tuple[ClauseTrace, ...] = field(default_factory=tuple)
    cited_rev_ids: tuple[str, ...] = field(default_factory=tuple)
    # Structured emergency-first answer sections. Every mandatory_safety trace
    # appears in emergency_sections first; routine_sections holds the remaining
    # operation steps behind the reading-budget separator.
    emergency_sections: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    routine_sections: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    truncated_routine_count: int = 0
    high_risk_query: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "reason_code": self.reason_code,
            "refused": self.refused,
            "answer_text": self.answer_text,
            "raw_confidence": round(self.raw_confidence, 6),
            "calibrated_confidence": round(self.calibrated_confidence, 6),
            "temperature": round(self.temperature, 6),
            "detected_hazards": list(self.detected_hazards),
            "clause_traces": [c.to_dict() for c in self.clause_traces],
            "cited_rev_ids": list(self.cited_rev_ids),
            "emergency_sections": [dict(s) for s in self.emergency_sections],
            "routine_sections": [dict(s) for s in self.routine_sections],
            "truncated_routine_count": self.truncated_routine_count,
            "high_risk_query": self.high_risk_query,
        }
