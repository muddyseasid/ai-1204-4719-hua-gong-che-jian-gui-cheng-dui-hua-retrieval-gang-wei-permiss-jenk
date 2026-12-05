"""Service facade for SOP answer calibration, clause grounding, and hazard refusal."""

from __future__ import annotations

from typing import Any

from sop_rag_sentinel.answer_verifier.contracts import (
    CalibrationSummary,
    ClauseTrace,
    VerificationConfig,
    VerificationResult,
)
from sop_rag_sentinel.answer_verifier.evidence_calibrator import (
    calibrate_logit,
    compute_ece,
    fit_temperature_scaling,
    trace_clause_against_hits,
    verify_and_build_answer,
)
from sop_rag_sentinel.dense_lex_merge.contracts import ScoredChunk


class AnswerVerifierService:
    """Calibrates retrieval confidence via temperature scaling and blocks ungrounded hazards."""

    def __init__(self, config: VerificationConfig | None = None) -> None:
        self.config = config if config is not None else VerificationConfig()
        self.config.validate()

    @classmethod
    def from_policy(cls, policy_config: dict[str, Any]) -> "AnswerVerifierService":
        cfg = policy_config.get("verification", {})
        hazards = tuple(cfg.get("hazard_verbs", VerificationConfig().hazard_verbs))
        ver_cfg = VerificationConfig(
            temperature=float(cfg.get("default_temperature", 1.85)),
            abstain_threshold=float(cfg.get("abstain_threshold", 0.62)),
            min_clause_support=float(cfg.get("min_clause_support", 0.55)),
            ece_bins=int(cfg.get("ece_bins", 10)),
            hazard_verbs=hazards,
        )
        return cls(config=ver_cfg)

    def fit_calibration(self, logits: list[float], labels: list[int]) -> CalibrationSummary:
        summary = fit_temperature_scaling(logits, labels, num_bins=self.config.ece_bins)
        self.config = VerificationConfig(
            temperature=summary.temperature,
            abstain_threshold=self.config.abstain_threshold,
            min_clause_support=self.config.min_clause_support,
            ece_bins=self.config.ece_bins,
            hazard_verbs=self.config.hazard_verbs,
        )
        return summary

    def verify(self, query: str, hits: list[ScoredChunk]) -> VerificationResult:
        return verify_and_build_answer(query, hits, self.config)

    def verify_clause(self, clause_text: str, hits: list[ScoredChunk]) -> ClauseTrace:
        return trace_clause_against_hits(clause_text, hits)

    def calibrate_score(self, logit: float, temperature: float | None = None) -> float:
        temp = self.config.temperature if temperature is None else temperature
        return calibrate_logit(logit, temp)

    @staticmethod
    def measure_ece(probabilities: list[float], labels: list[int], num_bins: int = 10) -> float:
        return compute_ece(probabilities, labels, num_bins=num_bins)
