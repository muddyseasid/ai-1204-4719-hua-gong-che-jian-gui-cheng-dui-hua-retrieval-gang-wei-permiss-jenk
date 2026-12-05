"""Public facade for temperature-calibrated SOP evidence verification and safe refusal."""

from sop_rag_sentinel.answer_verifier.contracts import (
    CalibrationSummary,
    ClauseTrace,
    VerificationConfig,
    VerificationResult,
)
from sop_rag_sentinel.answer_verifier.service import AnswerVerifierService

__all__ = [
    "AnswerVerifierService",
    "CalibrationSummary",
    "ClauseTrace",
    "VerificationConfig",
    "VerificationResult",
]
