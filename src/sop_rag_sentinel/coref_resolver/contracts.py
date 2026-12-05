"""Data contracts for multi-turn equipment coreference and controlled beam rewriting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DialogueTurn:
    """Single historical utterance in a shift operator conversation."""

    role: str
    text: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DialogueTurn":
        return cls(role=str(raw.get("role", "operator")), text=str(raw.get("text", "")))


@dataclass(frozen=True)
class EntityMention:
    """Equipment tag, chemical species, or unit mentioned in dialogue history."""

    canonical: str
    category: str
    turn_index: int
    salience: float


@dataclass(frozen=True)
class BeamConfig:
    """Controlled beam search parameters for query rewrite generation."""

    beam_width: int = 4
    max_steps: int = 6
    length_penalty_alpha: float = 0.75
    no_repeat_ngram_size: int = 2
    history_window: int = 4

    def validate(self) -> None:
        if self.beam_width < 1:
            raise ValueError(f"beam_width must be >= 1, got {self.beam_width}")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        if self.length_penalty_alpha < 0.0:
            raise ValueError(f"length_penalty_alpha must be >= 0, got {self.length_penalty_alpha}")
        if self.no_repeat_ngram_size < 0:
            raise ValueError(f"no_repeat_ngram_size must be >= 0, got {self.no_repeat_ngram_size}")


@dataclass(frozen=True)
class BeamCandidate:
    """Single beam hypothesis with raw log-probability and length-normalized score."""

    tokens: tuple[str, ...]
    text: str
    raw_logprob: float
    normalized_score: float
    has_repeated_ngram: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": list(self.tokens),
            "text": self.text,
            "raw_logprob": round(self.raw_logprob, 6),
            "normalized_score": round(self.normalized_score, 6),
            "has_repeated_ngram": self.has_repeated_ngram,
        }


@dataclass(frozen=True)
class CorefResolution:
    """Resolved query output with provenance of substituted entities and beam candidates."""

    original_query: str
    rewritten_query: str
    resolved_entities: tuple[str, ...] = field(default_factory=tuple)
    substitutions: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    beam_candidates: tuple[BeamCandidate, ...] = field(default_factory=tuple)
    blocked_repeat_count: int = 0
    subject_inferred: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_query": self.original_query,
            "rewritten_query": self.rewritten_query,
            "resolved_entities": list(self.resolved_entities),
            "substitutions": [{"source": s, "target": t} for s, t in self.substitutions],
            "beam_candidates": [c.to_dict() for c in self.beam_candidates],
            "blocked_repeat_count": self.blocked_repeat_count,
            "subject_inferred": self.subject_inferred,
        }
