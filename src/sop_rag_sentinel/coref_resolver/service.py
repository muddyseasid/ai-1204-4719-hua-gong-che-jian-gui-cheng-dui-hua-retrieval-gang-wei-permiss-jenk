"""Service facade for multi-turn chemical workshop coreference resolution."""

from __future__ import annotations

from typing import Any

from sop_rag_sentinel.coref_resolver.beam_rewriter import (
    controlled_beam_expand,
    extract_salient_entities,
    has_repeated_ngram,
    resolve_coref_query,
    wu_length_normalized_score,
)
from sop_rag_sentinel.coref_resolver.contracts import (
    BeamCandidate,
    BeamConfig,
    CorefResolution,
    DialogueTurn,
    EntityMention,
)


class CorefResolverService:
    """Resolves pronouns and omitted device subjects across multi-turn shift queries."""

    def __init__(self, config: BeamConfig | None = None) -> None:
        self.config = config if config is not None else BeamConfig()
        self.config.validate()

    @classmethod
    def from_policy(cls, policy_config: dict[str, Any]) -> "CorefResolverService":
        cfg = policy_config.get("coref_beam", {})
        beam_cfg = BeamConfig(
            beam_width=int(cfg.get("beam_width", 4)),
            max_steps=int(cfg.get("max_steps", 6)),
            length_penalty_alpha=float(cfg.get("length_penalty_alpha", 0.75)),
            no_repeat_ngram_size=int(cfg.get("no_repeat_ngram_size", 2)),
            history_window=int(cfg.get("history_window", 4)),
        )
        return cls(config=beam_cfg)

    def resolve(
        self,
        query: str,
        history: list[DialogueTurn] | list[dict[str, Any]] | None = None,
        config_override: BeamConfig | None = None,
    ) -> CorefResolution:
        turns: list[DialogueTurn] = []
        for item in history or []:
            if isinstance(item, DialogueTurn):
                turns.append(item)
            else:
                turns.append(DialogueTurn.from_dict(item))
        active_cfg = config_override if config_override is not None else self.config
        return resolve_coref_query(query, turns, active_cfg)

    def extract_history_entities(
        self,
        history: list[DialogueTurn] | list[dict[str, Any]],
    ) -> list[EntityMention]:
        turns = [
            item if isinstance(item, DialogueTurn) else DialogueTurn.from_dict(item)
            for item in history
        ]
        return extract_salient_entities(turns, self.config.history_window)

    def run_controlled_beam(
        self,
        seed_tokens: list[str],
        transitions: list[tuple[tuple[str, ...], float]],
        config_override: BeamConfig | None = None,
    ) -> tuple[list[BeamCandidate], int]:
        active_cfg = config_override if config_override is not None else self.config
        return controlled_beam_expand(seed_tokens, transitions, active_cfg)

    @staticmethod
    def score_with_length_norm(raw_logprob: float, token_count: int, alpha: float) -> float:
        return wu_length_normalized_score(raw_logprob, token_count, alpha)

    @staticmethod
    def contains_repeated_ngram(tokens: list[str] | tuple[str, ...], ngram_size: int) -> bool:
        return has_repeated_ngram(tokens, ngram_size)
