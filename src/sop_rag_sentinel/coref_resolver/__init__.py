"""Public facade for multi-turn workshop shift coreference query rewriting."""

from sop_rag_sentinel.coref_resolver.contracts import (
    BeamCandidate,
    BeamConfig,
    CorefResolution,
    DialogueTurn,
    EntityMention,
)
from sop_rag_sentinel.coref_resolver.service import CorefResolverService

__all__ = [
    "BeamCandidate",
    "BeamConfig",
    "CorefResolution",
    "CorefResolverService",
    "DialogueTurn",
    "EntityMention",
]
