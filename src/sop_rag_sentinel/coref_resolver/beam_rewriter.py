"""Controlled beam search query rewriter with length normalization and n-gram loop blocking."""

from __future__ import annotations

import math
import re

from sop_rag_sentinel.coref_resolver.contracts import (
    BeamCandidate,
    BeamConfig,
    CorefResolution,
    DialogueTurn,
    EntityMention,
)

TAG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("reactor", re.compile(r"(?<![A-Za-z0-9_])R-[0-9]{2,4}[A-Z]?(?![A-Za-z0-9_])")),
    ("vessel", re.compile(r"(?<![A-Za-z0-9_])V-[0-9]{2,4}[A-Z]?(?![A-Za-z0-9_])")),
    ("tower", re.compile(r"(?<![A-Za-z0-9_])T-[0-9]{2,4}[A-Z]?(?![A-Za-z0-9_])")),
    ("pump", re.compile(r"(?<![A-Za-z0-9_])P-[0-9]{2,4}[A-Z]?(?![A-Za-z0-9_])")),
    ("shutoff_valve", re.compile(r"(?<![A-Za-z0-9_])XV-[0-9]{2,4}[A-Z]?(?![A-Za-z0-9_])")),
    ("control_valve", re.compile(r"(?<![A-Za-z0-9_])(?:FV|TV|NV)-[0-9]{2,4}[A-Z]?(?![A-Za-z0-9_])")),
    ("interlock", re.compile(r"(?<![A-Za-z0-9_])(?:SIS|TIC|PIC|ESD|AT)-[0-9]{2,4}[A-Z]?(?![A-Za-z0-9_])")),
    ("chemical", re.compile(r"(?:H₂SO₄|HNO₃|Cl₂|NH₃|NaOH|N₂|H₂S|SO₂|NOₓ|C₂H₄)")),
)

PRONOUN_CATEGORY_MAP: tuple[tuple[str, str], ...] = (
    ("这台釜", "reactor"),
    ("该釜", "reactor"),
    ("那台釜", "reactor"),
    ("这个反应釜", "reactor"),
    ("那台泵", "pump"),
    ("这台泵", "pump"),
    ("进料泵", "pump"),
    ("冷却泵", "pump"),
    ("那个切断阀", "shutoff_valve"),
    ("这路切断阀", "shutoff_valve"),
    ("紧急切断阀", "shutoff_valve"),
    ("那个进料阀", "control_valve"),
    ("那个阀", "control_valve"),
    ("这路联锁", "interlock"),
    ("那一路联锁", "interlock"),
    ("该槽", "vessel"),
    ("这座塔", "tower"),
    ("它的", "primary"),
    ("它", "primary"),
)

TOKEN_SPLIT_RE = re.compile(
    r"(?:R|V|T|P|M|FV|XV|TV|NV|TIC|PIC|SIS|ESD|AT)-[0-9]{2,4}[A-Z]?|"
    r"H₂SO₄|HNO₃|Cl₂|NH₃|NaOH|N₂|H₂S|SO₂|NOₓ|C₂H₄|"
    r"[\u4e00-\u9fa5]{2,4}|[A-Za-z0-9]+(?:\.[0-9]+)?℃?|"
    r"[\u4e00-\u9fa5]"
)


def tokenize_query(text: str) -> list[str]:
    """Segment chemical shift query into compact domain tokens for n-gram tracking."""
    return [tok for tok in TOKEN_SPLIT_RE.findall(text) if tok.strip()]


def has_repeated_ngram(tokens: tuple[str, ...] | list[str], ngram_size: int) -> bool:
    """Return True if any contiguous n-gram repeats in the token sequence."""
    if ngram_size <= 0 or len(tokens) < ngram_size * 2 - 1:
        return False
    seen: set[tuple[str, ...]] = set()
    for idx in range(len(tokens) - ngram_size + 1):
        gram = tuple(tokens[idx : idx + ngram_size])
        if gram in seen:
            return True
        seen.add(gram)
    return False


def wu_length_normalized_score(raw_logprob: float, token_count: int, alpha: float) -> float:
    """Apply Wu et al. length penalty: raw_logprob / (((5 + L) / 6) ** alpha)."""
    length = max(1, token_count)
    penalty = ((5.0 + float(length)) / 6.0) ** alpha
    return raw_logprob / penalty


def extract_salient_entities(
    history: list[DialogueTurn],
    history_window: int = 4,
) -> list[EntityMention]:
    """Extract workshop equipment and chemical entities with recency-weighted salience."""
    recent = history[-history_window:] if history_window > 0 else list(history)
    latest_by_key: dict[tuple[str, str], EntityMention] = {}
    total = max(1, len(recent))
    for idx, turn in enumerate(recent):
        recency = 0.55 + 0.45 * ((idx + 1) / total)
        role_boost = 1.08 if turn.role == "operator" else 0.96
        for category, pattern in TAG_PATTERNS:
            for match in pattern.finditer(turn.text):
                canonical = match.group(0)
                salience = round(recency * role_boost, 4)
                key = (canonical, category)
                prev = latest_by_key.get(key)
                if prev is None or salience >= prev.salience:
                    latest_by_key[key] = EntityMention(
                        canonical=canonical,
                        category=category,
                        turn_index=idx,
                        salience=salience,
                    )
    mentions = list(latest_by_key.values())
    mentions.sort(key=lambda m: (-m.salience, -m.turn_index, m.canonical))
    return mentions


def _pick_entity_for_category(mentions: list[EntityMention], category: str) -> EntityMention | None:
    if not mentions:
        return None
    if category == "primary":
        for pref in ("reactor", "vessel", "tower", "pump", "shutoff_valve", "control_valve", "interlock", "chemical"):
            for mention in mentions:
                if mention.category == pref:
                    return mention
        return mentions[0]
    for mention in mentions:
        if mention.category == category:
            return mention
    return None


def _build_transition_table(
    base_tokens: list[str],
    mentions: list[EntityMention],
    substituted_text: str,
) -> tuple[list[tuple[tuple[str, ...], float]], list[str]]:
    """Construct controlled expansion transitions representing query rewrite slots."""
    resolved_tags: list[str] = []
    present = set(base_tokens)
    slot_candidates: list[tuple[tuple[str, ...], float]] = []

    for mention in mentions[:4]:
        tag = mention.canonical
        resolved_tags.append(tag)
        if tag not in present and tag not in substituted_text:
            slot_candidates.append(((tag,), math.log(min(0.95, max(0.35, mention.salience * 0.85)))))
        # Also include a tempting duplicate transition that unconstrained beam could loop on.
        slot_candidates.append(((tag, "联锁"), math.log(0.72)))

    if not any(tok in substituted_text for tok in ("联锁", "处置", "规程", "温度", "压力")):
        slot_candidates.append((("操作规程",), math.log(0.68)))
    else:
        slot_candidates.append((("处置规程",), math.log(0.66)))

    # EOS option allows beam to stop cleanly once salient slots are grounded.
    slot_candidates.append((("<EOS>",), math.log(0.78)))
    return slot_candidates, resolved_tags


def controlled_beam_expand(
    seed_tokens: list[str],
    transitions: list[tuple[tuple[str, ...], float]],
    config: BeamConfig,
) -> tuple[list[BeamCandidate], int]:
    """Run controlled beam search with Wu length normalization and n-gram repeat blocking."""
    config.validate()
    blocked_repeats = 0
    # State tuple: (tokens_tuple, raw_logprob, finished)
    active: list[tuple[tuple[str, ...], float, bool]] = [(tuple(seed_tokens), 0.0, False)]
    completed: list[tuple[tuple[str, ...], float]] = []

    for _step in range(config.max_steps):
        next_states: list[tuple[tuple[str, ...], float, bool]] = []
        for tokens, raw_lp, finished in active:
            if finished:
                completed.append((tokens, raw_lp))
                continue
            expanded_any = False
            for emit, step_lp in transitions:
                if emit == ("<EOS>",):
                    completed.append((tokens, raw_lp + step_lp))
                    expanded_any = True
                    continue
                candidate_tokens = tokens + emit
                if config.no_repeat_ngram_size > 0 and has_repeated_ngram(
                    candidate_tokens, config.no_repeat_ngram_size
                ):
                    blocked_repeats += 1
                    continue
                next_states.append((candidate_tokens, raw_lp + step_lp, False))
                expanded_any = True
            if not expanded_any:
                completed.append((tokens, raw_lp))

        if not next_states:
            break
        next_states.sort(
            key=lambda item: (
                -wu_length_normalized_score(item[1], len(item[0]), config.length_penalty_alpha),
                item[0],
            )
        )
        active = next_states[: config.beam_width]

    for tokens, raw_lp, _ in active:
        completed.append((tokens, raw_lp))

    dedup: dict[tuple[str, ...], float] = {}
    for tokens, raw_lp in completed:
        if tokens not in dedup or raw_lp > dedup[tokens]:
            dedup[tokens] = raw_lp

    candidates: list[BeamCandidate] = []
    for tokens, raw_lp in dedup.items():
        norm_score = wu_length_normalized_score(raw_lp, len(tokens), config.length_penalty_alpha)
        repeated = has_repeated_ngram(tokens, max(2, config.no_repeat_ngram_size or 2))
        candidates.append(
            BeamCandidate(
                tokens=tokens,
                text=" ".join(tokens),
                raw_logprob=raw_lp,
                normalized_score=norm_score,
                has_repeated_ngram=repeated,
            )
        )
    candidates.sort(key=lambda c: (-c.normalized_score, c.text))
    return candidates[: config.beam_width], blocked_repeats


def resolve_coref_query(
    query: str,
    history: list[DialogueTurn],
    config: BeamConfig,
) -> CorefResolution:
    """Resolve equipment pronouns/omitted subjects and refine via controlled beam search."""
    config.validate()
    mentions = extract_salient_entities(history, config.history_window)
    rewritten = query.strip()
    substitutions: list[tuple[str, str]] = []
    used_entities: list[str] = []

    for pronoun, category in PRONOUN_CATEGORY_MAP:
        if pronoun in rewritten:
            target = _pick_entity_for_category(mentions, category)
            if target is not None and target.canonical not in rewritten:
                replacement = f" {target.canonical} 的" if pronoun == "它的" else f" {target.canonical} "
                rewritten = re.sub(r"\s+", " ", rewritten.replace(pronoun, replacement, 1)).strip()
                substitutions.append((pronoun, target.canonical))
                used_entities.append(target.canonical)
            elif target is not None and pronoun in ("这台釜", "该釜", "它", "它的", "那个切断阀", "那台泵"):
                rewritten = re.sub(r"\s+", " ", rewritten.replace(pronoun, "", 1)).strip()
                substitutions.append((pronoun, target.canonical))
                used_entities.append(target.canonical)

    has_explicit_tag = any(pattern.search(rewritten) for _, pattern in TAG_PATTERNS)
    subject_inferred = False
    if not has_explicit_tag and mentions:
        primary = _pick_entity_for_category(mentions, "primary")
        if primary is not None:
            rewritten = f"{primary.canonical} {rewritten}".strip()
            used_entities.append(primary.canonical)
            subject_inferred = True

    seed_tokens = tokenize_query(rewritten)
    transitions, candidate_tags = _build_transition_table(seed_tokens, mentions, rewritten)
    beam_candidates, blocked_repeats = controlled_beam_expand(seed_tokens, transitions, config)

    # Prefer the top loop-free candidate; preserve natural rewritten text while appending grounded slot tags.
    best_candidate = beam_candidates[0] if beam_candidates else None
    final_query = rewritten
    if best_candidate is not None:
        extra_tokens = [
            tok for tok in best_candidate.tokens
            if tok not in seed_tokens and tok not in final_query and tok != "处置规程"
        ]
        if extra_tokens:
            final_query = f"{final_query} {' '.join(dict.fromkeys(extra_tokens))}".strip()

    all_resolved = tuple(dict.fromkeys(used_entities + [t for t in candidate_tags if t in final_query]))
    return CorefResolution(
        original_query=query,
        rewritten_query=final_query,
        resolved_entities=all_resolved,
        substitutions=tuple(substitutions),
        beam_candidates=tuple(beam_candidates),
        blocked_repeat_count=blocked_repeats,
        subject_inferred=subject_inferred,
    )
