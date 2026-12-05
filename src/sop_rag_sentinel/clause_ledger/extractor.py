"""Atomic clause extraction engine: verbatim sentences with exact body offsets.

The engine works on the *original revision body*, never on chunk copies:

1. Each retrieved/authorized chunk yields candidate clause texts by splitting on
   Chinese/ASCII sentence-final punctuation while keeping clause-internal
   delimiters (commas, enumeration marks) intact.
2. Every candidate clause is located back in the revision body via deterministic
   exact search, producing absolute ``[char_start, char_end)`` body offsets.
3. Clauses covering the same body span (introduced by overlapping chunks) are
   merged into one ledger entry, so the same sentence is never repeated and no
   offset can drift across chunk boundaries.
"""

from __future__ import annotations

import re

from sop_rag_sentinel.clause_ledger.contracts import (
    CLAUSE_KIND_EMERGENCY,
    CLAUSE_KIND_EX_SAFETY,
    CLAUSE_KIND_INTERLOCK,
    CLAUSE_KIND_OPERATION,
    CLAUSE_KIND_OTHER,
    AtomicClause,
    ClauseExtractionReport,
)
from sop_rag_sentinel.manual_splitter.chunk_engine import (
    EQUIPMENT_TAG_RE,
    CHEMICAL_FORMULA_RE,
    THRESHOLD_RE,
)
from sop_rag_sentinel.manual_splitter.contracts import SopChunk, SopDocument

# Sentence-final delimiters only. Clause-internal punctuation (，、：（）) stays
# inside one atomic clause so a single disposition-changing rule is never split
# mid-instruction.
SENTENCE_FINAL_RE = re.compile(r"[。；;！!？?\n]+")

# A clause shorter than this carries no actionable content (headers, fragments).
MIN_CLAUSE_CHARS = 6

# Section labels that classify the clause kind, longest-first to avoid partial
# matches (e.g. 【应急处置】 before 【应急...】).
SECTION_LABEL_RE = re.compile(r"【([^】]{1,20})】")
# Multiline-anchored: a step label starts either at body start or right after a
# line break, never in the middle of a running sentence.
STEP_LABEL_RE = re.compile(r"(?m)(?:^|\n)(步骤\s*[0-9一二三四五六七八九十]+|[0-9]{1,2}[.、])")

# Mandatory-disposition markers inside emergency / ex-safety clauses.
EVACUATION_MARKERS = ("撤离", "疏散", "集合点", "上风向", "撤至", "撤到")
PROHIBITION_MARKERS = ("严禁", "禁止", "不得", "不准", "切勿")


def _classify_clause_kind(
    text: str,
    fallback_section_kind: str,
    section_label: str,
    containing_sections: frozenset[str] = frozenset(),
) -> str:
    """Classify an atomic clause, promoting emergency/ex-safety content explicitly.

    Section context takes precedence: a clause under 【应急处置】 stays an
    emergency clause even when it mentions an interlock device, and a clause
    under 【防爆要求】 stays an explosion-proof rule. Only general/operation
    sections fall back to content-based interlock detection. Fragments produced
    where an overlapping chunk cuts a long sentence inherit the kind of the
    section they physically lie inside.
    """
    if "应急" in section_label or fallback_section_kind == "emergency" or "emergency" in containing_sections:
        return CLAUSE_KIND_EMERGENCY
    if "防爆" in section_label or fallback_section_kind == "ex_safety" or "ex_safety" in containing_sections:
        return CLAUSE_KIND_EX_SAFETY
    if "联锁" in section_label or fallback_section_kind == "interlock" or "interlock" in containing_sections:
        return CLAUSE_KIND_INTERLOCK
    if "联锁" in text or "SIS-" in text:
        return CLAUSE_KIND_INTERLOCK
    if fallback_section_kind == "operation_step" or STEP_LABEL_RE.match(text):
        return CLAUSE_KIND_OPERATION
    return CLAUSE_KIND_OTHER


def _leading_section_label(text: str) -> str:
    match = SECTION_LABEL_RE.match(text.lstrip())
    return f"【{match.group(1)}】" if match else ""


def _strip_outer_whitespace(text: str) -> str:
    return text.strip(" \t\r\n")


def split_clause_texts(chunk_text: str) -> list[str]:
    """Split chunk text into atomic clause strings on sentence-final delimiters."""
    clauses: list[str] = []
    for raw_part in SENTENCE_FINAL_RE.split(chunk_text):
        part = _strip_outer_whitespace(raw_part)
        if len(part) >= MIN_CLAUSE_CHARS:
            clauses.append(part)
    return clauses


def locate_clause_in_body(body: str, clause_text: str, search_from: int = 0) -> tuple[int, int] | None:
    """Find the exact verbatim clause inside the revision body.

    Returns absolute body offsets ``[start, end)`` or ``None`` when the clause
    cannot be read back verbatim (which would indicate offset drift and must be
    rejected rather than guessed).
    """
    if not clause_text:
        return None
    idx = body.find(clause_text, search_from)
    if idx < 0:
        return None
    return idx, idx + len(clause_text)


def _build_entity_sets(text: str) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    equipment = tuple(dict.fromkeys(EQUIPMENT_TAG_RE.findall(text)))
    chemicals = tuple(dict.fromkeys(CHEMICAL_FORMULA_RE.findall(text)))
    thresholds = tuple(dict.fromkeys(m.strip() for m in THRESHOLD_RE.findall(text)))
    return equipment, chemicals, thresholds


def extract_clauses_from_chunk(
    document_body: str,
    chunk: SopChunk,
    search_cursor: int = 0,
) -> tuple[list[AtomicClause], int]:
    """Extract body-anchored atomic clauses contributed by one chunk.

    ``search_cursor`` lets callers walk the body monotonically so repeated
    identical sentences (rare, but legal) resolve to distinct occurrences
    instead of collapsing onto the first match.
    """
    extracted: list[AtomicClause] = []
    cursor = search_cursor
    section_label = _leading_section_label(chunk.text) or chunk.step_label
    for clause_text in split_clause_texts(chunk.text):
        located = locate_clause_in_body(document_body, clause_text, max(0, cursor))
        if located is None:
            # Defensive: chunks are exact body slices, so this should never
            # happen. Skip rather than emit an unverifiable offset.
            continue
        start, end = located
        kind = _classify_clause_kind(clause_text, chunk.section_kind, section_label)
        equipment, chemicals, thresholds = _build_entity_sets(clause_text)
        extracted.append(
            AtomicClause(
                clause_id=f"{chunk.rev_id}#cl{start:05d}-{end:05d}",
                doc_id=chunk.doc_id,
                rev_id=chunk.rev_id,
                title=chunk.title,
                workshop_unit=chunk.workshop_unit,
                ex_zone=chunk.ex_zone,
                min_clearance=chunk.min_clearance,
                clause_kind=kind,
                section_label=section_label or chunk.step_label,
                char_start=start,
                char_end=end,
                text=clause_text,
                source_chunk_ids=(chunk.chunk_id,),
                equipment_tags=equipment,
                chemical_formulas=chemicals,
                thresholds=thresholds,
                is_interlock=kind == CLAUSE_KIND_INTERLOCK or chunk.is_interlock,
            )
        )
        cursor = end
    return extracted, cursor


def _map_section_spans(body: str) -> list[tuple[int, int, str, str]]:
    """Map each 【tag】 section header to its (start, end, label, kind) over the body.

    A section ends at the next header OR at the first step label (步骤N / N.)
    after it, so operation steps are never swallowed by a preceding
    【防爆要求】 block when the manual omits an explicit closing header.
    """
    headers: list[tuple[int, int, str]] = []
    for match in SECTION_LABEL_RE.finditer(body):
        label = f"【{match.group(1)}】"
        kind = _header_kind(label)
        headers.append((match.start(), match.end(), kind))
    step_boundaries = [
        (m.start(1) if m.group(1) else m.start()) for m in STEP_LABEL_RE.finditer(body)
    ]
    spans: list[tuple[int, int, str, str]] = []
    for idx, (h_start, h_end, kind) in enumerate(headers):
        next_header = headers[idx + 1][0] if idx + 1 < len(headers) else len(body)
        # Only step labels that follow THIS header and precede the next header
        # can terminate its span.
        later_steps = [pos for pos in step_boundaries if h_end <= pos < next_header]
        next_step = later_steps[0] if later_steps else next_header
        sec_end = min(next_header, next_step)
        label = body[h_start:h_end]
        spans.append((h_start, sec_end, label, kind))
    return spans


def _header_kind(label: str) -> str:
    if "应急" in label:
        return CLAUSE_KIND_EMERGENCY
    if "防爆" in label:
        return CLAUSE_KIND_EX_SAFETY
    if "联锁" in label:
        return CLAUSE_KIND_INTERLOCK
    if "适用设备" in label:
        return "equipment_scope"
    return CLAUSE_KIND_OTHER


def _section_context(
    start: int,
    end: int,
    section_spans: list[tuple[int, int, str, str]],
) -> tuple[str, str, frozenset[str]]:
    """Resolve the owning section of a clause.

    The owning section is the latest header whose span contains the clause
    start. Overlapping section spans cannot occur (sections are contiguous), so
    a step clause inside the 【防爆要求】... region is still labelled by its own
    header rather than inheriting a neighbour's safety kind.
    """
    owner: tuple[int, str, str] | None = None
    for sec_start, sec_end, label, kind in section_spans:
        if sec_start <= start < sec_end:
            if owner is None or sec_start > owner[0]:
                owner = (sec_start, label, kind)
    if owner is None:
        return "", "正文", frozenset()
    return owner[1], owner[1], frozenset({owner[2]})


def segment_body_clauses(
    document: SopDocument,
    chunks: list[SopChunk],
) -> list[AtomicClause]:
    """Segment the revision body into atomic sentences on sentence-final punctuation.

    Sentence boundaries are computed once over the whole body, so an overlapping
    chunk can never create a fragment clause or duplicate the same sentence.
    Only clauses covered by at least one supplied chunk enter the ledger, which
    keeps retrieval scoping intact while guaranteeing one entry per sentence.
    """
    body = document.body
    section_spans = _map_section_spans(body)
    chunk_spans = sorted((c.char_start, c.char_end) for c in chunks if c.rev_id == document.rev_id)
    chunk_by_span = {(c.char_start, c.char_end): c for c in chunks if c.rev_id == document.rev_id}

    clauses: list[AtomicClause] = []
    cursor = 0
    for match in SENTENCE_FINAL_RE.finditer(body):
        end = match.start()
        raw = body[cursor:end]
        text = _strip_outer_whitespace(raw)
        start = cursor + (len(raw) - len(raw.lstrip(" \t\r\n")))
        stop = start + len(text)
        cursor = match.end()
        if len(text) < MIN_CLAUSE_CHARS:
            continue
        # A sentence enters the ledger when at least one chunk overlaps it.
        # Chunks may be smaller than a sentence; overlap regions are merged back
        # onto the single body-anchored sentence instead of yielding fragments.
        covering = [
            (cs, ce)
            for cs, ce in chunk_spans
            if cs < stop and start < ce
        ]
        if not covering:
            continue
        label, _fallback_label, containing = _section_context(start, stop, section_spans)
        representative = chunk_by_span[covering[0]]
        kind = _classify_clause_kind(text, representative.section_kind, label, containing)
        equipment, chemicals, thresholds = _build_entity_sets(text)
        source_ids = tuple(
            dict.fromkeys(chunk_by_span[cs_ce].chunk_id for cs_ce in covering)
        )
        clauses.append(
            AtomicClause(
                clause_id=f"{document.rev_id}#cl{start:05d}-{stop:05d}",
                doc_id=document.doc_id,
                rev_id=document.rev_id,
                title=document.title,
                workshop_unit=document.workshop_unit,
                ex_zone=document.ex_zone,
                min_clearance=document.min_clearance,
                clause_kind=kind,
                section_label=label or representative.step_label,
                char_start=start,
                char_end=stop,
                text=text,
                source_chunk_ids=source_ids,
                equipment_tags=equipment,
                chemical_formulas=chemicals,
                thresholds=thresholds,
                is_interlock=kind == CLAUSE_KIND_INTERLOCK or representative.is_interlock,
            )
        )
    # Trailing sentence without a final delimiter.
    tail = _strip_outer_whitespace(body[cursor:])
    if len(tail) >= MIN_CLAUSE_CHARS:
        start = body.index(tail, cursor)
        stop = start + len(tail)
        covering = [
            (cs, ce)
            for cs, ce in chunk_spans
            if cs < stop and start < ce
        ]
        if covering:
            label, _fb, containing = _section_context(start, stop, section_spans)
            representative = chunk_by_span[covering[0]]
            kind = _classify_clause_kind(tail, representative.section_kind, label, containing)
            equipment, chemicals, thresholds = _build_entity_sets(tail)
            clauses.append(
                AtomicClause(
                    clause_id=f"{document.rev_id}#cl{start:05d}-{stop:05d}",
                    doc_id=document.doc_id,
                    rev_id=document.rev_id,
                    title=document.title,
                    workshop_unit=document.workshop_unit,
                    ex_zone=document.ex_zone,
                    min_clearance=document.min_clearance,
                    clause_kind=kind,
                    section_label=label or representative.step_label,
                    char_start=start,
                    char_end=stop,
                    text=tail,
                    source_chunk_ids=tuple(
                        dict.fromkeys(chunk_by_span[cs_ce].chunk_id for cs_ce in covering)
                    ),
                    equipment_tags=equipment,
                    chemical_formulas=chemicals,
                    thresholds=thresholds,
                    is_interlock=kind == CLAUSE_KIND_INTERLOCK or representative.is_interlock,
                )
            )
    return clauses


def build_clause_ledger(document: SopDocument, chunks: list[SopChunk]) -> ClauseExtractionReport:
    """Build a deduplicated, body-offset-exact clause ledger for one revision.

    Sentence boundaries come from the revision body itself; overlapping chunks
    are recorded as additional ``source_chunk_ids`` rather than producing
    fragment or duplicate clauses. The dedup key is the absolute body span.
    """
    body = document.body
    own_chunks = sorted(
        (c for c in chunks if c.rev_id == document.rev_id),
        key=lambda c: (c.char_start, c.char_end),
    )
    if not own_chunks:
        return ClauseExtractionReport(
            doc_id=document.doc_id,
            rev_id=document.rev_id,
            body_length=len(body),
            clause_count=0,
            safety_clause_count=0,
            offset_verified=True,
            duplicate_span_collisions=0,
            clauses=(),
        )

    sentences = segment_body_clauses(document, own_chunks)
    ledger: dict[tuple[str, int, int], AtomicClause] = {}
    collisions = 0
    for clause in sentences:
        existing = ledger.get(clause.dedup_key)
        if existing is None:
            ledger[clause.dedup_key] = clause
        else:
            collisions += 1
            merged_sources = tuple(
                dict.fromkeys((*existing.source_chunk_ids, *clause.source_chunk_ids))
            )
            ledger[clause.dedup_key] = AtomicClause(
                clause_id=existing.clause_id,
                doc_id=existing.doc_id,
                rev_id=existing.rev_id,
                title=existing.title,
                workshop_unit=existing.workshop_unit,
                ex_zone=existing.ex_zone,
                min_clearance=existing.min_clearance,
                clause_kind=existing.clause_kind,
                section_label=existing.section_label,
                char_start=existing.char_start,
                char_end=existing.char_end,
                text=existing.text,
                source_chunk_ids=merged_sources,
                equipment_tags=existing.equipment_tags,
                chemical_formulas=existing.chemical_formulas,
                thresholds=existing.thresholds,
                is_interlock=existing.is_interlock,
            )

    ordered = tuple(sorted(ledger.values(), key=lambda c: (c.char_start, c.char_end)))
    offset_verified = all(body[c.char_start : c.char_end] == c.text for c in ordered)
    safety_count = sum(1 for c in ordered if c.is_safety_critical)
    return ClauseExtractionReport(
        doc_id=document.doc_id,
        rev_id=document.rev_id,
        body_length=len(body),
        clause_count=len(ordered),
        safety_clause_count=safety_count,
        offset_verified=offset_verified,
        duplicate_span_collisions=collisions,
        clauses=ordered,
    )


def build_corpus_clause_ledger(
    documents: list[SopDocument],
    chunks: list[SopChunk],
) -> dict[str, ClauseExtractionReport]:
    """Build one clause ledger per revision across the whole authorized corpus."""
    reports: dict[str, ClauseExtractionReport] = {}
    for document in documents:
        reports[document.rev_id] = build_clause_ledger(document, chunks)
    return reports


def clause_has_evacuation(clause: AtomicClause) -> bool:
    return any(marker in clause.text for marker in EVACUATION_MARKERS)


def clause_has_prohibition(clause: AtomicClause) -> bool:
    return any(marker in clause.text for marker in PROHIBITION_MARKERS)
