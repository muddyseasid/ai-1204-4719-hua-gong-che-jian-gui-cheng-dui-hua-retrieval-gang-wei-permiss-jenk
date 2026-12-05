"""Exact character-offset chunking engine for chemical workshop SOP manuals."""

from __future__ import annotations

import re

from sop_rag_sentinel.manual_splitter.contracts import SopChunk, SopDocument, SplitPolicy

SECTION_BOUNDARY_RE = re.compile(
    r"(?m)(?:^|\n)(?=(?:【[^】]{1,20}】|步骤\s*[0-9一二三四五六七八九十]+[：:.、]|"
    r"[0-9]{1,2}[.、]\s*[^\s]))"
)

HEADER_TAG_RE = re.compile(r"^(【[^】]{1,20}】|步骤\s*[0-9一二三四五六七八九十]+|[0-9]{1,2}[.、])")

EQUIPMENT_TAG_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:R|V|T|P|M|FV|XV|TV|NV|TIC|PIC|SIS|ESD|AT)-[0-9]{2,4}[A-Z]?(?![A-Za-z0-9_])"
)

CHEMICAL_FORMULA_RE = re.compile(
    r"(?:H₂SO₄|HNO₃|Cl₂|NH₃|NaOH|N₂|O₂|H₂S|SO₂|NOₓ|CO₂|C₂H₄|HCl|H2SO4|HNO3|Cl2|NH3|H2S|SO2)"
)

THRESHOLD_RE = re.compile(
    r"(?:[≥≤><±]?\s*-?\d+(?:\.\d+)?(?:\s*[～~\-]\s*-?\d+(?:\.\d+)?)?"
    r"\s*(?:℃|℉|MPa|kPa|Nm³/h|mg/Nm³|L/min|m³|%|A|s|秒|分钟))"
)

PROTECTED_TOKEN_RE = re.compile(
    r"(?:H₂SO₄|HNO₃|Cl₂|NH₃|NaOH|N₂|O₂|H₂S|SO₂|NOₓ|CO₂|C₂H₄|"
    r"(?:R|V|T|P|M|FV|XV|TV|NV|TIC|PIC|SIS|ESD|AT)-[0-9]{2,4}[A-Z]?|"
    r"[≥≤><±]?-?\d+(?:\.\d+)?(?:[～~\-]-?\d+(?:\.\d+)?)?(?:℃|℉|MPa|kPa|Nm³/h|mg/Nm³|L/min|m³|%))"
)

SOFT_BREAK_CHARS = frozenset("。；;！!？?\n，,、：:")


def classify_section(snippet: str) -> tuple[str, str, bool]:
    """Identify section type, step label, and whether chunk specifies an interlock rule."""
    stripped = snippet.lstrip()
    match = HEADER_TAG_RE.match(stripped)
    label = match.group(1) if match else "正文"
    if "联锁" in label or "SIS-" in snippet or "联锁" in snippet[:32]:
        return "interlock", label, True
    if "应急" in label or "ESD-" in snippet:
        return "emergency", label, "联锁" in snippet
    if "防爆" in label or "Ex " in snippet:
        return "ex_safety", label, False
    if "步骤" in label or re.match(r"^[0-9]{1,2}[.、]", label):
        return "operation_step", label, "联锁" in snippet
    if "适用设备" in label:
        return "equipment_scope", label, False
    return "general", label, "联锁" in snippet


def extract_process_entities(text: str) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Extract deduplicated equipment tags, chemical formulas, and operating thresholds."""
    equipment = tuple(dict.fromkeys(EQUIPMENT_TAG_RE.findall(text)))
    chemicals = tuple(dict.fromkeys(CHEMICAL_FORMULA_RE.findall(text)))
    thresholds = tuple(dict.fromkeys(m.strip() for m in THRESHOLD_RE.findall(text)))
    return equipment, chemicals, thresholds


def find_protected_spans(text: str) -> list[tuple[int, int]]:
    """Return [start, end) spans of formulas, units, and tags that must not be cut in half."""
    return [(m.start(), m.end()) for m in PROTECTED_TOKEN_RE.finditer(text)]


def _is_inside_protected(pos: int, protected: list[tuple[int, int]]) -> tuple[int, int] | None:
    for start, end in protected:
        if start < pos < end:
            return (start, end)
    return None


def _trim_span_whitespace(raw_text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and raw_text[start] in " \t\r\n":
        start += 1
    while end > start and raw_text[end - 1] in " \t\r\n":
        end -= 1
    return start, end


def _choose_split_point(
    raw_text: str,
    window_start: int,
    target_end: int,
    section_end: int,
    protected: list[tuple[int, int]],
) -> int:
    """Choose a clean character boundary <= section_end without breaking protected tokens."""
    if target_end >= section_end:
        return section_end
    candidate = target_end
    hit = _is_inside_protected(candidate, protected)
    if hit is not None:
        # Snap left before the protected token if reasonable, else snap right after it.
        if hit[0] - window_start >= 16:
            candidate = hit[0]
        else:
            candidate = min(section_end, hit[1])

    # Look backwards up to 48 chars for a natural Chinese/ASCII sentence or clause delimiter.
    floor_pos = max(window_start + 20, candidate - 48)
    for idx in range(candidate, floor_pos, -1):
        if raw_text[idx - 1] in SOFT_BREAK_CHARS and _is_inside_protected(idx, protected) is None:
            return idx
    return candidate


def _split_section_spans(
    raw_text: str,
    sec_start: int,
    sec_end: int,
    policy: SplitPolicy,
    protected: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Split a single logical section span into bounded overlapping [start, end) spans."""
    sec_start, sec_end = _trim_span_whitespace(raw_text, sec_start, sec_end)
    if sec_end <= sec_start:
        return []
    if sec_end - sec_start <= policy.max_chars:
        return [(sec_start, sec_end)]

    spans: list[tuple[int, int]] = []
    cursor = sec_start
    while cursor < sec_end:
        target_end = min(sec_end, cursor + policy.max_chars)
        cut_end = _choose_split_point(raw_text, cursor, target_end, sec_end, protected)
        if cut_end <= cursor:
            cut_end = min(sec_end, cursor + policy.max_chars)
        trimmed = _trim_span_whitespace(raw_text, cursor, cut_end)
        if trimmed[1] > trimmed[0]:
            spans.append(trimmed)
        if cut_end >= sec_end:
            break
        next_cursor = max(cursor + 1, cut_end - policy.overlap_chars)
        hit = _is_inside_protected(next_cursor, protected)
        if hit is not None:
            next_cursor = hit[0] if hit[0] > cursor else hit[1]
        if next_cursor >= sec_end:
            break
        cursor = next_cursor
    return spans


def split_raw_manual_spans(raw_text: str, policy: SplitPolicy) -> list[tuple[int, int]]:
    """Compute exact [start, end) codepoint spans over unmodified raw SOP text."""
    policy.validate()
    if not raw_text or not raw_text.strip():
        return []
    protected = find_protected_spans(raw_text)

    boundaries = [0]
    for match in SECTION_BOUNDARY_RE.finditer(raw_text):
        pos = match.end()
        if pos > boundaries[-1]:
            boundaries.append(pos)
    if boundaries[-1] < len(raw_text):
        boundaries.append(len(raw_text))

    all_spans: list[tuple[int, int]] = []
    for i in range(len(boundaries) - 1):
        sec_start, sec_end = boundaries[i], boundaries[i + 1]
        all_spans.extend(_split_section_spans(raw_text, sec_start, sec_end, policy, protected))

    if not all_spans:
        trimmed = _trim_span_whitespace(raw_text, 0, len(raw_text))
        if trimmed[1] > trimmed[0]:
            all_spans.append(trimmed)
    return all_spans


def build_sop_chunks(document: SopDocument, policy: SplitPolicy) -> list[SopChunk]:
    """Build SopChunk objects guaranteeing exact raw_text[start:end] == chunk.text."""
    raw_text = document.body
    spans = split_raw_manual_spans(raw_text, policy)
    chunks: list[SopChunk] = []
    for idx, (start, end) in enumerate(spans):
        exact_slice = raw_text[start:end]
        section_kind, step_label, is_interlock = classify_section(exact_slice)
        equipment, chemicals, thresholds = extract_process_entities(exact_slice)
        chunk = SopChunk(
            chunk_id=f"{document.rev_id}#c{idx:03d}",
            doc_id=document.doc_id,
            rev_id=document.rev_id,
            title=document.title,
            workshop_unit=document.workshop_unit,
            ex_zone=document.ex_zone,
            min_clearance=document.min_clearance,
            section_kind=section_kind,
            step_label=step_label,
            char_start=start,
            char_end=end,
            text=exact_slice,
            equipment_tags=equipment,
            chemical_formulas=chemicals,
            thresholds=thresholds,
            is_interlock=is_interlock,
        )
        chunks.append(chunk)
    return chunks


def verify_chunk_offsets(raw_text: str, chunks: list[SopChunk]) -> bool:
    """Verify every chunk's [char_start, char_end) reproduces exact verbatim text."""
    for chunk in chunks:
        if chunk.char_start < 0 or chunk.char_end > len(raw_text) or chunk.char_start >= chunk.char_end:
            return False
        if raw_text[chunk.char_start : chunk.char_end] != chunk.text:
            return False
    return True
