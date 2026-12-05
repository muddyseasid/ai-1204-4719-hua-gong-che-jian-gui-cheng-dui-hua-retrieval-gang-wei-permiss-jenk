"""Service facade for SOP manual splitting and offset verification."""

from __future__ import annotations

from typing import Any

from sop_rag_sentinel.manual_splitter.chunk_engine import (
    build_sop_chunks,
    extract_process_entities,
    verify_chunk_offsets,
)
from sop_rag_sentinel.manual_splitter.contracts import (
    SopChunk,
    SopDocument,
    SplitPolicy,
    SplitReport,
)


class ManualSplitterService:
    """Splits chemical workshop SOP revisions into step/interlock chunks with exact offsets."""

    def __init__(self, policy: SplitPolicy | None = None) -> None:
        self.policy = policy if policy is not None else SplitPolicy()
        self.policy.validate()

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ManualSplitterService":
        chunk_cfg = config.get("chunking", {})
        policy = SplitPolicy(
            max_chars=int(chunk_cfg.get("max_chars", 220)),
            overlap_chars=int(chunk_cfg.get("overlap_chars", 36)),
            preserve_exact_offsets=bool(chunk_cfg.get("preserve_exact_offsets", True)),
        )
        return cls(policy=policy)

    def split_document(self, document: SopDocument) -> SplitReport:
        chunks = build_sop_chunks(document, self.policy)
        verified = verify_chunk_offsets(document.body, chunks)
        interlock_count = sum(1 for c in chunks if c.is_interlock)
        return SplitReport(
            doc_id=document.doc_id,
            rev_id=document.rev_id,
            chunk_count=len(chunks),
            offset_verified=verified,
            interlock_chunk_count=interlock_count,
            chunks=tuple(chunks),
        )

    def split_record(self, record: dict[str, Any]) -> SplitReport:
        return self.split_document(SopDocument.from_record(record))

    def split_corpus(self, records: list[dict[str, Any]]) -> list[SopChunk]:
        all_chunks: list[SopChunk] = []
        for record in records:
            report = self.split_record(record)
            all_chunks.extend(report.chunks)
        return all_chunks

    def verify_document_offsets(self, raw_text: str, chunks: list[SopChunk]) -> bool:
        return verify_chunk_offsets(raw_text, chunks)

    def slice_evidence(self, raw_text: str, char_start: int, char_end: int) -> str:
        if char_start < 0 or char_end > len(raw_text) or char_start >= char_end:
            raise ValueError(f"Invalid slice range [{char_start}, {char_end}) for length {len(raw_text)}")
        return raw_text[char_start:char_end]

    def inspect_entities(self, text: str) -> dict[str, list[str]]:
        equipment, chemicals, thresholds = extract_process_entities(text)
        return {
            "equipment_tags": list(equipment),
            "chemical_formulas": list(chemicals),
            "thresholds": list(thresholds),
        }
