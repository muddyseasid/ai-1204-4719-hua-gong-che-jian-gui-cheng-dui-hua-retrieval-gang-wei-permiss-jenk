"""Service facade for building and querying the atomic clause ledger."""

from __future__ import annotations

from sop_rag_sentinel.clause_ledger.contracts import (
    SAFETY_CLAUSE_KINDS,
    AtomicClause,
    ClauseExtractionReport,
)
from sop_rag_sentinel.clause_ledger.extractor import (
    build_clause_ledger,
    build_corpus_clause_ledger,
    clause_has_evacuation,
    clause_has_prohibition,
    locate_clause_in_body,
)
from sop_rag_sentinel.manual_splitter.contracts import SopChunk, SopDocument


class ClauseLedgerService:
    """Builds non-overlapping verbatim clause ledgers and verifies read-back."""

    def build_for_document(self, document: SopDocument, chunks: list[SopChunk]) -> ClauseExtractionReport:
        return build_clause_ledger(document, chunks)

    def build_for_corpus(
        self,
        documents: list[SopDocument],
        chunks: list[SopChunk],
    ) -> dict[str, ClauseExtractionReport]:
        return build_corpus_clause_ledger(documents, chunks)

    @staticmethod
    def clauses_for_revision(reports: dict[str, ClauseExtractionReport], rev_id: str) -> tuple[AtomicClause, ...]:
        report = reports.get(rev_id)
        return report.clauses if report is not None else ()

    @staticmethod
    def safety_clauses(clauses: tuple[AtomicClause, ...]) -> tuple[AtomicClause, ...]:
        """All disposition-changing clauses: interlock, explosion-proof bans, emergency/evacuation."""
        return tuple(c for c in clauses if c.clause_kind in SAFETY_CLAUSE_KINDS)

    @staticmethod
    def verify_read_back(document: SopDocument, clause: AtomicClause) -> bool:
        """A citation is valid only when body[start:end] reproduces that exact sentence."""
        located = locate_clause_in_body(document.body, clause.text)
        if located is None:
            return False
        return located == (clause.char_start, clause.char_end)

    @staticmethod
    def has_evacuation(clause: AtomicClause) -> bool:
        return clause_has_evacuation(clause)

    @staticmethod
    def has_prohibition(clause: AtomicClause) -> bool:
        return clause_has_prohibition(clause)
