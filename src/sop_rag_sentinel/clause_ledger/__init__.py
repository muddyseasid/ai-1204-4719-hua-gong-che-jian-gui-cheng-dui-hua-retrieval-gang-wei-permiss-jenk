"""Public facade for clause-level atomic extraction with verbatim document offsets.

The clause ledger converts overlapping character-exact SOP chunks into
non-overlapping atomic clauses (single sentences / prohibitions / actions) whose
``[char_start, char_end)`` offsets always point at the exact verbatim sentence
inside the original SOP revision body. This is the foundation for:

* clause-level (not chunk-level) citation traces that can be read back verbatim;
* overlap-aware deduplication so the same sentence never appears twice;
* mandatory safety expansion so every disposition-changing clause of the cited
  procedure (interlock + explosion-proof + emergency/evacuation) is covered.
"""

from sop_rag_sentinel.clause_ledger.contracts import (
    CLAUSE_KIND_EMERGENCY,
    CLAUSE_KIND_EX_SAFETY,
    CLAUSE_KIND_INTERLOCK,
    CLAUSE_KIND_OPERATION,
    CLAUSE_KIND_OTHER,
    SAFETY_CLAUSE_KINDS,
    AtomicClause,
    ClauseExtractionReport,
)
from sop_rag_sentinel.clause_ledger.extractor import (
    build_clause_ledger,
    extract_clauses_from_chunk,
    locate_clause_in_body,
)
from sop_rag_sentinel.clause_ledger.service import ClauseLedgerService

__all__ = [
    "AtomicClause",
    "ClauseExtractionReport",
    "ClauseLedgerService",
    "SAFETY_CLAUSE_KINDS",
    "CLAUSE_KIND_INTERLOCK",
    "CLAUSE_KIND_EX_SAFETY",
    "CLAUSE_KIND_EMERGENCY",
    "CLAUSE_KIND_OPERATION",
    "CLAUSE_KIND_OTHER",
    "build_clause_ledger",
    "extract_clauses_from_chunk",
    "locate_clause_in_body",
]
