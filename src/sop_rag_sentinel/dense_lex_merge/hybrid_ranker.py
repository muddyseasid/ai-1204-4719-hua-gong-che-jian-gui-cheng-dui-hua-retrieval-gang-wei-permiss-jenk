"""BM25 lexical scorer, dense chemical process encoder, and scale-invariant RRF/quantile fusion."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from sop_rag_sentinel.dense_lex_merge.contracts import (
    HybridRetrievalResult,
    RetrievalConfig,
    ScoredChunk,
)
from sop_rag_sentinel.manual_splitter.contracts import SopChunk

DOMAIN_TOKEN_RE = re.compile(
    r"(?:R|V|T|P|M|FV|XV|TV|NV|TIC|PIC|SIS|ESD|AT)-[0-9]{2,4}[A-Z]?|"
    r"H₂SO₄|HNO₃|Cl₂|NH₃|NaOH|N₂|O₂|H₂S|SO₂|NOₓ|C₂H₄|"
    r"-?\d+(?:\.\d+)?(?:℃|MPa|kPa|Nm³/h|mg/Nm³|L/min|%)|"
    r"[A-Za-z0-9_]+|[\u4e00-\u9fa5]"
)

PROCESS_CONCEPT_CLUSTERS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (0, ("联锁", "SIS", "切断", "急停", "ESD", "触发", "动作", "自动")),
    (1, ("温度", "超温", "釜温", "℃", "TIC", "冷却", "盐水", "冰水", "降温")),
    (2, ("压力", "釜压", "MPa", "kPa", "PIC", "微正压", "压差", "泄压")),
    (3, ("氯化", "氯气", "Cl₂", "R-201", "FV-201", "XV-201", "NV-201", "氮气", "N₂")),
    (4, ("硝化", "混酸", "H₂SO₄", "HNO₃", "R-305", "XV-305", "搅拌", "M-305", "黄烟")),
    (5, ("氨气", "尾气", "吸收塔", "T-402", "NH₃", "喷淋泵", "P-402", "pH")),
    (6, ("浓硫酸", "稀释槽", "V-108", "加料", "去离子水", "洗眼", "喷溅", "TIC-108")),
    (7, ("防爆", "Ex", "特种作业证", "一区", "zone_1", "严禁", "安全")),
    (8, ("泵", "切换", "灌泵", "排气", "P-204A", "P-402A", "P-402B", "P-305A", "P-108A")),
    (9, ("碱液", "NaOH", "中和", "吸收", "T-209", "事故稀释槽", "V-399", "排放")),
)


def tokenize_sop_text(text: str) -> list[str]:
    """Extract equipment tags, chemical formulas, thresholds, and Chinese unigrams+bigrams."""
    base_tokens = [tok.lower() for tok in DOMAIN_TOKEN_RE.findall(text)]
    enriched: list[str] = list(base_tokens)
    for i in range(len(base_tokens) - 1):
        a, b = base_tokens[i], base_tokens[i + 1]
        if len(a) == 1 and len(b) == 1 and "\u4e00" <= a <= "\u9fa5" and "\u4e00" <= b <= "\u9fa5":
            enriched.append(a + b)
    return enriched


def encode_process_vector(text: str, feature_dim: int = 64) -> list[float]:
    """Encode chemical SOP text or query into an L2-normalized dense process feature vector."""
    dim = max(16, feature_dim)
    vec = [0.0] * dim
    lower_text = text.lower()

    # Dedicated semantic concept dimensions [0..9] for process safety signals.
    for slot_idx, keywords in PROCESS_CONCEPT_CLUSTERS:
        hits = sum(1 for kw in keywords if kw.lower() in lower_text)
        if hits > 0:
            vec[slot_idx] += math.log1p(hits) * 2.2

    # Signed feature hashing into remaining dimensions [10..dim-1].
    tokens = tokenize_sop_text(text)
    hash_span = dim - 10
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        bucket = 10 + (int.from_bytes(digest[:4], "little") % hash_span)
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        weight = 1.8 if ("-" in tok or "℃" in tok or "₂" in tok or "₃" in tok) else 1.0
        vec[bucket] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    return max(-1.0, min(1.0, dot))


def score_bm25(
    query_tokens: list[str],
    doc_token_lists: list[list[str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Compute Okapi BM25 lexical relevance scores across candidate chunks."""
    n_docs = len(doc_token_lists)
    if n_docs == 0:
        return []
    doc_freqs: Counter[str] = Counter()
    doc_counters: list[Counter[str]] = []
    for toks in doc_token_lists:
        cnt = Counter(toks)
        doc_counters.append(cnt)
        for term in cnt:
            doc_freqs[term] += 1

    avgdl = sum(len(t) for t in doc_token_lists) / float(n_docs)
    avgdl = max(avgdl, 1.0)
    unique_query = list(dict.fromkeys(query_tokens))
    scores: list[float] = []

    for toks, cnt in zip(doc_token_lists, doc_counters):
        dl = float(len(toks))
        total = 0.0
        for term in unique_query:
            tf = float(cnt.get(term, 0))
            if tf <= 0.0:
                continue
            df = float(doc_freqs.get(term, 0))
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            total += idf * ((tf * (k1 + 1.0)) / denom)
        scores.append(total)
    return scores


def compute_average_ranks(scores_by_id: dict[str, float]) -> dict[str, float]:
    """Assign 1-based descending ranks with average rank on exact ties (invariant to positive scaling)."""
    ordered = sorted(scores_by_id.items(), key=lambda kv: (-kv[1], kv[0]))
    ranks: dict[str, float] = {}
    i = 0
    n = len(ordered)
    while i < n:
        j = i + 1
        while j < n and math.isclose(ordered[j][1], ordered[i][1], rel_tol=1e-12, abs_tol=1e-12):
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for idx in range(i, j):
            ranks[ordered[idx][0]] = avg_rank
        i = j
    return ranks


def fuse_heterogeneous_scores(
    lexical_scores: dict[str, float],
    dense_scores: dict[str, float],
    config: RetrievalConfig,
) -> dict[str, tuple[float, int, int]]:
    """Fuse lexical and dense scores via scale-invariant RRF or empirical quantile ranking."""
    config.validate()
    ids = sorted(set(lexical_scores) | set(dense_scores))
    if not ids:
        return {}
    lex_full = {cid: float(lexical_scores.get(cid, 0.0)) for cid in ids}
    dense_full = {cid: float(dense_scores.get(cid, 0.0)) for cid in ids}

    lex_ranks = compute_average_ranks(lex_full)
    dense_ranks = compute_average_ranks(dense_full)
    w_sum = config.lexical_weight + config.dense_weight
    w_lex = config.lexical_weight / w_sum
    w_dense = config.dense_weight / w_sum

    fused: dict[str, tuple[float, int, int]] = {}
    n = len(ids)
    for cid in ids:
        rl = lex_ranks[cid]
        rd = dense_ranks[cid]
        if config.fusion_method == "rrf":
            score = w_lex / (config.rrf_k + rl) + w_dense / (config.rrf_k + rd)
        else:
            denom = float(max(1, n - 1))
            ql = 1.0 if n == 1 else (n - rl) / denom
            qd = 1.0 if n == 1 else (n - rd) / denom
            score = w_lex * ql + w_dense * qd
        fused[cid] = (score, int(round(rl)), int(round(rd)))
    return fused


def naive_linear_fuse(
    lexical_scores: dict[str, float],
    dense_scores: dict[str, float],
    lexical_weight: float = 0.52,
    dense_weight: float = 0.48,
) -> dict[str, float]:
    """Scale-sensitive baseline linear weighted sum (used for anti-naive ablation comparison)."""
    ids = sorted(set(lexical_scores) | set(dense_scores))
    return {
        cid: lexical_weight * float(lexical_scores.get(cid, 0.0))
        + dense_weight * float(dense_scores.get(cid, 0.0))
        for cid in ids
    }


def hybrid_retrieve_chunks(
    query: str,
    chunks: list[SopChunk],
    config: RetrievalConfig,
    lexical_scale: float = 1.0,
    dense_scale: float = 1.0,
) -> HybridRetrievalResult:
    """Rank candidate active chunks using BM25 + dense process cosine + scale-invariant fusion."""
    config.validate()
    if not chunks:
        return HybridRetrievalResult(
            query=query,
            fusion_method=config.fusion_method,
            candidate_pool_size=0,
            hits=(),
        )

    query_tokens = tokenize_sop_text(query)
    doc_texts = [f"{c.title} {c.step_label} {c.text}" for c in chunks]
    doc_token_lists = [tokenize_sop_text(txt) for txt in doc_texts]
    bm25_raw = score_bm25(query_tokens, doc_token_lists, k1=config.bm25_k1, b=config.bm25_b)

    query_vec = encode_process_vector(query, config.feature_dim)
    dense_raw = [
        cosine_similarity(query_vec, encode_process_vector(txt, config.feature_dim))
        for txt in doc_texts
    ]

    lex_map = {c.chunk_id: s * lexical_scale for c, s in zip(chunks, bm25_raw)}
    dense_map = {c.chunk_id: s * dense_scale for c, s in zip(chunks, dense_raw)}
    fused_map = fuse_heterogeneous_scores(lex_map, dense_map, config)

    # Also compute an uncalibrated raw retrieval evidence logit for downstream calibration.
    max_bm25 = max(bm25_raw) if bm25_raw else 1.0
    scored: list[ScoredChunk] = []
    for chunk, raw_b, raw_d in zip(chunks, bm25_raw, dense_raw):
        f_score, r_lex, r_dense = fused_map[chunk.chunk_id]
        norm_b = (raw_b / max_bm25) if max_bm25 > 1e-9 else 0.0
        # Overconfident raw logit intentionally spans [-2.0, +4.2] prior to temperature scaling.
        raw_logit = 3.2 * norm_b + 2.8 * max(0.0, raw_d) - 1.35
        scored.append(
            ScoredChunk(
                chunk=chunk,
                lexical_score=lex_map[chunk.chunk_id],
                dense_score=dense_map[chunk.chunk_id],
                lexical_rank=r_lex,
                dense_rank=r_dense,
                fused_score=f_score,
                raw_logit=raw_logit,
            )
        )

    scored.sort(key=lambda item: (-item.fused_score, item.chunk.chunk_id))
    return HybridRetrievalResult(
        query=query,
        fusion_method=config.fusion_method,
        candidate_pool_size=len(chunks),
        hits=tuple(scored[: config.top_k]),
    )
