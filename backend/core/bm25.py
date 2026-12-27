"""Pure-Python Okapi BM25 scorer and Reciprocal Rank Fusion (RRF).

Implemented from scratch without external retrieval libraries so dense,
lexical, and hybrid retrieval can be compared transparently.
"""

from __future__ import annotations

import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "with",
    }
)


def tokenize_bm25(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms, removing basic stopwords."""
    raw_tokens = TOKEN_RE.findall(text.lower())
    filtered = [tok for tok in raw_tokens if tok not in STOPWORDS]
    return filtered if filtered else raw_tokens


def compute_bm25_scores(
    documents: list[str],
    query: str,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Compute Okapi BM25 relevance scores for each document against ``query``."""
    num_docs = len(documents)
    if num_docs == 0:
        return []

    query_terms = tokenize_bm25(query)
    if not query_terms:
        return [0.0] * num_docs

    doc_tokens = [tokenize_bm25(doc) for doc in documents]
    doc_lengths = [len(tokens) for tokens in doc_tokens]
    avg_dl = (sum(doc_lengths) / num_docs) if num_docs > 0 else 0.0
    if avg_dl == 0.0:
        return [0.0] * num_docs

    term_freqs = [Counter(tokens) for tokens in doc_tokens]
    doc_freqs: Counter[str] = Counter()
    for tf in term_freqs:
        for term in tf:
            doc_freqs[term] += 1

    scores = [0.0] * num_docs
    unique_query_terms = set(query_terms)

    for term in unique_query_terms:
        df = doc_freqs.get(term, 0)
        if df == 0:
            continue
        # Non-negative Lucene-style IDF variant
        idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
        for i in range(num_docs):
            tf = term_freqs[i].get(term, 0)
            if tf == 0:
                continue
            dl_norm = 1.0 - b + b * (doc_lengths[i] / avg_dl)
            scores[i] += idf * ((tf * (k1 + 1.0)) / (tf + k1 * dl_norm))

    return scores


def reciprocal_rank_fusion(
    rankings: list[list[int]],
    k_rrf: int = 60,
) -> list[tuple[int, float]]:
    """Fuse multiple ordered lists of document indices using Reciprocal Rank Fusion.

    Returns ``(doc_index, rrf_score)`` sorted strictly descending by score.
    """
    if k_rrf <= 0:
        raise ValueError("k_rrf must be positive.")

    fused: dict[int, float] = {}
    for ranking in rankings:
        seen: set[int] = set()
        for rank_zero, doc_idx in enumerate(ranking):
            if doc_idx in seen:
                continue
            seen.add(doc_idx)
            fused[doc_idx] = fused.get(doc_idx, 0.0) + (1.0 / (k_rrf + rank_zero + 1))

    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))
