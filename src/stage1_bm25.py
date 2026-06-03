"""
Stage 1: BM25 retrieval.
Builds an index over career text and retrieves the top-K candidates most relevant
to the JD's IR/ranking/retrieval vocabulary.
~20,000 → 2,000 candidates in ~15-20 seconds using rank-bm25.
"""

import re
from typing import List, Dict, Tuple

from rank_bm25 import BM25Okapi

from config.jd_config import BM25_QUERY_TERMS

# Extra stopwords to skip in tokenization (avoids noise tokens dominating IDF)
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "with",
    "on", "at", "by", "from", "is", "was", "are", "were", "be",
    "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "i", "we", "our", "my",
    "this", "that", "it", "its", "as", "but", "not", "also",
    "more", "than", "which", "who", "how", "what", "when",
}


def _build_doc_text(candidate: Dict) -> str:
    """Concatenate all searchable text fields for a candidate."""
    parts = [
        candidate["profile"].get("headline", ""),
        candidate["profile"].get("summary", ""),
    ]
    for job in candidate.get("career_history", []):
        parts.append(job.get("title", ""))
        parts.append(job.get("description", ""))
    # Include skill names — but since they're uniform noise, they'll have near-zero IDF weight
    for skill in candidate.get("skills", []):
        parts.append(skill.get("name", ""))
    return " ".join(parts)


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9\-'\.]*[a-z0-9]|[a-z0-9]", text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


def retrieve_top_k(
    candidates: List[Dict],
    k: int = 2000,
) -> List[Tuple[Dict, float]]:
    """
    Build BM25 index over the candidate pool and return the top-K
    (candidate, bm25_score) tuples sorted descending by score.
    """
    corpus = [_tokenize(_build_doc_text(c)) for c in candidates]
    bm25 = BM25Okapi(corpus)

    query_tokens = _tokenize(" ".join(BM25_QUERY_TERMS))
    scores = bm25.get_scores(query_tokens)

    # Pair each candidate with its BM25 score and sort
    paired = list(zip(candidates, scores.tolist()))
    paired.sort(key=lambda x: x[1], reverse=True)

    # Normalise scores to 0-1 using the max in this candidate pool
    max_score = paired[0][1] if paired and paired[0][1] > 0 else 1.0
    normalised = [(c, s / max_score) for c, s in paired[:k]]

    return normalised
