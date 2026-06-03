"""
Text-based feature extraction from candidate profile text fields.
All features operate on the concatenated career text (headline + summary + descriptions).
"""

import re
import math
from typing import Dict, Any

from config.jd_config import (
    IR_KEYWORDS, PRODUCTION_KEYWORDS, EVAL_KEYWORDS,
    EMBEDDING_KEYWORDS, LTR_KEYWORDS, VECTOR_DB_KEYWORDS,
    LLM_ONLY_KEYWORDS, RESEARCH_KEYWORDS, CV_SPEECH_KEYWORDS,
)


def _get_career_text(candidate: Dict) -> str:
    """Concatenate all text fields relevant for IR analysis."""
    parts = [
        candidate["profile"].get("headline", ""),
        candidate["profile"].get("summary", ""),
    ]
    for job in candidate.get("career_history", []):
        parts.append(job.get("description", ""))
        parts.append(job.get("title", ""))
    return " ".join(parts).lower()


def _count_keyword_hits(text: str, keywords: list) -> int:
    """Count total occurrences of any keyword in text."""
    total = 0
    for kw in keywords:
        total += len(re.findall(r'\b' + re.escape(kw) + r'\b', text))
    return total


def _word_count(text: str) -> int:
    return max(1, len(text.split()))


def extract_text_features(candidate: Dict) -> Dict[str, float]:
    """Return all text-based features as a flat dict of floats."""
    text = _get_career_text(candidate)
    wc = _word_count(text)

    # ── Raw counts ────────────────────────────────────────────────────────────
    ir_hits = _count_keyword_hits(text, IR_KEYWORDS)
    prod_hits = _count_keyword_hits(text, PRODUCTION_KEYWORDS)
    eval_hits = _count_keyword_hits(text, EVAL_KEYWORDS)
    embed_hits = _count_keyword_hits(text, EMBEDDING_KEYWORDS)
    ltr_hits = _count_keyword_hits(text, LTR_KEYWORDS)
    vdb_hits = _count_keyword_hits(text, VECTOR_DB_KEYWORDS)
    research_hits = _count_keyword_hits(text, RESEARCH_KEYWORDS)
    llm_hits = _count_keyword_hits(text, LLM_ONLY_KEYWORDS)
    cv_speech_hits = _count_keyword_hits(text, CV_SPEECH_KEYWORDS)

    # Sub-groups for ranking/retrieval specifically
    ranking_hits = _count_keyword_hits(text, [
        "ranking", "ranker", "ranked", "rerank", "re-rank", "learning-to-rank",
        "lambdamart", "ranking model", "ranking system",
    ])
    retrieval_hits = _count_keyword_hits(text, [
        "retrieval", "retrieve", "bm25", "dense retrieval", "sparse retrieval",
        "hybrid retrieval", "information retrieval", "dense passage retrieval",
    ])
    recommendation_hits = _count_keyword_hits(text, [
        "recommendation", "recommender", "collaborative filtering",
        "matrix factorization", "item-to-item", "user-to-item",
    ])

    # ── Density features (keyword hits per 100 words) ─────────────────────────
    ir_density = ir_hits / wc * 100
    prod_density = prod_hits / wc * 100
    eval_density = eval_hits / wc * 100
    research_density = research_hits / wc * 100

    # ── Normalized log features for rare but high-signal terms ────────────────
    def lognorm(x: int) -> float:
        return math.log1p(x) / math.log1p(20)  # saturates at ~20 hits → 1.0

    # ── LLM-only penalty detection ────────────────────────────────────────────
    # Penalize if LLM buzzwords dominate AND there's no prior IR signal
    yoe = candidate["profile"].get("years_of_experience", 0)
    llm_only_no_ir = (
        llm_hits >= 3
        and ir_hits <= 2
        and yoe < 3.5
    )

    # ── CV/Speech without NLP/IR penalty ─────────────────────────────────────
    cv_speech_no_nlp = (
        cv_speech_hits >= 3
        and ir_hits <= 2
    )

    # ── Research-heavy profile ────────────────────────────────────────────────
    # research_ratio: 0→no research mentions, 1→heavy research, penalized if no production
    has_production = prod_hits >= 2
    if research_hits > 0 and not has_production:
        research_ratio = min(1.0, research_density / 3.0)
    else:
        research_ratio = 0.0

    return {
        # Density scores (0–1 scale via capping)
        "ir_keyword_density":        min(1.0, ir_density / 5.0),
        "production_signal_density": min(1.0, prod_density / 4.0),

        # Log-normalized mention counts
        "ranking_mentions_norm":     lognorm(ranking_hits),
        "retrieval_mentions_norm":   lognorm(retrieval_hits),
        "eval_framework_norm":       lognorm(eval_hits),
        "embedding_mentions_norm":   lognorm(embed_hits),
        "ltr_mentions_norm":         lognorm(ltr_hits),
        "vector_db_mentions_norm":   lognorm(vdb_hits),

        # Raw counts (for penalty logic)
        "ir_hits_raw":               float(ir_hits),
        "research_hits_raw":         float(research_hits),
        "llm_hits_raw":              float(llm_hits),
        "cv_speech_hits_raw":        float(cv_speech_hits),
        "recommendation_hits_raw":   float(recommendation_hits),

        # Penalty flags
        "research_ratio":            research_ratio,
        "llm_only_no_ir":            1.0 if llm_only_no_ir else 0.0,
        "cv_speech_no_nlp":          1.0 if cv_speech_no_nlp else 0.0,
    }
