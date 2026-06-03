"""
Stage 0: Rapid role exclusion.
Removes obviously irrelevant profiles before BM25 indexing.
100,000 → ~20,000-25,000 candidates in ~5 seconds (pure Python, no ML).
"""

from typing import List, Dict

from config.jd_config import EXCLUDED_TITLE_TERMS

# Minimum YOE: JD says 5-9, but we keep 3+ to avoid missing late bloomers
MIN_YOE = 2.5
# Maximum YOE: the JD explicitly says some roles are still in scope at 15+ if signals are strong;
# keep broad upper bound but we'll down-weight via yoe_fit_score in Stage 3
MAX_YOE = 20.0


def _title_is_excluded(title: str) -> bool:
    t = title.lower()
    return any(term in t for term in EXCLUDED_TITLE_TERMS)


def filter_stage0(candidates: List[Dict]) -> List[Dict]:
    """
    Returns the subset of candidates that pass initial role/YOE filters.
    Keeps borderline cases — Stage 1 BM25 will further narrow the pool.
    """
    kept = []
    for c in candidates:
        profile = c["profile"]
        yoe = profile.get("years_of_experience", 0)
        title = profile.get("current_title", "")

        # Hard YOE bounds
        if yoe < MIN_YOE or yoe > MAX_YOE:
            continue

        # Exclude clearly irrelevant role titles
        if _title_is_excluded(title):
            continue

        kept.append(c)

    return kept
