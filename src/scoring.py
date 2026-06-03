"""
Stage 3 scoring: weighted feature combination + multiplicative penalties → final score.
Weights are derived from JD importance analysis, not arbitrary.
"""

from typing import Dict

from config.jd_config import WEIGHTS, PENALTIES


def compute_score(features: Dict[str, float]) -> float:
    """
    Compute the final candidate score (0-1 range before penalties).
    Uses WEIGHTS from jd_config, then applies PENALTIES multiplicatively.
    Returns 0.0 immediately for confirmed honeypots.
    """
    # Honeypot: hard zero — they should never enter the top 100
    if features.get("is_honeypot", 0.0) == 1.0:
        return 0.0

    # Weighted base score
    base = 0.0
    for feat, weight in WEIGHTS.items():
        val = features.get(feat, 0.0)
        # research_ratio_inverted: we want to reward low research ratio
        if feat == "research_ratio_inverted":
            val = 1.0 - features.get("research_ratio", 0.0)
        base += weight * val

    # Tiny additive bonuses for strong availability signals (max +8%)
    if features.get("open_to_work", 0.0) > 0:
        base += 0.04 * base
    if features.get("app_activity_score", 0.0) > 0.3:
        base += 0.02 * base

    # Multiplicative penalties for confirmed disqualifiers
    penalty_multiplier = 1.0

    if features.get("is_consulting_only", 0.0) == 1.0:
        penalty_multiplier *= PENALTIES["is_consulting_only"]

    if features.get("is_research_only", 0.0) == 1.0:
        penalty_multiplier *= PENALTIES["is_research_only"]

    if features.get("llm_only_no_ir", 0.0) == 1.0:
        penalty_multiplier *= PENALTIES["llm_only_no_ir"]

    if features.get("cv_speech_no_nlp", 0.0) == 1.0:
        penalty_multiplier *= PENALTIES["cv_speech_no_nlp"]

    if features.get("title_inflation", 0.0) == 1.0:
        penalty_multiplier *= PENALTIES["title_inflation"]

    score = base * penalty_multiplier

    # Clamp to [0, 1]
    return max(0.0, min(1.0, score))
