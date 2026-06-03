"""
Stage 2: Full feature extraction for BM25-shortlisted candidates.
Merges text, career, behavioral, and honeypot features into a single flat dict per candidate.
"""

from typing import Dict, Tuple

from src.features.text_features import extract_text_features
from src.features.career_features import extract_career_features
from src.features.behavioral_features import extract_behavioral_features
from src.features.honeypot_detector import honeypot_features


def extract_all_features(candidate: Dict, bm25_score: float) -> Dict[str, float]:
    """
    Returns a merged feature dict for a single candidate.
    bm25_score is the normalised (0-1) BM25 score from Stage 1.
    """
    features: Dict[str, float] = {"bm25_score": bm25_score}
    features.update(extract_text_features(candidate))
    features.update(extract_career_features(candidate))
    features.update(extract_behavioral_features(candidate))
    features.update(honeypot_features(candidate))
    return features
