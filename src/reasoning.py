"""
Evidence-based reasoning generator.
Every claim must be traceable to actual profile data — no hallucination.
Reasoning varies per candidate; no two strings should be identical.
"""

import re
from typing import Dict, List, Optional

from config.jd_config import CONSULTING_FIRMS


def _extract_best_ir_sentence(career_history: List[Dict]) -> Optional[str]:
    """Find the most relevant sentence from career descriptions containing IR keywords."""
    IR_SIGNALS = [
        "ranking", "retrieval", "recommendation", "search", "embedding",
        "bm25", "vector", "deployed", "shipped", "a/b", "ndcg", "map", "mrr",
        "collaborative", "learning-to-rank", "lambdamart", "discovery",
    ]
    best = None
    best_count = 0
    for job in career_history:
        desc = job.get("description", "")
        sentences = re.split(r'[.!?\n]', desc)
        for sent in sentences:
            s = sent.lower().strip()
            if len(s) < 20:
                continue
            count = sum(1 for kw in IR_SIGNALS if kw in s)
            if count > best_count:
                best_count = count
                best = sent.strip()
    return best


def _current_role_summary(candidate: Dict) -> str:
    profile = candidate["profile"]
    title = profile.get("current_title", "engineer")
    company = profile.get("current_company", "their current firm")
    yoe = profile.get("years_of_experience", 0)
    return f"{title} at {company} ({yoe:.0f} yrs exp)"


def _concerns(candidate: Dict, features: Dict) -> List[str]:
    concerns = []
    notice = features.get("notice_period_days_raw", 90)
    if notice > 60:
        concerns.append(f"{int(notice)}-day notice period")
    inactive_days = features.get("last_active_days_raw", 0)
    if inactive_days > 90:
        concerns.append(f"last active {int(inactive_days)} days ago")
    if features.get("current_at_consulting", 0.0) == 1.0:
        concerns.append("currently at a consulting firm")
    country = candidate["profile"].get("country", "India")
    willing = candidate.get("redrob_signals", {}).get("willing_to_relocate", False)
    if country.lower() != "india" and not willing:
        concerns.append("outside India, not flagged as willing to relocate")
    return concerns


def generate_reasoning(
    candidate: Dict,
    features: Dict,
    rank: int,
) -> str:
    """Generate a 1-2 sentence evidence-based reasoning string for this candidate."""
    profile = candidate["profile"]
    career = candidate.get("career_history", [])
    sig = candidate.get("redrob_signals", {})

    role_summary = _current_role_summary(candidate)
    best_sentence = _extract_best_ir_sentence(career)
    concerns = _concerns(candidate, features)

    # Strength: what makes them a good fit
    title_score = features.get("current_title_ir_score", 0.0)
    ir_density = features.get("ir_keyword_density", 0.0)
    github = features.get("github_score", 0.0)
    open_to_work = sig.get("open_to_work_flag", False)

    # Build strength part
    strength_parts = []

    if best_sentence:
        # Truncate if very long
        snippet = (best_sentence[:160] + "…") if len(best_sentence) > 160 else best_sentence
        strength_parts.append(f'career history shows: "{snippet}"')
    elif title_score >= 0.75:
        strength_parts.append(f"strong IR/ML title match")
    elif ir_density > 0.2:
        strength_parts.append(f"career descriptions contain dense IR/ranking vocabulary")

    if github > 0.4:
        strength_parts.append(f"GitHub activity score {sig.get('github_activity_score', 0)}/100 validates technical depth")

    if open_to_work:
        strength_parts.append("actively open to work")

    product_frac = features.get("product_company_fraction", 0.5)
    if product_frac >= 0.85 and features.get("is_consulting_only", 0) == 0:
        strength_parts.append("entirely at product companies")

    # Compose first sentence
    if strength_parts:
        first = f"{role_summary}; {'; '.join(strength_parts[:2])}."
    else:
        first = f"{role_summary}; adjacent ML background with limited direct IR experience."

    # Compose concern sentence
    if concerns:
        second = f"Concerns: {', '.join(concerns)}."
    else:
        rr = sig.get("recruiter_response_rate", 0)
        second = f"Strong platform signals (response rate {rr:.0%}, profile completeness {sig.get('profile_completeness_score', 0):.0f}/100)."

    # For lower ranks, be honest about the gap
    if rank > 50:
        second = (second or "") + " Included for breadth coverage; borderline fit on IR specificity."

    return f"{first} {second}"
