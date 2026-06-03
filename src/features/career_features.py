"""
Career pattern feature extraction: company types, stability, title relevance, YOE fit.
"""

import math
import re
from typing import Dict, Any, List

from config.jd_config import (
    CONSULTING_FIRMS, TITLE_IR_SCORES, RESEARCH_KEYWORDS,
)


def _title_ir_score(title: str) -> float:
    """Map a job title to an IR-relevance score using ordered pattern matching."""
    t = title.lower().strip()
    for pattern, score in TITLE_IR_SCORES:
        if pattern in t:
            return score
    return 0.05  # default: mostly irrelevant


def _is_consulting_company(company_name: str) -> bool:
    name = company_name.lower().strip()
    return any(firm in name for firm in CONSULTING_FIRMS)


def _yoe_fit(yoe: float) -> float:
    """Gaussian centered at 6.5 years (JD sweet spot), sigma=2.5."""
    return math.exp(-0.5 * ((yoe - 6.5) / 2.5) ** 2)


def _career_stability(career_history: List[Dict]) -> float:
    """Average tenure per role in months, normalized to 0-1 (18 months = 1.0)."""
    if not career_history:
        return 0.5
    durations = [j.get("duration_months", 0) for j in career_history]
    avg = sum(durations) / len(durations)
    return min(1.0, avg / 18.0)


def _title_inflation(career_history: List[Dict]) -> bool:
    """
    Detect rapid title-chasing: 3+ company switches each within 15 months
    AND each switch brought a title seniority increase.
    """
    if len(career_history) < 3:
        return False

    SENIORITY = {
        "junior": 1, "associate": 2, "": 3, "senior": 4,
        "lead": 5, "staff": 6, "principal": 7, "director": 8,
    }

    def seniority(title: str) -> int:
        t = title.lower()
        for kw, score in SENIORITY.items():
            if kw and kw in t:
                return score
        return 3

    short_switches = 0
    seniority_jumps = 0
    sorted_ch = sorted(career_history, key=lambda j: j.get("start_date", ""))
    for i in range(1, len(sorted_ch)):
        prev_dur = sorted_ch[i - 1].get("duration_months", 99)
        prev_seniority = seniority(sorted_ch[i - 1].get("title", ""))
        cur_seniority = seniority(sorted_ch[i].get("title", ""))
        if prev_dur <= 15:
            short_switches += 1
        if cur_seniority > prev_seniority:
            seniority_jumps += 1

    return short_switches >= 2 and seniority_jumps >= 2


def _is_research_only(career_history: List[Dict]) -> bool:
    """True if every role appears to be pure research (no product company)."""
    if not career_history:
        return False
    for job in career_history:
        desc = job.get("description", "").lower()
        industry = job.get("industry", "").lower()
        # If any role mentions production signals, they're not pure research
        if any(kw in desc for kw in ["production", "shipped", "deployed", "real users", "a/b"]):
            return False
        # If industry is not academia/research, assume product
        if industry and "research" not in industry and "academic" not in industry:
            return False
    return True


def _product_company_fraction(career_history: List[Dict]) -> float:
    """Fraction of total career months spent at non-consulting product companies."""
    if not career_history:
        return 0.5
    total_months = sum(j.get("duration_months", 0) for j in career_history)
    if total_months == 0:
        return 0.5
    product_months = sum(
        j.get("duration_months", 0)
        for j in career_history
        if not _is_consulting_company(j.get("company", ""))
    )
    return product_months / total_months


def extract_career_features(candidate: Dict) -> Dict[str, float]:
    career = candidate.get("career_history", [])
    profile = candidate["profile"]
    yoe = profile.get("years_of_experience", 0)

    current_title = profile.get("current_title", "")
    current_company = profile.get("current_company", "")

    # Title scores
    current_title_ir = _title_ir_score(current_title)
    career_best_title = max(
        [_title_ir_score(j.get("title", "")) for j in career] + [current_title_ir]
    )

    # Consulting checks
    is_consulting_only = all(_is_consulting_company(j.get("company", "")) for j in career) if career else False
    current_at_consulting = _is_consulting_company(current_company)

    return {
        "current_title_ir_score":  current_title_ir,
        "career_best_title_score": career_best_title,
        "yoe_fit_score":           _yoe_fit(yoe),
        "product_company_fraction":_product_company_fraction(career),
        "career_stability_score":  _career_stability(career),
        "is_consulting_only":      1.0 if is_consulting_only else 0.0,
        "current_at_consulting":   1.0 if current_at_consulting else 0.0,
        "title_inflation":         1.0 if _title_inflation(career) else 0.0,
        "is_research_only":        1.0 if _is_research_only(career) else 0.0,
        "yoe_raw":                 float(yoe),
    }
