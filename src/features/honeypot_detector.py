"""
Honeypot detection: identifies candidates with subtly impossible profiles.
Spec says ~80 such profiles exist; honeypot rate > 10% in top-100 = disqualification.
Detection methods derived from spec hints: impossible timelines, expert skill with 0 months, etc.
"""

from typing import Dict, List


def _timeline_inconsistency(candidate: Dict) -> bool:
    """
    Total career months significantly exceeds YOE * 12.
    Allows 18-month slack for overlapping roles (part-time, freelance).
    """
    yoe = candidate["profile"].get("years_of_experience", 0)
    total_months = sum(
        j.get("duration_months", 0) for j in candidate.get("career_history", [])
    )
    return total_months > (yoe * 12) + 18


def _impossible_skill_flag(candidate: Dict) -> bool:
    """
    Expert proficiency in a skill but 0 months of usage.
    Spec example: 'expert proficiency in 10 skills with 0 years used'.
    """
    for skill in candidate.get("skills", []):
        if (
            skill.get("proficiency", "") == "expert"
            and skill.get("duration_months", 1) == 0
        ):
            return True
    return False


def _suspiciously_perfect(candidate: Dict) -> bool:
    """
    All behavioral signals simultaneously at their theoretical maximum.
    A real candidate almost never hits 100/100 on every dimension.
    """
    sig = candidate.get("redrob_signals", {})
    return (
        sig.get("profile_completeness_score", 0) == 100
        and sig.get("github_activity_score", -1) == 100
        and sig.get("recruiter_response_rate", 0) == 1.0
        and sig.get("offer_acceptance_rate", -1) == 1.0
        and sig.get("interview_completion_rate", 0) == 1.0
    )


def _education_year_anomaly(candidate: Dict) -> bool:
    """End year before start year, or years far outside valid range."""
    for edu in candidate.get("education", []):
        sy = edu.get("start_year", 2000)
        ey = edu.get("end_year", 2000)
        if ey < sy:
            return True
        if sy < 1970 or ey > 2028:
            return True
    return False


def _expert_skills_without_any_duration(candidate: Dict) -> bool:
    """Many expert skills all with 0 duration — mass-stamped honeypot pattern."""
    expert_zero = sum(
        1 for s in candidate.get("skills", [])
        if s.get("proficiency") == "expert" and s.get("duration_months", 1) == 0
    )
    return expert_zero >= 5


def is_honeypot(candidate: Dict) -> bool:
    """Return True if this candidate should be treated as a honeypot (score = 0)."""
    return (
        _timeline_inconsistency(candidate)
        or _impossible_skill_flag(candidate)
        or _suspiciously_perfect(candidate)
        or _education_year_anomaly(candidate)
        or _expert_skills_without_any_duration(candidate)
    )


def honeypot_features(candidate: Dict) -> Dict[str, float]:
    """Return honeypot sub-signals for logging/debugging."""
    return {
        "honeypot_timeline":     1.0 if _timeline_inconsistency(candidate) else 0.0,
        "honeypot_skill":        1.0 if _impossible_skill_flag(candidate) else 0.0,
        "honeypot_perfect":      1.0 if _suspiciously_perfect(candidate) else 0.0,
        "honeypot_edu":          1.0 if _education_year_anomaly(candidate) else 0.0,
        "honeypot_expert_zero":  1.0 if _expert_skills_without_any_duration(candidate) else 0.0,
        "is_honeypot":           1.0 if is_honeypot(candidate) else 0.0,
    }
