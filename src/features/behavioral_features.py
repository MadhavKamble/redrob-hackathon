"""
Behavioral and availability features from redrob_signals.
These act as multipliers — a technically perfect candidate who is inactive is not hireable.
"""

import math
from datetime import date, datetime
from typing import Dict

from config.jd_config import PREFERRED_CITIES

REFERENCE_DATE = date(2026, 6, 3)  # today per system context


def _days_since(date_str: str) -> float:
    """Parse ISO date string and return days since REFERENCE_DATE."""
    try:
        d = datetime.strptime(date_str[:10], "%Y-%m-%d").date()
        return max(0, (REFERENCE_DATE - d).days)
    except Exception:
        return 365  # default: assume inactive


def _recency_score(last_active: str) -> float:
    """Exponential decay: 0 days ago = 1.0, 90 days = ~0.37, 180 days = ~0.14."""
    days = _days_since(last_active)
    return math.exp(-days / 90.0)


def _notice_period_score(days: int) -> float:
    """JD says sub-30 is ideal; 30+ raises the bar."""
    if days <= 15:
        return 1.00
    if days <= 30:
        return 0.90
    if days <= 60:
        return 0.70
    if days <= 90:
        return 0.50
    if days <= 120:
        return 0.30
    return 0.15


def _city_fit_score(location: str, country: str, willing_to_relocate: bool) -> float:
    """Score based on proximity to Pune/Noida (JD preferred locations)."""
    loc = location.lower()
    if any(city in loc for city in PREFERRED_CITIES):
        return 1.0
    if country.lower() == "india":
        return 0.70
    if willing_to_relocate:
        return 0.45
    return 0.20


def _work_mode_fit(preferred_mode: str) -> float:
    """JD is hybrid; flexible/hybrid = best fit."""
    m = preferred_mode.lower()
    if m in ("hybrid", "flexible"):
        return 1.0
    if m == "onsite":
        return 0.75
    if m == "remote":
        return 0.55
    return 0.50


def extract_behavioral_features(candidate: Dict) -> Dict[str, float]:
    sig = candidate.get("redrob_signals", {})
    profile = candidate["profile"]

    last_active = sig.get("last_active_date", "2020-01-01")
    notice_days = sig.get("notice_period_days", 90)
    github_raw = sig.get("github_activity_score", -1)
    response_rate = sig.get("recruiter_response_rate", 0.0)
    saved_30d = sig.get("saved_by_recruiters_30d", 0)
    views_30d = sig.get("profile_views_received_30d", 0)
    apps_30d = sig.get("applications_submitted_30d", 0)
    interview_cr = sig.get("interview_completion_rate", 0.5)
    offer_ar = sig.get("offer_acceptance_rate", -1)
    open_to_work = sig.get("open_to_work_flag", False)
    completeness = sig.get("profile_completeness_score", 0)
    verified_email = sig.get("verified_email", False)
    verified_phone = sig.get("verified_phone", False)
    linkedin = sig.get("linkedin_connected", False)
    work_mode = sig.get("preferred_work_mode", "flexible")
    willing_relocate = sig.get("willing_to_relocate", False)

    location = profile.get("location", "")
    country = profile.get("country", "India")

    # GitHub: -1 means no GitHub; normalize to 0-1
    github_score = github_raw / 100.0 if github_raw >= 0 else 0.0

    # Recruiter interest: log-normalized combination of saves and views
    recruiter_interest = (
        math.log1p(saved_30d) + 0.3 * math.log1p(views_30d)
    ) / math.log1p(50)  # saturates at ~50 saves+views
    recruiter_interest = min(1.0, recruiter_interest)

    # Application activity: log-normalized
    app_activity = min(1.0, math.log1p(apps_30d) / math.log1p(10))

    # Offer acceptance rate: -1 = no history; treat as neutral 0.6
    offer_score = offer_ar if offer_ar >= 0 else 0.6

    verification_score = (int(verified_email) + int(verified_phone) + int(linkedin)) / 3.0

    return {
        "recency_score":           _recency_score(last_active),
        "notice_period_score":     _notice_period_score(notice_days),
        "github_score":            github_score,
        "recruiter_response_score":response_rate,
        "recruiter_interest_score":recruiter_interest,
        "app_activity_score":      app_activity,
        "interview_completion_score": interview_cr,
        "offer_acceptance_score":  offer_score,
        "open_to_work":            1.0 if open_to_work else 0.0,
        "profile_completeness":    completeness / 100.0,
        "verification_score":      verification_score,
        "city_fit_score":          _city_fit_score(location, country, willing_relocate),
        "work_mode_fit":           _work_mode_fit(work_mode),
        "willing_to_relocate":     1.0 if willing_relocate else 0.0,
        # Raw values for reasoning generation
        "notice_period_days_raw":  float(notice_days),
        "last_active_days_raw":    float(_days_since(last_active)),
    }
