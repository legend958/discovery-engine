"""Hard constraint gate and scope exclusions (PRD §3, ADR-4/ADR-6).

The gate screens *proposed opportunity language* only. Verbatim customer
quotes are evidence, not recommendations, so a quote that happens to mention
a discount must not cause a customer-side idea to be rejected. Scope
exclusions (InstaHelp, redos, warranty, refunds) are applied to evidence
before clustering and ranking so out-of-scope bookings cannot influence the
result.
"""

from __future__ import annotations

import re
from typing import Sequence

from src.analysis.models import ConstraintDecision

PROHIBITED_PATTERNS: tuple[tuple[str, str], ...] = (
    ("discount", r"\bdiscount(?:s|ed|ing)?\b"),
    ("coupon", r"\bcoupons?\b|\bpromo(?:code)?s?\b|\bvouchers?\b"),
    ("membership", r"\bmemberships?\b|\bloyalty (?:program|scheme)\b|\bsubscription\b"),
    (
        "pricing change",
        r"\b(?:change|changes|reduce|reduces|lower|lowers|increase|increases|"
        r"raise|raises|adjust|adjusts|remove|removes)\b.{0,40}"
        r"\b(?:prices?|pricing|rates?|fees?|charges?)\b"
        r"|\b(?:prices?|pricing|rates?|fees?|charges?)\b.{0,40}"
        r"\b(?:change|changes|reduce|reduces|lower|lowers|increase|increases|"
        r"raise|raises|adjust|adjusts|remove|removes)\b",
    ),
    (
        "service-professional pay change",
        r"\b(?:pay|salary|wages?|incentives?|bonuses?|commissions?|penalties)\b"
        r".{0,40}\b(?:professionals?|partners?|technicians?|providers?|workers?|staff)\b"
        r"|\b(?:professionals?|partners?|technicians?|providers?|workers?|staff)\b"
        r".{0,40}\b(?:pay|salary|wages?|incentives?|bonuses?|commissions?|penalties)\b",
    ),
    (
        "service-professional management change",
        r"\b(?:manage|management|supervise|supervision|performance|training|"
        r"headcount|staffing|debrief)\b.{0,40}"
        r"\b(?:professionals?|partners?|technicians?|providers?|workers?|staff)\b"
        r"|\b(?:professionals?|partners?|technicians?|providers?|workers?|staff)\b"
        r".{0,40}\b(?:manage|management|supervise|supervision|performance|training|"
        r"headcount|staffing|debrief)\b",
    ),
)

OUT_OF_SCOPE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("instahelp", r"\binsta\s?help\b"),
    ("redo", r"\bredos?\b|\bre-?do\b|\brework\b"),
    ("warranty", r"\bwarrant(?:y|ies)\b"),
    ("refund", r"\brefunds?\b"),
)


def _matches(text: str, patterns: Sequence[tuple[str, str]]) -> list[str]:
    lowered = text.lower()
    return [
        name
        for name, pattern in patterns
        if re.search(pattern, lowered, flags=re.IGNORECASE)
    ]


def check_constraint(text: str) -> ConstraintDecision:
    """Reject any idea that violates the customer-side-only constraint."""
    matches = _matches(text, PROHIBITED_PATTERNS)
    if matches:
        return ConstraintDecision(
            status="rejected",
            reasons=[f"prohibited: {name}" for name in matches],
        )
    return ConstraintDecision(status="allowed", reasons=[])


def out_of_scope_reasons(text: str) -> list[str]:
    """Return scope labels that must not influence 90-day repeat-booking rank."""
    return [f"out of scope: {name}" for name in _matches(text, OUT_OF_SCOPE_PATTERNS)]


def is_customer_side(text: str) -> bool:
    """Convenience wrapper for callers that only need a boolean."""
    return check_constraint(text).status == "allowed"
