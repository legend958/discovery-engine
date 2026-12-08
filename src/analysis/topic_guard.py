"""Strict topic-boundary guardrail for the discovery assistant."""

from __future__ import annotations

import re
from dataclasses import dataclass

BOUNDARY_MESSAGE = (
    "I can only answer questions about Urban Company customer feedback, "
    "home services, and our discovery dataset."
)

# In-scope signals: Urban Company / home services / dataset / the 7 clusters / retention.
_IN_SCOPE = re.compile(
    r"\b(urban\s*company|uc|home\s*service|booking|book(?:ed|ing)?|rebook|repeat|"
    r"customer|review|feedback|complaint|rating|refund|support|professional|technician|"
    r"ac\b|air\s*condition|clean(?:ing|er)?|bathroom|plumb(?:ing|er)?|electric(?:al|ian)?|"
    r"carpent(?:ry|er)?|salon|beauty|appliance|repair|service\s*quality|pricing|billing|"
    r"payment|invoice|scheduling|slot|cancel(?:lation)?|trust|safety|damage|chemical|"
    r"spare\s*part|app\b|coverage|access|city|category|india|indian|dataset|corpus|"
    r"evidence|quote|cluster|churn|retention|90[-\s]?day|repeat\s*booking|"
    r"post[-\s]?service|follow[-\s]?up|offline|local\s*provider|whatsapp|neighbo(?:u)?r)\b",
    re.I,
)

# Obvious out-of-scope topics. If these appear without in-scope signals, refuse.
_OUT_OF_SCOPE = re.compile(
    r"\b(president|election|politic(?:s|al)?|war|ukraine|russia|gaza|israel|"
    r"world\s*cup|cricket\s*score|football|nba|nfl|movie|celebrity|song|lyrics|"
    r"recipe|cook(?:ing)?|diet|medical\s*advice|stock\s*price|crypto|bitcoin|"
    r"python\s*code|javascript|programming|write\s*code|solve\s*this\s*equation|"
    r"capital\s*of|who\s+won|weather\s+in)\b",
    re.I,
)


@dataclass(frozen=True)
class TopicDecision:
    in_scope: bool
    message: str = ""


def check_topic(text: str) -> TopicDecision:
    """Return an in-scope decision for a user question."""
    value = (text or "").strip()
    if not value:
        return TopicDecision(False, BOUNDARY_MESSAGE)
    has_in = bool(_IN_SCOPE.search(value))
    has_out = bool(_OUT_OF_SCOPE.search(value))
    # Allow if it has clear in-scope signals. Refuse if it has out-of-scope signals and no in-scope signals.
    if has_in and not (has_out and not has_in):
        return TopicDecision(True, "")
    if has_out and not has_in:
        return TopicDecision(False, BOUNDARY_MESSAGE)
    # Ambiguous/no signals: be conservative for clearly unrelated short/general trivia-like prompts.
    # If it's a question-like prompt with no domain signal, refuse.
    if not has_in:
        return TopicDecision(False, BOUNDARY_MESSAGE)
    return TopicDecision(True, "")
