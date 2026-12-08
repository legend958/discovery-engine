"""Structured definitions for the eight discovery workflows (PRD FR-4).

Each workflow is a spec rather than a free-form prompt: it carries the exact
question text, a retrieval query, allowed segment filters, the retrieval
strategy and the expected output shape. RAG prompts import the question text
from here so the runner and prompts cannot drift apart.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

SegmentFilter = Literal[
    "city", "service_category", "household_type", "acquisition_channel"
]


@dataclass(frozen=True)
class QuestionSpec:
    """One structured discovery question."""

    id: str
    text: str
    retrieval_query: str
    allowed_filters: tuple[SegmentFilter, ...]
    retrieval_strategy: str
    expected_output: str
    keywords: tuple[str, ...] = ()


_ALL_FILTERS: tuple[SegmentFilter, ...] = (
    "city",
    "service_category",
    "household_type",
    "acquisition_channel",
)

_CUSTOMER_OUTPUT = "cited claims with verbatim customer quotes and observed/inferred labels"

QUESTION_SPECS: dict[str, QuestionSpec] = {
    "q1": QuestionSpec(
        id="q1",
        text="What do customers expect once a booking is complete?",
        retrieval_query=(
            "after booking is complete customers expectations confirmation "
            "follow-up updates invoice feedback post-service"
        ),
        allowed_filters=_ALL_FILTERS,
        retrieval_strategy="stratified_hybrid",
        expected_output=_CUSTOMER_OUTPUT,
        keywords=(
            "after", "booking", "complete", "expect", "confirmation", "follow",
            "update", "invoice", "feedback", "done", "finish", "post",
        ),
    ),
    "q2": QuestionSpec(
        id="q2",
        text="How do they decide that a home service is needed, and when?",
        retrieval_query=(
            "how customers decide a home service is needed when leak breakdown "
            "urgent seasonal problem call professional"
        ),
        allowed_filters=_ALL_FILTERS,
        retrieval_strategy="stratified_hybrid",
        expected_output=_CUSTOMER_OUTPUT,
        keywords=(
            "need", "needed", "when", "leak", "breakdown", "urgent", "season",
            "sudden", "problem", "decide", "repair", "fix",
        ),
    ),
    "q3": QuestionSpec(
        id="q3",
        text=(
            "Who or what do they turn to when they need the same kind of "
            "service again, or a different one?"
        ),
        retrieval_query=(
            "need same service again repeat booking turn to recommendation "
            "search local provider neighbours family app"
        ),
        allowed_filters=_ALL_FILTERS,
        retrieval_strategy="stratified_hybrid",
        expected_output=_CUSTOMER_OUTPUT,
        keywords=(
            "again", "repeat", "recommend", "search", "local", "neighbour",
            "family", "friend", "turn", "another", "different", "same",
        ),
    ),
    "q4": QuestionSpec(
        id="q4",
        text="How do customers describe why they did or did not book again, in their own words?",
        retrieval_query=(
            "why customers did or did not book again rebook repeat experience "
            "trust quality never again"
        ),
        allowed_filters=_ALL_FILTERS,
        retrieval_strategy="stratified_hybrid",
        expected_output=_CUSTOMER_OUTPUT,
        keywords=(
            "again", "rebook", "booking", "never", "repeat", "experience",
            "trust", "quality", "did not", "won't", "reason", "service",
        ),
    ),
    "q5": QuestionSpec(
        id="q5",
        text=(
            "What do they do outside the app (local providers, neighbours, "
            "family, WhatsApp groups)?"
        ),
        retrieval_query=(
            "outside the app local providers neighbours family whatsapp group "
            "offline alternative recommendation"
        ),
        allowed_filters=_ALL_FILTERS,
        retrieval_strategy="stratified_hybrid",
        expected_output=_CUSTOMER_OUTPUT,
        keywords=(
            "outside", "local", "neighbour", "family", "whatsapp", "group",
            "friend", "offline", "vendor", "technician", "recommend",
        ),
    ),
    "q6": QuestionSpec(
        id="q6",
        text="What separates customers who return from customers who do not, in their own accounts?",
        retrieval_query=(
            "customers who return versus customers who stop using repeat loyal "
            "churn never again experience"
        ),
        allowed_filters=_ALL_FILTERS,
        retrieval_strategy="stratified_hybrid",
        expected_output=_CUSTOMER_OUTPUT,
        keywords=(
            "return", "returned", "repeat", "loyal", "churn", "never",
            "stopped", "again", "came back", "customer", "account",
        ),
    ),
    "q7": QuestionSpec(
        id="q7",
        text=(
            "How do these patterns differ by service category, city, household "
            "type, and acquisition channel?"
        ),
        retrieval_query=(
            "differences by service category city household acquisition channel "
            "segment repeat booking patterns"
        ),
        allowed_filters=_ALL_FILTERS,
        retrieval_strategy="stratified_hybrid",
        expected_output=_CUSTOMER_OUTPUT,
        keywords=(
            "city", "category", "household", "acquisition", "channel",
            "segment", "different", "area", "apartment", "family",
        ),
    ),
    "q8": QuestionSpec(
        id="q8",
        text="What unmet needs emerge consistently across conversations?",
        retrieval_query=(
            "unmet needs customers wish should improve lacking issue problem "
            "request consistent conversations"
        ),
        allowed_filters=_ALL_FILTERS,
        retrieval_strategy="stratified_hybrid",
        expected_output=_CUSTOMER_OUTPUT,
        keywords=(
            "wish", "should", "need", "want", "improve", "lacking", "issue",
            "problem", "request", "unmet", "expect", "missing",
        ),
    ),
}

DISCOVERY_QUESTIONS: dict[str, str] = {
    question_id: spec.text for question_id, spec in QUESTION_SPECS.items()
}

# User-facing titles state the answer-led finding rather than repeating the
# research question. The original question text stays in QUESTION_SPECS for
# retrieval prompts and auditability.
DISCOVERY_FINDING_TITLES: dict[str, str] = {
    "q1": "Customers expect a clear, pressure-free close to service",
    "q2": "Visible problems and routine maintenance trigger service demand",
    "q3": "Repeat needs route customers to apps, local providers, or trusted contacts",
    "q4": "Trust, service quality, and support decide whether customers rebook",
    "q5": "Offline referrals and local vendors remain the default fallback",
    "q6": "Reliable outcomes and responsive support separate returning customers from churners",
    "q7": "Repeat patterns differ by city and service category",
    "q8": "Transparency, human support, and proof of work remain unmet needs",
}


def finding_title(question_id: str) -> str:
    """Return the answer-led UI title for a discovery workflow."""
    return DISCOVERY_FINDING_TITLES.get(question_id, f"Discovery finding {question_id}")


_INTERNAL_FINDING_ID = re.compile(r"(?:^|:)q[1-8](?=:|$)")
_INTERNAL_RUN_PREFIX = re.compile(r"^(?:streamlit|run-[^:]+):")


def display_evidence_id(value: str) -> str:
    """Remove internal run and q-number prefixes from a user-facing id."""
    text = str(value or "")
    text = _INTERNAL_RUN_PREFIX.sub("", text)
    text = _INTERNAL_FINDING_ID.sub("", text)
    return text.lstrip(":") or "—"


def finding_from_evidence_id(value: str) -> str:
    """Resolve an evidence id to its answer-led finding title, without q-numbers."""
    match = re.search(r"(?:^|:)(q[1-8])(?=:|$)", str(value or ""))
    return finding_title(match.group(1)) if match else "—"


def _normalize_match_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def match_discovery_question(text: str) -> QuestionSpec | None:
    """Map free text to one of the eight supported discovery questions.

    Returns None when the text is empty or too ambiguous to map confidently.
    """
    normalized = _normalize_match_text(text)
    if not normalized:
        return None

    padded = f" {normalized} "
    best_id: str | None = None
    best_score = 0
    second_score = 0

    for question_id, spec in QUESTION_SPECS.items():
        score = 0
        question_text = _normalize_match_text(spec.text)
        title_text = _normalize_match_text(finding_title(question_id))
        if normalized == question_text or normalized == title_text:
            return spec
        if question_text and question_text in normalized:
            score += 8
        if title_text and title_text in normalized:
            score += 8

        for keyword in spec.keywords:
            token = _normalize_match_text(keyword)
            if not token:
                continue
            if " " in token:
                if token in normalized:
                    score += 2
            elif f" {token} " in padded:
                score += 1

        # Light overlap with the answer-led title tokens helps natural phrasing.
        title_tokens = {token for token in title_text.split() if len(token) > 3}
        overlap = len(title_tokens.intersection(normalized.split()))
        score += min(overlap, 3)

        if score > best_score:
            second_score = best_score
            best_score = score
            best_id = question_id
        elif score > second_score:
            second_score = score

    if best_id is None or best_score < 3:
        return None
    if best_score == second_score and best_score < 8:
        return None
    return QUESTION_SPECS[best_id]


# Only these filters exist as indexed metadata on ChunkRecord today. The other
# allowed filters are recorded on insights and reported as observability gaps
# instead of being silently ignored.
STORED_FILTERS: tuple[SegmentFilter, ...] = ("city", "service_category")


def get_question_spec(question_id: str) -> QuestionSpec:
    """Return a question spec or raise a clear error for an unknown id."""
    if question_id == "custom":
        return QuestionSpec(
            id="custom",
            text="Custom in-scope discovery question",
            retrieval_query="Urban Company home service customer feedback issue repeat booking",
            allowed_filters=_ALL_FILTERS,
            retrieval_strategy="stratified_hybrid",
            expected_output=_CUSTOMER_OUTPUT,
            keywords=(),
        )
    try:
        return QUESTION_SPECS[question_id]
    except KeyError as exc:
        raise ValueError(
            f"Unknown question '{question_id}'. Expected one of: "
            + ", ".join(QUESTION_SPECS)
        ) from exc


def split_filters(
    question_id: str, filters: dict[str, Any] | None
) -> tuple[dict[str, Any], list[str]]:
    """Split requested filters into applicable metadata and unavailable keys.

    Unknown keys are rejected rather than dropped so analyst requests fail
    loudly. Household type and acquisition channel are valid PRD filters but
    are not present in the indexed chunk metadata, so they are returned as
    unavailable for the gap detector to report.
    """
    spec = get_question_spec(question_id)
    requested = {key: value for key, value in (filters or {}).items() if value not in (None, "", [])}

    unknown = sorted(set(requested) - set(spec.allowed_filters))
    if unknown:
        raise ValueError(
            f"Filter(s) {unknown} are not allowed for {question_id}; "
            f"allowed: {list(spec.allowed_filters)}"
        )

    applicable = {
        key: value for key, value in requested.items() if key in STORED_FILTERS
    }
    unavailable = [
        key for key in requested if key in spec.allowed_filters and key not in STORED_FILTERS
    ]
    return applicable, unavailable
