"""Observability-gap detection for grounded discovery outputs (PRD FR-3).

The corpus over-represents extreme reviews and silent churners leave no trace.
This module makes those limits explicit instead of letting an answer imply
direct observation that the evidence cannot support.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Sequence

from src.ingestion.models import ChunkRecord
from src.rag.stratified import RetrievalResult

CUSTOMER_PLATFORMS = frozenset(
    {"play_store", "app_store", "google_maps", "reddit", "youtube"}
)

SILENT_CHURN_PATTERNS: tuple[str, ...] = (
    "silent churn",
    "silent churner",
    "quiet churn",
    "leave no trace",
    "leaves no trace",
    "no trace",
    "unobserved churn",
    "unobserved",
    "inferred churn",
    "likely churn",
    "probably churn",
    "quietly stop",
    "stopped using without",
    "never complained",
)

UNCERTAINTY_PATTERN = re.compile(
    r"\b(likely|probably|presumably|suggests?|inferred|infer|may|might|seems)\b",
    re.IGNORECASE,
)

DIRECT_NON_RETURN_PATTERN = re.compile(
    r"(did not|didn't|won't|will not|never|stopped|stop) "
    r"(book|booking|rebook|return|returned|use|using|come back|came back)",
    re.IGNORECASE,
)

OFFLINE_PATTERN = re.compile(
    r"\b(local|neighbou?r|family|whatsapp|friend|outside the app|offline|vendor|technician)\b",
    re.IGNORECASE,
)


@dataclass
class GapReport:
    """Gap findings attached to one discovery workflow."""

    gaps: list[str] = field(default_factory=list)
    offline_alternative_count: int = 0
    silent_churner_claims: list[int] = field(default_factory=list)
    excluded_non_customer_chunks: int = 0


def is_customer_chunk(chunk: ChunkRecord) -> bool:
    """Return True only for chunks that can carry a verbatim customer quote."""
    return (
        chunk.source_platform in CUSTOMER_PLATFORMS
        and chunk.has_verbatim_text
        and bool(chunk.text.strip())
    )


def classify_observation(
    statement: str, evidence: Iterable[ChunkRecord] = ()
) -> Literal["observed", "inferred"]:
    """Label silent-churner and uncertain statements as inferred.

    A statement about customers who stopped without a trace can never be
    treated as directly observed. Explicit non-return language is only
    'observed' when at least one supplied quote directly contains it (or is
    tagged with a churn signal).
    """
    text = statement.lower()
    if any(pattern in text for pattern in SILENT_CHURN_PATTERNS):
        return "inferred"
    if UNCERTAINTY_PATTERN.search(text):
        return "inferred"

    if DIRECT_NON_RETURN_PATTERN.search(statement):
        directly_observed = any(
            chunk.behavioral_signals.churn_signal
            or DIRECT_NON_RETURN_PATTERN.search(chunk.text)
            for chunk in evidence
        )
        if not directly_observed:
            return "inferred"
    return "observed"


def detect_offline_alternatives(chunks: Sequence[ChunkRecord]) -> tuple[int, str | None]:
    """Count offline-alternative evidence and return a gap message if present."""
    count = sum(
        1
        for chunk in chunks
        if chunk.behavioral_signals.offline_alternative_mentioned
        or OFFLINE_PATTERN.search(chunk.text)
    )
    if not count:
        return 0, None
    return count, (
        f"offline alternatives appear in {count} retrieved chunk(s) but are only "
        "partially observable from in-app data"
    )


def build_gap_report(
    retrieval: RetrievalResult | None,
    chunks: Sequence[ChunkRecord],
    unavailable_filters: Sequence[str] = (),
    claims: Sequence[Any] = (),
) -> GapReport:
    """Combine retrieval, filter, offline and inference gaps for an insight."""
    gaps: list[str] = list(retrieval.gaps) if retrieval is not None else []
    claim_list = list(claims)

    for name in unavailable_filters:
        gaps.append(
            f"segment filter '{name}' was recorded but not applied: "
            "the field is not present in indexed chunk metadata"
        )

    offline_count, offline_gap = detect_offline_alternatives(chunks)
    if offline_gap:
        gaps.append(offline_gap)

    excluded = sum(1 for chunk in chunks if not is_customer_chunk(chunk))
    if excluded:
        gaps.append(
            f"{excluded} retrieved chunk(s) are not customer quotes "
            "(e.g. shareholder filings) and were excluded from claim citations"
        )

    silent_churner_claims: list[int] = []
    for index, claim in enumerate(claim_list):
        statement = getattr(claim, "statement", "")
        if classify_observation(statement, chunks) == "inferred":
            silent_churner_claims.append(index)
            gaps.append(
                f"claim {index + 1} is flagged inferred (silent-churner or "
                "uncertain statement), not directly observed"
            )

    # Preserve order while removing duplicates.
    unique_gaps = list(dict.fromkeys(gaps))
    return GapReport(
        gaps=unique_gaps,
        offline_alternative_count=offline_count,
        silent_churner_claims=silent_churner_claims,
        excluded_non_customer_chunks=excluded,
    )
