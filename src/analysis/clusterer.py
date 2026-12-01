"""Deterministic theme clustering over grounded insights (PRD FR-5.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from src.analysis.constraints import out_of_scope_reasons
from src.analysis.evidence_log import citation_key
from src.analysis.models import Claim, Citation, Insight, Theme


@dataclass(frozen=True)
class ThemeDefinition:
    theme_id: str
    label: str
    hypothesis: str
    keywords: tuple[str, ...]


# Hypotheses are deliberately customer-side only: no pricing, discount,
# membership or supply-side management language.
THEME_DEFINITIONS: tuple[ThemeDefinition, ...] = (
    ThemeDefinition(
        theme_id="post_booking_confirmation",
        label="Booking completion and follow-up clarity",
        hypothesis=(
            "Give customers clear confirmation and follow-up status after a "
            "completed booking so they can plan the next core-category service "
            "with confidence."
        ),
        keywords=(
            "after booking", "booking complete", "confirmation", "follow up",
            "follow-up", "update", "status", "response", "done", "complete",
        ),
    ),
    ThemeDefinition(
        theme_id="service_consistency",
        label="Consistent diagnosis and service outcome",
        hypothesis=(
            "Help customers receive a consistent service outcome on repeat "
            "core-category bookings based on the issue they reported."
        ),
        keywords=(
            "diagnosis", "inconsistent", "repeated", "failure", "failures",
            "fix", "quality", "poor", "wrong", "damage", "resolved",
            "not resolved", "again",
        ),
    ),
    ThemeDefinition(
        theme_id="scheduling_reliability",
        label="Reliable scheduling and arrival communication",
        hypothesis=(
            "Give customers dependable slots and timely arrival updates for "
            "core-category services so they keep booking."
        ),
        keywords=(
            "slot", "slots", "schedule", "reschedul", "cancel", "late",
            "no show", "arrive", "arrival", "time", "delay",
        ),
    ),
    ThemeDefinition(
        theme_id="offline_alternatives",
        label="Customer use of offline alternatives",
        hypothesis=(
            "Understand and address the customer-side reasons people look for "
            "local providers or neighbours instead of rebooking, through "
            "better information and support."
        ),
        keywords=(
            "outside the app", "local", "neighbour", "neighbor", "family",
            "whatsapp", "offline", "justdial", "google maps", "vendor",
            "brand service centre", "nobroker", "technician",
        ),
    ),
    ThemeDefinition(
        theme_id="repeat_provider_preference",
        label="Preference to rebook a trusted professional",
        hypothesis=(
            "Let customers easily request a professional they trusted before "
            "when booking the same core-category service again."
        ),
        keywords=(
            "repeat", "same professional", "trusted", "came back", "loyal",
            "favourite", "favorite", "want to again", "prefer",
        ),
    ),
    ThemeDefinition(
        theme_id="transparency_and_control",
        label="Clear service scope and arrival expectations",
        hypothesis=(
            "Show customers the service scope and arrival expectations before "
            "and during a booking so they know what will happen next."
        ),
        keywords=(
            "wish", "should", "improve", "exact", "window", "explain",
            "clarity", "information", "estimate", "told", "communicate",
        ),
    ),
    ThemeDefinition(
        theme_id="support_responsiveness",
        label="Responsive support when things go wrong",
        hypothesis=(
            "Make it easier for customers to get a timely, useful response "
            "when a core-category service does not go as expected."
        ),
        keywords=(
            "support", "complaint", "customer care", "resolve", "response",
            "ignored", "escalation", "help desk",
        ),
    ),
    ThemeDefinition(
        theme_id="other_customer_findings",
        label="Other grounded customer findings",
        hypothesis=(
            "Review the remaining verbatim findings for customer-side needs "
            "that may influence 90-day repeat booking."
        ),
        keywords=(),
    ),
)

DEFINITIONS_BY_ID = {definition.theme_id: definition for definition in THEME_DEFINITIONS}
DEFAULT_THEME_ID = "other_customer_findings"


@dataclass
class ClusterResult:
    themes: list[Theme]
    excluded_claims: list[tuple[str, list[str]]]


class ThemeClusterer:
    """Group cited claims into the fixed, auditable theme catalog."""

    def cluster(self, insights: list[Insight] | tuple[Insight, ...]) -> ClusterResult:
        grouped: dict[str, dict[str, Any]] = {}
        excluded: list[tuple[str, list[str]]] = []

        for insight in insights:
            if insight.status != "answered":
                continue
            for claim in insight.claims:
                evidence_text = " ".join(
                    [claim.statement, *(citation.quote for citation in claim.citations)]
                )
                scope_reasons = out_of_scope_reasons(evidence_text)
                if scope_reasons:
                    excluded.append((evidence_text.strip(), scope_reasons))
                    continue

                definition = self._best_theme(evidence_text)
                group = grouped.setdefault(
                    definition.theme_id,
                    {"claims": {}, "questions": set(), "gaps": set()},
                )
                key = (
                    claim.statement,
                    tuple(citation_key(citation) for citation in claim.citations),
                )
                group["claims"].setdefault(key, claim)
                group["questions"].add(insight.question_id)
                group["gaps"].update(insight.observability_gaps)

        themes: list[Theme] = []
        for definition in THEME_DEFINITIONS:
            group = grouped.get(definition.theme_id)
            if not group:
                continue
            claims: list[Claim] = list(group["claims"].values())
            citations = self._dedupe_citations(
                citation
                for claim in claims
                for citation in claim.citations
            )
            themes.append(
                Theme(
                    theme_id=definition.theme_id,
                    label=definition.label,
                    hypothesis=definition.hypothesis,
                    summary=(
                        f"{definition.label}: {len(claims)} grounded claim(s) "
                        f"across {len(group['questions'])} discovery question(s)."
                    ),
                    claims=claims,
                    citations=citations,
                    source_question_ids=sorted(group["questions"]),
                    evidence_ids=sorted({citation.chunk_id for citation in citations}),
                    observability_gaps=sorted(group["gaps"]),
                )
            )

        return ClusterResult(themes=themes, excluded_claims=excluded)

    @staticmethod
    def _best_theme(text: str) -> ThemeDefinition:
        lowered = text.lower()
        best = DEFINITIONS_BY_ID[DEFAULT_THEME_ID]
        best_score = 0
        for definition in THEME_DEFINITIONS:
            score = sum(1 for keyword in definition.keywords if keyword in lowered)
            if score > best_score:
                best = definition
                best_score = score
        return best

    @staticmethod
    def _dedupe_citations(citations: Iterable[Citation]) -> list[Citation]:
        seen: set[tuple[str, ...]] = set()
        unique: list[Citation] = []
        for citation in citations:
            key = citation_key(citation)
            if key in seen:
                continue
            seen.add(key)
            unique.append(citation)
        return unique
