"""90-day repeat-booking opportunity ranking with a hard constraint gate."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

from src.analysis.clusterer import ClusterResult, ThemeClusterer
from src.analysis.constraints import check_constraint, out_of_scope_reasons
from src.analysis.models import (
    Insight,
    Opportunity,
    RankingResult,
    RejectedIdea,
    Theme,
    ThemeMetrics,
)
from src.analysis.quantifier import Quantifier
from src.ingestion.models import ChunkRecord

REPEAT_SIGNALS = (
    "repeat", "rebook", "book again", "again", "return", "churn", "90 day",
    "core category", "second booking",
)
POST_BOOKING_SIGNALS = (
    "after booking", "booking complete", "follow up", "follow-up",
    "confirmation", "expectation",
)

UNSPECIFIED_LABELS = frozenset(
    {"", "unspecified", "unknown", "n/a", "na", "none", "not specified"}
)
SIGNAL_LABELS = {
    "post_service_expectation": "post-booking expectation",
    "churn_signal": "churn/rebook language",
    "unmet_need": "unmet need",
    "offline_alternative_mentioned": "offline alternative",
}
EXPLICIT_SEGMENT_KEYS = (
    "city",
    "service_category",
    "household_type",
    "acquisition_channel",
)


def _clean_label(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return None if cleaned.lower() in UNSPECIFIED_LABELS else cleaned


def _dominant(counter: Counter[str]) -> tuple[str | None, int]:
    if not counter:
        return None, 0
    label, count = counter.most_common(1)[0]
    return label, count


def _segment_profile(
    theme: Theme,
    metric: ThemeMetrics,
    segment_filters: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[str, str, dict[str, Any]]:
    """Derive and justify a target segment from discovery filters and citations."""
    citations = list(theme.citations)
    total = len(citations)

    city_counts = Counter(
        label
        for citation in citations
        if (label := _clean_label(citation.city)) is not None
    )
    specific_categories = Counter(
        citation.service_category
        for citation in citations
        if _clean_label(citation.service_category)
        and citation.service_category != "other"
    )
    category_counts = specific_categories or Counter(
        citation.service_category
        for citation in citations
        if _clean_label(citation.service_category)
    )

    explicit: dict[str, str] = {}
    for question_id in theme.source_question_ids:
        for filters in segment_filters.get(question_id, ()):
            for key in EXPLICIT_SEGMENT_KEYS:
                value = _clean_label(filters.get(key))
                if value and key not in explicit:
                    explicit[key] = value

    city, city_count = _dominant(city_counts)
    category, category_count = _dominant(category_counts)
    city = explicit.get("city") or city
    category = explicit.get("service_category") or category

    category_label = category.replace("_", " ") if category else ""
    if category and city:
        target_segment = f"{category_label} customers in {city}"
    elif category:
        target_segment = f"{category_label} customers"
    elif city:
        target_segment = f"customers in {city}"
    else:
        target_segment = "customers represented in the current evidence set"

    extra_filters = [
        f"{key.replace('_', ' ')}={value}"
        for key, value in explicit.items()
        if key not in {"city", "service_category"}
    ]
    if extra_filters:
        target_segment += f" ({', '.join(extra_filters)})"

    parts: list[str] = []
    if explicit:
        parts.append(
            "discovery filters: "
            + ", ".join(f"{key}={value}" for key, value in sorted(explicit.items()))
        )
    if city and city_count:
        parts.append(f"{city_count} of {total} cited chunks are from {city}")
    elif city:
        parts.append(
            f"{city} came from the discovery filters; citation cities are not "
            "specific enough to corroborate it"
        )
    if category and category_count:
        parts.append(
            f"{category_count} of {total} cited chunks are {category_label}"
        )
    elif category:
        parts.append(
            f"{category_label} came from the discovery filters; citation "
            "categories are not specific enough to corroborate it"
        )

    signal_counts = {
        name: sum(1 for citation in citations if getattr(citation, name))
        for name in SIGNAL_LABELS
    }
    active_signals = [
        f"{count} {label}"
        for name, label in SIGNAL_LABELS.items()
        if (count := signal_counts[name])
    ]
    if active_signals:
        parts.append("signals: " + ", ".join(active_signals))

    if category:
        corpus_category_share = metric.service_category_shares.get(category)
        if corpus_category_share is not None:
            parts.append(
                f"{corpus_category_share:.1%} of indexed {category_label} "
                "chunks support this theme directionally"
            )
    if city:
        corpus_city_share = metric.city_shares.get(city)
        if corpus_city_share is not None:
            parts.append(
                f"{corpus_city_share:.1%} of indexed {city} chunks support "
                "this theme directionally"
            )
    if theme.observability_gaps:
        parts.append("gaps: " + "; ".join(theme.observability_gaps[:2]))
    parts.append("validate against 90-day repeat-booking outcomes before rollout")

    justification = ". ".join(part.rstrip(".") for part in parts) + "."
    evidence = {
        "citation_count": total,
        "source_question_ids": list(theme.source_question_ids),
        "explicit_filters": dict(explicit),
        "city_counts": dict(city_counts.most_common()),
        "service_category_counts": dict(category_counts.most_common()),
        "behavioral_signal_counts": signal_counts,
        "city_share_in_corpus": metric.city_shares.get(city) if city else None,
        "service_category_share_in_corpus": (
            metric.service_category_shares.get(category) if category else None
        ),
        "share_note": (
            "Corpus shares are directional because themes are derived from "
            "retrieved evidence, not a full-corpus manual code."
        ),
    }
    return target_segment, justification, evidence


class Ranker:
    """Rank themes by alignment to the anchor-booking → 90-day goal."""

    def rank(
        self,
        themes: Sequence[Theme],
        metrics: Sequence[ThemeMetrics],
        *,
        excluded_claims: Sequence[tuple[str, list[str]]] = (),
        candidate_ideas: Sequence[str] = (),
        segment_filters: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    ) -> RankingResult:
        metrics_by_id = {metric.theme_id: metric for metric in metrics}
        opportunities: list[Opportunity] = []
        rejected: list[RejectedIdea] = []

        for index, (evidence_text, reasons) in enumerate(excluded_claims, start=1):
            rejected.append(
                RejectedIdea(
                    idea_id=f"scope-{index}",
                    idea=evidence_text[:300],
                    reasons=list(reasons),
                    theme_id=None,
                    citations=[],
                )
            )

        for theme in themes:
            metric = metrics_by_id.get(theme.theme_id)
            if metric is None:
                continue

            proposed_text = f"{theme.label} {theme.hypothesis}"
            reasons = out_of_scope_reasons(proposed_text)
            reasons.extend(check_constraint(proposed_text).reasons)
            if reasons:
                rejected.append(
                    RejectedIdea(
                        idea_id=f"theme-{theme.theme_id}",
                        idea=proposed_text,
                        reasons=reasons,
                        theme_id=theme.theme_id,
                        citations=list(theme.citations),
                    )
                )
                continue

            alignment = self._alignment(theme, metric)
            target_segment, segment_justification, segment_evidence = _segment_profile(
                theme, metric, segment_filters or {}
            )
            rationale = (
                f"{metric.frequency} of {metric.denominator} reviewed records "
                f"({metric.share:.1%}) support this theme; severity "
                f"{metric.severity:.2f}, 90-day alignment {alignment:.2f}. "
                f"{metric.denominator_note}. Grounded in "
                f"{len(theme.citations)} verbatim customer quote(s). "
                "This is a directional hypothesis to validate, not a measured lift."
            )
            opportunities.append(
                Opportunity(
                    opportunity_id=f"opp-{theme.theme_id}",
                    theme_id=theme.theme_id,
                    title=theme.label,
                    hypothesis=theme.hypothesis,
                    target_segment=target_segment,
                    segment_justification=segment_justification,
                    segment_evidence=segment_evidence,
                    rationale=rationale,
                    frequency=metric.frequency,
                    share=metric.share,
                    severity=metric.severity,
                    alignment=alignment,
                    constraint_status="allowed",
                    citations=list(theme.citations),
                    observability_gaps=list(theme.observability_gaps),
                )
            )

        # Screen explicitly supplied ideas so prohibited proposals are logged
        # with a reason rather than silently dropped (ADR-6).
        for index, idea in enumerate(candidate_ideas, start=1):
            reasons = out_of_scope_reasons(idea)
            reasons.extend(check_constraint(idea).reasons)
            if reasons:
                rejected.append(
                    RejectedIdea(
                        idea_id=f"candidate-{index}",
                        idea=idea,
                        reasons=reasons,
                        theme_id=None,
                        citations=[],
                    )
                )

        opportunities.sort(
            key=lambda item: (
                -item.alignment,
                -item.severity,
                -item.share,
                -item.frequency,
                item.opportunity_id,
            )
        )
        for rank, opportunity in enumerate(opportunities, start=1):
            opportunity.rank = rank

        return RankingResult(
            opportunities=opportunities,
            rejected_ideas=rejected,
            themes=list(themes),
            metrics=list(metrics),
        )

    @staticmethod
    def _alignment(theme: Theme, metric: ThemeMetrics) -> float:
        text = " ".join(
            [
                theme.label,
                theme.hypothesis,
                *(claim.statement for claim in theme.claims),
                *(citation.quote for citation in theme.citations),
            ]
        ).lower()

        score = 0.30
        if any(signal in text for signal in REPEAT_SIGNALS):
            score += 0.25
        if any(signal in text for signal in POST_BOOKING_SIGNALS):
            score += 0.15
        if metric.severity >= 0.6:
            score += 0.15
        elif metric.severity >= 0.3:
            score += 0.08
        if metric.share >= 0.10:
            score += 0.10
        elif metric.share >= 0.05:
            score += 0.05
        if metric.frequency >= 3:
            score += 0.05
        return round(min(score, 1.0), 3)


def build_opportunities(
    insights: Sequence[Insight],
    reviewed_chunks: Sequence[ChunkRecord] | None = None,
    denominator: int | None = None,
    candidate_ideas: Sequence[str] = (),
) -> RankingResult:
    """Run cluster → quantify → rank over grounded insights."""
    cluster: ClusterResult = ThemeClusterer().cluster(list(insights))
    metrics = Quantifier().quantify(
        cluster.themes, reviewed_chunks=reviewed_chunks, denominator=denominator
    )
    filters_by_question: dict[str, list[dict[str, Any]]] = {}
    for insight in insights:
        if insight.segment_filters:
            filters_by_question.setdefault(insight.question_id, []).append(
                dict(insight.segment_filters)
            )
    return Ranker().rank(
        cluster.themes,
        metrics,
        excluded_claims=cluster.excluded_claims,
        candidate_ideas=candidate_ideas,
        segment_filters=filters_by_question,
    )
