"""Deterministic CSV exporters for insights, rankings and evidence log."""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Iterable, Sequence

from src.analysis.questions import (
    display_evidence_id,
    finding_from_evidence_id,
    finding_title,
)
from src.api.schemas import (
    CitationSchema,
    EvidenceEntrySchema,
    InsightSchema,
    OpportunitySchema,
    RejectedIdeaSchema,
)

INSIGHT_HEADERS: tuple[str, ...] = (
    "finding_title",
    "status",
    "observation_status",
    "statement",
    "doc_id",
    "chunk_id",
    "source_platform",
    "city",
    "service_category",
    "source_url",
    "author",
    "rating",
    "churn_signal",
    "unmet_need",
    "post_service_expectation",
    "offline_alternative_mentioned",
    "verbatim_quote",
)

OPPORTUNITY_HEADERS: tuple[str, ...] = (
    "record_type",
    "rank",
    "opportunity_id",
    "theme_id",
    "title",
    "hypothesis",
    "target_segment",
    "segment_justification",
    "segment_evidence_json",
    "rationale",
    "frequency",
    "share",
    "severity",
    "alignment",
    "constraint_status",
    "citation_count",
    "observability_gaps",
    "idea_id",
    "idea",
    "reasons",
)

EVIDENCE_HEADERS: tuple[str, ...] = (
    "finding",
    "claim_id",
    "theme_id",
    "score_id",
    "doc_id",
    "chunk_id",
    "source_platform",
    "city",
    "service_category",
    "source_url",
    "author",
    "rating",
    "churn_signal",
    "unmet_need",
    "post_service_expectation",
    "offline_alternative_mentioned",
    "verbatim_quote",
)


def _csv_bytes(
    headers: Sequence[str], rows: Iterable[Sequence[Any]], *, bom: bool = False
) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    text = buffer.getvalue()
    return text.encode("utf-8-sig" if bom else "utf-8")


def _empty_citation() -> CitationSchema:
    return CitationSchema(
        doc_id="",
        chunk_id="",
        source_platform="",
        city="",
        service_category="",
        source_url="",
        author="",
        quote="",
    )


def _citation_row(citation: CitationSchema) -> list[Any]:
    return [
        citation.doc_id,
        citation.chunk_id,
        citation.source_platform,
        citation.city,
        citation.service_category,
        citation.source_url,
        citation.author,
        citation.rating if citation.rating is not None else "",
        citation.churn_signal,
        citation.unmet_need,
        citation.post_service_expectation,
        citation.offline_alternative_mentioned,
        citation.quote,
    ]


def export_insights(
    insights: Sequence[InsightSchema], *, bom: bool = False
) -> bytes:
    """One row per grounded claim/citation pair, with full evidence fields."""
    rows: list[list[Any]] = []
    for insight in insights:
        for claim in insight.claims:
            citations = claim.citations or [_empty_citation()]
            for citation in citations:
                rows.append(
                    [
                        finding_title(insight.question_id),
                        insight.status,
                        claim.observation_status,
                        claim.statement,
                        *_citation_row(citation),
                    ]
                )
    return _csv_bytes(INSIGHT_HEADERS, rows, bom=bom)


def export_opportunities(
    opportunities: Sequence[OpportunitySchema],
    rejected_ideas: Sequence[RejectedIdeaSchema] = (),
    *,
    bom: bool = False,
) -> bytes:
    """Ranking CSV; rejected ideas are retained as audit rows."""
    rows: list[list[Any]] = []
    for opportunity in opportunities:
        rows.append(
            [
                "opportunity",
                opportunity.rank,
                opportunity.opportunity_id,
                opportunity.theme_id,
                opportunity.title,
                opportunity.hypothesis,
                opportunity.target_segment,
                opportunity.segment_justification,
                json.dumps(opportunity.segment_evidence, ensure_ascii=False, sort_keys=True),
                opportunity.rationale,
                opportunity.frequency,
                f"{opportunity.share:.4f}",
                f"{opportunity.severity:.3f}",
                f"{opportunity.alignment:.3f}",
                opportunity.constraint_status,
                len(opportunity.citations),
                " | ".join(opportunity.observability_gaps),
                "",
                "",
                "",
            ]
        )
    for rejected in rejected_ideas:
        rows.append(
            [
                "rejected_idea",
                "",
                "",
                rejected.theme_id or "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "rejected",
                len(rejected.citations),
                "",
                rejected.idea_id,
                rejected.idea,
                " | ".join(rejected.reasons),
            ]
        )
    return _csv_bytes(OPPORTUNITY_HEADERS, rows, bom=bom)


def export_evidence_log(
    entries: Sequence[EvidenceEntrySchema], *, bom: bool = False
) -> bytes:
    """Layered evidence ledger CSV with full traceability fields."""
    rows = [
        [
            finding_from_evidence_id(entry.insight_id),
            display_evidence_id(entry.claim_id),
            entry.theme_id or "",
            entry.score_id or "",
            *_citation_row(entry.citation),
        ]
        for entry in entries
    ]
    return _csv_bytes(EVIDENCE_HEADERS, rows, bom=bom)
