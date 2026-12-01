"""Models for grounded discovery insights, themes, opportunities and evidence."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    doc_id: str
    chunk_id: str
    source_platform: str
    city: str
    service_category: str
    source_url: str
    author: str
    quote: str
    # Optional evidence attributes used by quantification; absent on older
    # citations and on sources that do not carry ratings.
    rating: float | None = None
    churn_signal: bool = False
    unmet_need: bool = False
    post_service_expectation: bool = False
    offline_alternative_mentioned: bool = False


class Claim(BaseModel):
    statement: str
    citations: list[Citation] = Field(default_factory=list)
    observation_status: Literal["observed", "inferred"] = "observed"


class Insight(BaseModel):
    question_id: str
    question: str
    segment_filters: dict[str, Any] = Field(default_factory=dict)
    answer: str
    claims: list[Claim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    evidence_distribution: dict[str, Any] = Field(default_factory=dict)
    observability_gaps: list[str] = Field(default_factory=list)
    rejected_answers: list[str] = Field(default_factory=list)
    status: Literal["answered", "insufficient_evidence"] = "answered"


class Theme(BaseModel):
    """A grounded opportunity theme produced by clustering insights."""

    theme_id: str
    label: str
    hypothesis: str
    summary: str
    claims: list[Claim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    source_question_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    observability_gaps: list[str] = Field(default_factory=list)


class ThemeMetrics(BaseModel):
    """Quantified theme evidence with an explicit reviewed-record denominator."""

    theme_id: str
    frequency: int
    denominator: int
    share: float
    city_shares: dict[str, float] = Field(default_factory=dict)
    service_category_shares: dict[str, float] = Field(default_factory=dict)
    severity: float
    denominator_note: str
    citations: list[Citation] = Field(default_factory=list)


class Opportunity(BaseModel):
    """A ranked, customer-side opportunity area."""

    opportunity_id: str
    theme_id: str
    title: str
    hypothesis: str
    target_segment: str = ""
    segment_justification: str = ""
    segment_evidence: dict[str, Any] = Field(default_factory=dict)
    rationale: str
    frequency: int
    share: float
    severity: float
    alignment: float
    rank: int = 0
    constraint_status: Literal["allowed", "rejected"] = "allowed"
    citations: list[Citation] = Field(default_factory=list)
    observability_gaps: list[str] = Field(default_factory=list)


class RejectedIdea(BaseModel):
    """An auditable rejection, never silently dropped (ADR-6)."""

    idea_id: str
    idea: str
    reasons: list[str] = Field(default_factory=list)
    theme_id: str | None = None
    citations: list[Citation] = Field(default_factory=list)


class ConstraintDecision(BaseModel):
    status: Literal["allowed", "rejected"]
    reasons: list[str] = Field(default_factory=list)


class RankingResult(BaseModel):
    opportunities: list[Opportunity] = Field(default_factory=list)
    rejected_ideas: list[RejectedIdea] = Field(default_factory=list)
    themes: list[Theme] = Field(default_factory=list)
    metrics: list[ThemeMetrics] = Field(default_factory=list)


class EvidenceEntry(BaseModel):
    insight_id: str
    claim_id: str
    citation: Citation
    theme_id: str | None = None
    score_id: str | None = None
