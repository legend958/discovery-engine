"""Pydantic request/response models for the FastAPI and CLI interface layer.

Citation-shaped objects deliberately carry the full architecture.md A5.3
evidence fields so no export or API response can quietly drop traceability.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

QuestionId = Literal["all", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8"]
ExportType = Literal["insights", "opportunities", "evidence_log"]
ReportFormat = Literal["html", "markdown"]


class APIModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class SegmentFilters(APIModel):
    city: str | None = None
    service_category: str | None = None
    household_type: str | None = None
    acquisition_channel: str | None = None

    def as_dict(self) -> dict[str, str]:
        return {
            key: value
            for key, value in self.model_dump().items()
            if value not in (None, "")
        }


class CitationSchema(APIModel):
    doc_id: str
    chunk_id: str
    source_platform: str
    city: str
    service_category: str
    source_url: str
    author: str
    quote: str
    rating: float | None = None
    churn_signal: bool = False
    unmet_need: bool = False
    post_service_expectation: bool = False
    offline_alternative_mentioned: bool = False


class ClaimSchema(APIModel):
    statement: str
    citations: list[CitationSchema] = Field(default_factory=list)
    observation_status: Literal["observed", "inferred"] = "observed"


class InsightSchema(APIModel):
    question_id: str
    question: str
    segment_filters: dict[str, Any] = Field(default_factory=dict)
    answer: str
    claims: list[ClaimSchema] = Field(default_factory=list)
    citations: list[CitationSchema] = Field(default_factory=list)
    evidence_distribution: dict[str, Any] = Field(default_factory=dict)
    observability_gaps: list[str] = Field(default_factory=list)
    rejected_answers: list[str] = Field(default_factory=list)
    status: Literal["answered", "insufficient_evidence"] = "answered"


class ThemeSchema(APIModel):
    theme_id: str
    label: str
    hypothesis: str
    summary: str
    claims: list[ClaimSchema] = Field(default_factory=list)
    citations: list[CitationSchema] = Field(default_factory=list)
    source_question_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    observability_gaps: list[str] = Field(default_factory=list)


class ThemeMetricsSchema(APIModel):
    theme_id: str
    frequency: int
    denominator: int
    share: float
    city_shares: dict[str, float] = Field(default_factory=dict)
    service_category_shares: dict[str, float] = Field(default_factory=dict)
    severity: float
    denominator_note: str
    citations: list[CitationSchema] = Field(default_factory=list)


class OpportunitySchema(APIModel):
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
    citations: list[CitationSchema] = Field(default_factory=list)
    observability_gaps: list[str] = Field(default_factory=list)


class RejectedIdeaSchema(APIModel):
    idea_id: str
    idea: str
    reasons: list[str] = Field(default_factory=list)
    theme_id: str | None = None
    citations: list[CitationSchema] = Field(default_factory=list)


class EvidenceEntrySchema(APIModel):
    insight_id: str
    claim_id: str
    citation: CitationSchema
    theme_id: str | None = None
    score_id: str | None = None


class RetrievalDiagnosticsSchema(APIModel):
    question_id: str
    top_k: int
    strata: dict[str, int] = Field(default_factory=dict)
    platforms: dict[str, int] = Field(default_factory=dict)
    raw_platforms: dict[str, int] = Field(default_factory=dict)
    gaps: list[str] = Field(default_factory=list)
    stratified_one_star: int = 0
    raw_one_star: int = 0
    stratified_count: int = 0
    raw_count: int = 0


class IngestRequest(APIModel):
    corpus_dir: str | None = None
    source_hint: str | None = None


class IngestErrorSchema(APIModel):
    source_file: str
    message: str


class IngestResponse(APIModel):
    files_seen: int
    files_by_family: dict[str, int] = Field(default_factory=dict)
    records_indexed: int
    records_skipped: int
    chunks_indexed: int
    quote_less_count: int
    enrichment_counts: dict[str, int] = Field(default_factory=dict)
    chunks_by_platform: dict[str, int] = Field(default_factory=dict)
    coverage_gaps: list[str] = Field(default_factory=list)
    errors: list[IngestErrorSchema] = Field(default_factory=list)
    indexed: int
    embedding_dim: int
    vector_count: int
    metadata_count: int
    bm25_documents: int
    store_paths: dict[str, str] = Field(default_factory=dict)


class AnalyzeRequest(APIModel):
    question_id: QuestionId = "all"
    question: str | None = Field(
        default=None,
        description="Optional custom user question. When provided, it is answered if in-scope (and mapped to a preset when possible).",
    )
    filters: SegmentFilters = Field(default_factory=SegmentFilters)
    top_k: int | None = Field(default=None, ge=1, le=200)
    include_opportunities: bool = True
    dry_run: bool = False
    candidate_ideas: list[str] = Field(default_factory=list)


class AskRequest(APIModel):
    question: str = Field(min_length=1)
    filters: SegmentFilters = Field(default_factory=SegmentFilters)
    top_k: int | None = Field(default=None, ge=1, le=200)
    dry_run: bool = False


class AnalyzeResponse(APIModel):
    run_id: str
    created_at: datetime
    provider_mode: str
    analyst_error: str | None = None
    evidence_log_error: str | None = None
    insights: list[InsightSchema] = Field(default_factory=list)
    themes: list[ThemeSchema] = Field(default_factory=list)
    metrics: list[ThemeMetricsSchema] = Field(default_factory=list)
    opportunities: list[OpportunitySchema] = Field(default_factory=list)
    rejected_ideas: list[RejectedIdeaSchema] = Field(default_factory=list)
    evidence_log: list[EvidenceEntrySchema] = Field(default_factory=list)
    evidence_distribution: dict[str, Any] = Field(default_factory=dict)
    observability_gaps: list[str] = Field(default_factory=list)
    retrieval: RetrievalDiagnosticsSchema | None = None


class EvalRequest(APIModel):
    min_recall: float = Field(default=0.8, ge=0.0, le=1.0)


class EvalResponse(APIModel):
    passed: bool
    report: dict[str, Any] = Field(default_factory=dict)
    report_path: str | None = None


class ReportResponse(APIModel):
    run_id: str
    format: ReportFormat
    subject: str
    body: str
    content_type: str
    headline_count: int
    evidence_entry_count: int
    evidence_distribution: dict[str, Any] = Field(default_factory=dict)
    observability_gaps: list[str] = Field(default_factory=list)
