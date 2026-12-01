"""Data models for ingestion.

`ChunkRecord` mirrors `architecture.md` §5.1 and is the canonical record passed
to the vector/metadata stores in Phase 2.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SourcePlatform = Literal[
    "play_store", "app_store", "google_maps", "reddit", "youtube", "ir_filing"
]
ServiceCategory = Literal[
    "ac_service_repair",
    "deep_cleaning",
    "bathroom_cleaning",
    "plumbing",
    "electrical",
    "carpentry",
    "salon_beauty",
    "appliance_repair",
    "other",
]
MetadataOrigin = Literal["deterministic", "llm"]


class BehavioralSignals(BaseModel):
    repeat_user_signal: bool = False
    churn_signal: bool = False
    offline_alternative_mentioned: bool = False
    post_service_expectation: bool = False
    unmet_need: bool = False


class RawReview(BaseModel):
    """Source-agnostic review extracted by a loader, before normalization."""

    family: str
    source_file: str
    row_index: int
    source_ref: str
    author: str = ""
    text: str = ""
    review_title: str | None = None
    rating_raw: str | None = None
    date_raw: str | None = None
    age_raw: str | None = None
    city_raw: str | None = None
    category_raw: str | None = None
    source_url: str = ""
    response_text: str = ""
    context: dict[str, str] = Field(default_factory=dict)
    language: str | None = None


class ChunkRecord(BaseModel):
    """Normalized chunk with full traceability metadata."""

    doc_id: str
    chunk_id: str
    text: str
    source_platform: SourcePlatform
    city: str = ""
    service_category: ServiceCategory = "other"
    rating: float | None = None
    sentiment_polarity: float = 0.0
    date: str | None = None
    age: str | None = None
    behavioral_signals: BehavioralSignals = Field(default_factory=BehavioralSignals)
    offline_alternative_detail: str | None = None
    source_url: str = ""
    author: str = ""
    metadata_origin: MetadataOrigin = "deterministic"
    has_verbatim_text: bool = True
    # Audit extensions used by the ingestion pipeline
    file_family: str = ""
    source_file: str = ""
    source_ref: str = ""
    review_title: str | None = None
    encoding_repaired: bool = False
    traceability_gaps: list[str] = Field(default_factory=list)


class IngestionError(BaseModel):
    source_file: str
    message: str


class IngestionReport(BaseModel):
    files_seen: list[str] = Field(default_factory=list)
    files_by_family: dict[str, int] = Field(default_factory=dict)
    records_indexed: int = 0
    records_skipped: int = 0
    chunks_indexed: int = 0
    quote_less_count: int = 0
    enrichment_counts: dict[str, int] = Field(default_factory=dict)
    chunks_by_platform: dict[str, int] = Field(default_factory=dict)
    coverage_gaps: list[str] = Field(default_factory=list)
    errors: list[IngestionError] = Field(default_factory=list)
