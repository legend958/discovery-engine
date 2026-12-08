"""Service layer for the Streamlit browser UI.

This keeps the UI thin: retrieval, grounded analysis, ranking and the evidence
ledger come from the same modules used by the CLI and evaluation harness.
"""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from uuid import uuid4

import httpx

from src.analysis.analyst import build_analyst
from src.analysis.evidence_log import EvidenceLedgerError, EvidenceLog
from src.analysis.gaps import is_customer_chunk
from src.analysis.models import EvidenceEntry, Insight, RankingResult
from src.analysis.questions import (
    QUESTION_SPECS,
    display_evidence_id,
    finding_from_evidence_id,
    finding_title,
    split_filters,
)
from src.analysis.ranker import build_opportunities
from src.analysis.runner import DiscoveryRunner
from src.api.report import build_report
from src.api.schemas import (
    AnalyzeResponse,
    EvidenceEntrySchema,
    InsightSchema,
    OpportunitySchema,
    RejectedIdeaSchema,
    RetrievalDiagnosticsSchema,
    ThemeMetricsSchema,
    ThemeSchema,
)
from src.config import Settings, get_settings
from src.ingestion.indexer import index_chunks
from src.ingestion.loaders import load_corpus
from src.ingestion.models import ChunkRecord
from src.rag.sqlite_meta import SQLiteMetaStore
from src.rag.stratified import StratifiedRetriever, build_stratified_retriever


def clean_evidence_id(value: str) -> str:
    """Hide internal run and q-number prefixes from evidence identifiers."""
    return display_evidence_id(value)


@dataclass(frozen=True)
class RetrievalSummary:
    """Bias/retrieval diagnostics shown in the UI."""

    question_id: str
    top_k: int
    strata: dict[str, int]
    platforms: dict[str, int]
    raw_platforms: dict[str, int]
    gaps: list[str]
    stratified_one_star: int
    raw_one_star: int
    stratified_count: int
    raw_count: int


@dataclass(frozen=True)
class DiscoveryRun:
    """Everything the UI needs to render one analysis run."""

    insights: list[Insight]
    ranking: RankingResult | None
    retrieval: RetrievalSummary
    evidence_entries: list[EvidenceEntry]
    provider_mode: str
    analyst_error: str | None
    evidence_log_error: str | None


def store_status(settings: Settings | None = None) -> dict[str, Any]:
    """Report whether the local indexes exist and contain chunks."""
    config = settings or get_settings()
    metadata_exists = config.meta_db.exists()
    metadata_count = 0
    if metadata_exists:
        try:
            metadata_count = SQLiteMetaStore(config.meta_db).count()
        except sqlite3.Error:
            metadata_count = 0
    vector_exists = config.vector_dir.exists()
    bm25_exists = config.bm25_index.exists()
    return {
        "ready": metadata_exists and vector_exists and bm25_exists and metadata_count > 0,
        "metadata_count": metadata_count,
        "metadata_exists": metadata_exists,
        "vector_exists": vector_exists,
        "bm25_exists": bm25_exists,
        "meta_db": str(config.meta_db),
    }


def rebuild_index(
    *, settings: Settings | None = None, corpus_dir: str | Path | None = None
) -> dict[str, Any]:
    """Load the corpus and rebuild vector, metadata and BM25 stores."""
    config = settings or get_settings()
    if corpus_dir:
        config = config.model_copy(update={"corpus_dir": Path(corpus_dir).resolve()})
    config.ensure_store_dirs()
    chunks, ingestion_report = load_corpus(config)
    index_report = index_chunks(chunks, config)
    return {
        "files_seen": len(ingestion_report.files_seen),
        "records_indexed": ingestion_report.records_indexed,
        "records_skipped": ingestion_report.records_skipped,
        "chunks_indexed": ingestion_report.chunks_indexed,
        "indexed": index_report.chunks_upserted,
        "vector_count": index_report.vector_count,
        "metadata_count": index_report.metadata_count,
        "bm25_documents": index_report.bm25_documents,
        "errors": [error.message for error in ingestion_report.errors],
    }


def filter_options(settings: Settings | None = None) -> dict[str, list[str]]:
    """Read available segment values directly from the metadata tables."""
    config = settings or get_settings()
    empty: dict[str, list[str]] = {"city": [], "service_category": [], "platform": []}
    if not config.meta_db.exists():
        return empty

    def distinct(column: str, exclusions: tuple[str, ...] = ("", "unknown")) -> list[str]:
        placeholders = ", ".join("?" for _ in exclusions)
        sql = f"SELECT DISTINCT {column} FROM chunks"
        if exclusions:
            sql += f" WHERE {column} NOT IN ({placeholders})"
        sql += f" ORDER BY {column}"
        with sqlite3.connect(config.meta_db) as connection:
            rows = connection.execute(sql, exclusions).fetchall()
        return [str(row[0]) for row in rows]

    return {
        "city": distinct("city"),
        "service_category": distinct("service_category"),
        "platform": distinct("source_platform"),
    }


_CORPUS_COLUMNS = frozenset(
    {"source_platform", "city", "service_category", "file_family"}
)


def _corpus_where(
    *,
    search: str,
    platform: str,
    city: str,
    service_category: str,
    rating: str,
    only_verbatim: bool,
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if search.strip():
        like = f"%{search.strip().lower()}%"
        clauses.append(
            "(LOWER(json_extract(payload, '$.text')) LIKE ? "
            "OR LOWER(doc_id) LIKE ? "
            "OR LOWER(json_extract(payload, '$.source_url')) LIKE ?)"
        )
        params.extend([like, like, like])
    for column, value in (
        ("source_platform", platform),
        ("city", city),
        ("service_category", service_category),
    ):
        if value and value != "(all)":
            clauses.append(f"{column} = ?")
            params.append(value)
    if rating and rating != "(all)":
        lower = float(rating)
        clauses.append("json_extract(payload, '$.rating') >= ?")
        params.append(lower)
        clauses.append("json_extract(payload, '$.rating') < ?")
        params.append(lower + 1)
    if only_verbatim:
        clauses.append("has_verbatim_text = 1")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where, params


def corpus_count(
    *,
    settings: Settings | None = None,
    search: str = "",
    platform: str = "(all)",
    city: str = "(all)",
    service_category: str = "(all)",
    rating: str = "(all)",
    only_verbatim: bool = False,
) -> int:
    """Count corpus chunks matching the data-explorer filters."""
    config = settings or get_settings()
    if not config.meta_db.exists():
        return 0
    where, params = _corpus_where(
        search=search,
        platform=platform,
        city=city,
        service_category=service_category,
        rating=rating,
        only_verbatim=only_verbatim,
    )
    with sqlite3.connect(config.meta_db) as connection:
        return int(
            connection.execute(f"SELECT COUNT(*) FROM chunks {where}", params).fetchone()[0]
        )


def corpus_rows(
    *,
    settings: Settings | None = None,
    search: str = "",
    platform: str = "(all)",
    city: str = "(all)",
    service_category: str = "(all)",
    rating: str = "(all)",
    only_verbatim: bool = False,
    limit: int | None = 50,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Return display-ready corpus rows for the data explorer."""
    config = settings or get_settings()
    if not config.meta_db.exists():
        return []
    where, params = _corpus_where(
        search=search,
        platform=platform,
        city=city,
        service_category=service_category,
        rating=rating,
        only_verbatim=only_verbatim,
    )
    sql = f"SELECT payload FROM chunks {where} ORDER BY doc_id, chunk_id"
    if limit is not None:
        sql += " LIMIT ? OFFSET ?"
        params.extend([limit, offset])
    with sqlite3.connect(config.meta_db) as connection:
        payloads = [row[0] for row in connection.execute(sql, params).fetchall()]
    rows: list[dict[str, Any]] = []
    for payload in payloads:
        chunk = ChunkRecord.model_validate_json(payload)
        signals = chunk.behavioral_signals.model_dump()
        rows.append(
            {
                "doc_id": chunk.doc_id,
                "chunk_id": chunk.chunk_id,
                "source_platform": chunk.source_platform,
                "file_family": chunk.file_family or chunk.source_file,
                "city": chunk.city or "—",
                "service_category": chunk.service_category,
                "rating": chunk.rating,
                "date": chunk.date or "",
                "signals": ", ".join(name for name, active in signals.items() if active),
                "author": chunk.author or "—",
                "text": chunk.text,
                "source_url": chunk.source_url,
            }
        )
    return rows


def corpus_distribution(
    column: str, *, settings: Settings | None = None, limit: int = 25
) -> dict[str, int]:
    """Counts for one metadata column, used by the data-explorer charts."""
    if column not in _CORPUS_COLUMNS:
        raise ValueError(f"unsupported corpus column: {column}")
    config = settings or get_settings()
    if not config.meta_db.exists():
        return {}
    with sqlite3.connect(config.meta_db) as connection:
        rows = connection.execute(
            f"SELECT {column}, COUNT(*) FROM chunks GROUP BY {column} "
            "ORDER BY COUNT(*) DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return {str(name or "(blank)"): int(count) for name, count in rows}


def corpus_csv(**filters: Any) -> str:
    """CSV of every corpus row matching the data-explorer filters."""
    rows = corpus_rows(limit=None, **filters)
    return _write_csv(tuple(rows[0]) if rows else ("doc_id",), [list(row.values()) for row in rows])


def _one_star_count(chunks: Sequence[ChunkRecord]) -> int:
    return sum(1 for chunk in chunks if chunk.rating is not None and chunk.rating <= 1.0)


def _retrieval_summary(
    *,
    question_id: str,
    filters: dict[str, Any],
    top_k: int,
    retriever: StratifiedRetriever,
    settings: Settings,
) -> RetrievalSummary:
    spec = QUESTION_SPECS[question_id if question_id in QUESTION_SPECS else "q1"]
    metadata_filters, _ = split_filters(spec.id, filters)
    result = retriever.retrieve(spec.retrieval_query, metadata_filters, top_k)
    metadata = SQLiteMetaStore(settings.meta_db)
    raw_chunks = [
        chunk
        for chunk_id in result.raw_top_k
        if (chunk := metadata.get(chunk_id)) is not None
    ]
    return RetrievalSummary(
        question_id=spec.id,
        top_k=top_k,
        strata=dict(result.strata_counts),
        platforms=dict(result.platform_distribution),
        raw_platforms=dict(result.raw_platform_distribution),
        gaps=list(result.gaps),
        stratified_one_star=_one_star_count(result.chunks),
        raw_one_star=_one_star_count(raw_chunks),
        stratified_count=len(result.chunks),
        raw_count=len(raw_chunks),
    )


def run_discovery(
    *,
    question_id: str = "q1",
    question: str | None = None,
    filters: dict[str, Any],
    top_k: int,
    include_opportunities: bool = True,
    dry_run: bool = False,
    settings: Settings | None = None,
    retriever: StratifiedRetriever | None = None,
) -> DiscoveryRun:
    """Run grounded analysis and optional opportunity ranking for the UI."""
    config = settings or get_settings()
    active_retriever = retriever or build_stratified_retriever(config)
    analyst = build_analyst(config, force_offline=dry_run)
    runner = DiscoveryRunner(
        retriever=active_retriever,
        analyst=analyst,
        settings=config,
    )

    if question and question.strip():
        insights = [runner.run_question(question_id, filters, top_k, question_text=question)]
    else:
        question_ids = None if question_id == "all" else [question_id]
        insights = runner.run_all(
            filters=filters, top_k=top_k, question_ids=question_ids
        )

    ranking: RankingResult | None = None
    if include_opportunities:
        metadata = SQLiteMetaStore(config.meta_db)
        reviewed_chunks = [
            chunk
            for chunk_id in metadata.all_ids()
            if (chunk := metadata.get(chunk_id)) is not None and is_customer_chunk(chunk)
        ]
        ranking = build_opportunities(
            insights,
            reviewed_chunks=reviewed_chunks,
        )

    evidence_log = EvidenceLog()
    evidence_log.log_insights(insights, run_id="streamlit")
    if ranking is not None:
        evidence_log.log_themes(ranking.themes, insights, run_id="streamlit")
        evidence_log.log_scores(ranking.opportunities, insights, run_id="streamlit")
        evidence_log.log_rejections(ranking.rejected_ideas)

    evidence_log_error: str | None = None
    try:
        evidence_log.validate(
            insights,
            list(ranking.themes) if ranking else [],
            list(ranking.opportunities) if ranking else [],
            list(ranking.rejected_ideas) if ranking else [],
            run_id="streamlit",
        )
    except EvidenceLedgerError as exc:
        evidence_log_error = str(exc)

    if dry_run:
        provider_mode = "offline deterministic"
    elif config.llm_provider == "groq":
        provider_mode = "groq analyst (offline fallback on error)"
    else:
        provider_mode = "offline analyst"

    return DiscoveryRun(
        insights=insights,
        ranking=ranking,
        retrieval=_retrieval_summary(
            question_id=question_id,
            filters=filters,
            top_k=top_k,
            retriever=active_retriever,
            settings=config,
        ),
        evidence_entries=list(evidence_log.entries),
        provider_mode=provider_mode,
        analyst_error=getattr(analyst, "last_error", None),
        evidence_log_error=evidence_log_error,
    )


def _write_csv(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return buffer.getvalue()


def insights_csv(insights: Sequence[Insight]) -> str:
    """CSV with one row per grounded claim/citation pair."""
    headers = (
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
        "verbatim_quote",
    )
    rows: list[list[Any]] = []
    for insight in insights:
        for claim in insight.claims:
            citation_rows = claim.citations or [None]
            for citation in citation_rows:
                rows.append(
                    [
                        finding_title(insight.question_id),
                        insight.status,
                        claim.observation_status,
                        claim.statement,
                        citation.doc_id if citation else "",
                        citation.chunk_id if citation else "",
                        citation.source_platform if citation else "",
                        citation.city if citation else "",
                        citation.service_category if citation else "",
                        citation.source_url if citation else "",
                        citation.author if citation else "",
                        citation.rating if citation else "",
                        citation.quote if citation else "",
                    ]
                )
    return _write_csv(headers, rows)


def opportunities_csv(ranking: RankingResult | None) -> str:
    """CSV with one row per ranked customer-side opportunity."""
    headers = (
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
        "denominator_share",
        "severity",
        "alignment",
        "constraint_status",
        "citation_count",
        "observability_gaps",
    )
    rows: list[list[Any]] = []
    if ranking is not None:
        for opportunity in ranking.opportunities:
            rows.append(
                [
                    opportunity.rank,
                    opportunity.opportunity_id,
                    opportunity.theme_id,
                    opportunity.title,
                    opportunity.hypothesis,
                    opportunity.target_segment,
                    opportunity.segment_justification,
                    json.dumps(
                        opportunity.segment_evidence,
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    opportunity.rationale,
                    opportunity.frequency,
                    f"{opportunity.share:.4f}",
                    f"{opportunity.severity:.3f}",
                    f"{opportunity.alignment:.3f}",
                    opportunity.constraint_status,
                    len(opportunity.citations),
                    " | ".join(opportunity.observability_gaps),
                ]
            )
    return _write_csv(headers, rows)


def rejected_ideas_csv(ranking: RankingResult | None) -> str:
    """CSV with prohibited/out-of-scope ideas and rejection reasons."""
    headers = ("idea_id", "idea", "theme_id", "reasons")
    rows: list[list[Any]] = []
    if ranking is not None:
        for rejected in ranking.rejected_ideas:
            rows.append(
                [
                    rejected.idea_id,
                    rejected.idea,
                    rejected.theme_id or "",
                    " | ".join(rejected.reasons),
                ]
            )
    return _write_csv(headers, rows)


def evidence_log_csv(entries: Sequence[EvidenceEntry]) -> str:
    """CSV of the layered 1:1 evidence ledger."""
    headers = (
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
        "verbatim_quote",
    )
    rows = [
        [
            finding_from_evidence_id(entry.insight_id),
            clean_evidence_id(entry.claim_id),
            entry.theme_id or "",
            entry.score_id or "",
            entry.citation.doc_id,
            entry.citation.chunk_id,
            entry.citation.source_platform,
            entry.citation.city,
            entry.citation.service_category,
            entry.citation.source_url,
            entry.citation.author,
            entry.citation.quote,
        ]
        for entry in entries
    ]
    return _write_csv(headers, rows)


def run_json(result: DiscoveryRun) -> str:
    """Deterministic UI run payload, excluding opportunity ranking artifacts."""
    payload: dict[str, Any] = {
        "provider_mode": result.provider_mode,
        "analyst_error": result.analyst_error,
        "evidence_log_error": result.evidence_log_error,
        "retrieval": {
            "finding": finding_title(result.retrieval.question_id),
            "top_k": result.retrieval.top_k,
            "strata": result.retrieval.strata,
            "platforms": result.retrieval.platforms,
            "raw_platforms": result.retrieval.raw_platforms,
            "gaps": result.retrieval.gaps,
            "stratified_one_star": result.retrieval.stratified_one_star,
            "raw_one_star": result.retrieval.raw_one_star,
        },
        "insights": [
            {
                key: value
                for key, value in {
                    "finding_title": finding_title(insight.question_id),
                    **insight.model_dump(),
                }.items()
                if key not in {"question_id", "question"}
            }
            for insight in result.insights
        ],
    }
    return json.dumps(payload, indent=2)


def _schema(model: Any, schema_cls: Any) -> Any:
    return schema_cls.model_validate(model.model_dump())


def as_analyze_response(result: DiscoveryRun) -> AnalyzeResponse:
    """Adapt a UI run to the API response model used by the report builder."""
    ranking = result.ranking
    themes = list(ranking.themes) if ranking else []
    opportunities = list(ranking.opportunities) if ranking else []
    rejections = list(ranking.rejected_ideas) if ranking else []

    per_question: dict[str, dict[str, Any]] = {}
    unavailable_filters: list[str] = []
    gaps: list[str] = []
    for insight in result.insights:
        per_question[insight.question_id] = dict(insight.evidence_distribution)
        for gap in insight.observability_gaps:
            if gap not in gaps:
                gaps.append(gap)
        for name in insight.evidence_distribution.get("unavailable_filters", []):
            if name not in unavailable_filters:
                unavailable_filters.append(name)
    for opportunity in opportunities:
        for gap in opportunity.observability_gaps:
            if gap not in gaps:
                gaps.append(gap)

    retrieval = result.retrieval
    return AnalyzeResponse(
        run_id=f"ui-{uuid4().hex[:12]}",
        created_at=datetime.now(timezone.utc),
        provider_mode=result.provider_mode,
        analyst_error=result.analyst_error,
        evidence_log_error=result.evidence_log_error,
        insights=[_schema(item, InsightSchema) for item in result.insights],
        themes=[_schema(item, ThemeSchema) for item in themes],
        metrics=[
            _schema(item, ThemeMetricsSchema)
            for item in (ranking.metrics if ranking else [])
        ],
        opportunities=[_schema(item, OpportunitySchema) for item in opportunities],
        rejected_ideas=[_schema(item, RejectedIdeaSchema) for item in rejections],
        evidence_log=[_schema(item, EvidenceEntrySchema) for item in result.evidence_entries],
        evidence_distribution={
            "by_question": per_question,
            "unavailable_filters": unavailable_filters,
        },
        observability_gaps=gaps,
        retrieval=RetrievalDiagnosticsSchema(
            question_id=retrieval.question_id,
            top_k=retrieval.top_k,
            strata=dict(retrieval.strata),
            platforms=dict(retrieval.platforms),
            raw_platforms=dict(retrieval.raw_platforms),
            gaps=list(retrieval.gaps),
            stratified_one_star=retrieval.stratified_one_star,
            raw_one_star=retrieval.raw_one_star,
            stratified_count=retrieval.stratified_count,
            raw_count=retrieval.raw_count,
        ),
    )


def report_html(result: DiscoveryRun) -> str:
    """HTML executive summary, identical in shape to the API/n8n report."""
    return build_report(as_analyze_response(result), format="html").body


def report_markdown(result: DiscoveryRun) -> str:
    """Markdown executive summary for offline sharing."""
    return build_report(as_analyze_response(result), format="markdown").body


def report_bundle_zip(result: DiscoveryRun) -> bytes:
    """Package every report artifact for a run into one downloadable ZIP."""
    artifacts = {
        "discovery_report.html": report_html(result).encode("utf-8"),
        "discovery_report.md": report_markdown(result).encode("utf-8"),
        "insights.csv": insights_csv(result.insights).encode("utf-8-sig"),
        "evidence_log.csv": evidence_log_csv(result.evidence_entries).encode("utf-8-sig"),
        "discovery_run.json": run_json(result).encode("utf-8"),
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in artifacts.items():
            archive.writestr(name, content)
    return buffer.getvalue()


@dataclass(frozen=True)
class ReportDelivery:
    """Result of requesting report delivery by email."""

    ok: bool
    message: str
    status_code: int | None = None


def report_request_payload(
    *,
    recipient: str,
    base_url: str,
    dry_run: bool,
    top_k: int,
    question_id: str = "all",
    filters: dict[str, str] | None = None,
    include_opportunities: bool = True,
) -> dict[str, Any]:
    """Payload accepted by the n8n Webhook node in discovery_report_workflow.json."""
    return {
        "recipient": recipient,
        "baseUrl": base_url.rstrip("/"),
        "dryRun": dry_run,
        "topK": top_k,
        "questionId": question_id,
        "filters": dict(filters or {}),
        "includeOpportunities": include_opportunities,
    }


def send_report_via_n8n(
    *,
    webhook_url: str,
    payload: dict[str, Any],
    token: str | None = None,
    timeout: float = 30.0,
) -> ReportDelivery:
    """Ask n8n to run the report workflow. The engine never sends email itself."""
    if not webhook_url.strip().lower().startswith(("http://", "https://")):
        return ReportDelivery(
            False,
            "Email delivery is not configured. Please contact the administrator.",
        )
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Discovery-Token"] = token
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.post(webhook_url, json=payload, headers=headers)
    except httpx.HTTPError:
        return ReportDelivery(
            False, "Could not reach the report service. Please try again."
        )
    if response.status_code >= 400:
        return ReportDelivery(
            False,
            "The report service rejected the request. Please try again.",
            response.status_code,
        )
    return ReportDelivery(
        True,
        "Report queued. It will arrive by email shortly.",
        response.status_code,
    )
