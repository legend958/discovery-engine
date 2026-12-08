"""Shared service functions used by the FastAPI app and the CLI (ADR-2).

Keeping ingestion, analysis, export and reporting here means the HTTP API and
the command-line interface cannot drift apart. Domain objects are converted to
Pydantic response schemas at the boundary, and every response remains
citation-shaped (architecture.md A5.3).
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.analysis.analyst import Analyst, build_analyst
from src.analysis.evidence_log import EvidenceLedgerError, EvidenceLog
from src.analysis.gaps import is_customer_chunk
from src.analysis.models import EvidenceEntry, Insight, RankingResult
from src.analysis.questions import QUESTION_SPECS, split_filters
from src.analysis.ranker import build_opportunities
from src.analysis.runner import DiscoveryRunner
from src.api.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    AskRequest,
    EvalResponse,
    EvidenceEntrySchema,
    IngestResponse,
    InsightSchema,
    OpportunitySchema,
    RejectedIdeaSchema,
    ReportFormat,
    ReportResponse,
    RetrievalDiagnosticsSchema,
    ThemeMetricsSchema,
    ThemeSchema,
)
from src.config import Settings, get_settings
from src.ingestion.indexer import index_chunks
from src.ingestion.loaders import load_corpus
from src.ingestion.models import ChunkRecord, IngestionReport
from src.rag.sqlite_meta import SQLiteMetaStore
from src.rag.stratified import (
    RetrievalResult,
    StratifiedRetriever,
    build_stratified_retriever,
)


class RunNotFoundError(KeyError):
    """Raised when an export/report is requested for a missing run id."""


@dataclass(frozen=True)
class RunContext:
    """A registered run: response schemas plus the original domain objects."""

    response: AnalyzeResponse
    insights: list[Insight] = field(default_factory=list)
    ranking: RankingResult | None = None
    evidence_entries: list[EvidenceEntry] | None = None


_RUNS: dict[str, RunContext] = {}
_LAST_RUN_ID: str | None = None
_RUN_LOCK = threading.RLock()


def _clear_runs_locked() -> None:
    _RUNS.clear()


def clear_runs() -> None:
    """Forget in-memory runs (used by tests and long-lived workers)."""
    with _RUN_LOCK:
        _clear_runs_locked()


def register_run(context: RunContext) -> str:
    """Store a run and make it the default for export/report requests."""
    global _LAST_RUN_ID
    with _RUN_LOCK:
        run_id = context.response.run_id
        _RUNS[run_id] = context
        _LAST_RUN_ID = run_id
    return run_id


def register_response(response: AnalyzeResponse) -> str:
    """Register a run reconstructed from a serialized ``AnalyzeResponse``."""
    return register_run(RunContext(response=response))


def get_run(run_id: str | None = None) -> RunContext:
    """Return a run by id, or the most recent one when no id is supplied."""
    with _RUN_LOCK:
        target = run_id or _LAST_RUN_ID
        if target is None or target not in _RUNS:
            raise RunNotFoundError(
                f"unknown run id '{target}'; run /analyze first"
            )
        return _RUNS[target]


def latest_run_id() -> str | None:
    with _RUN_LOCK:
        return _LAST_RUN_ID


def _new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"run-{stamp}-{uuid.uuid4().hex[:8]}"


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------


def ingest_corpus(
    *,
    corpus_dir: str | Path | None = None,
    source_hint: str | None = None,
    settings: Settings | None = None,
) -> IngestResponse:
    """Load and index the configured corpus (or an explicit directory)."""
    config = settings or get_settings()
    if corpus_dir:
        config = config.model_copy(
            update={"corpus_dir": Path(corpus_dir).resolve()}
        )
    if source_hint and source_hint in config.file_families:
        config = config.model_copy(
            update={"corpus_file_families": source_hint}
        )

    chunks, ingestion_report = load_corpus(config)
    index_report = index_chunks(chunks, config)
    return _ingest_response(ingestion_report, index_report)


def ingest_uploads(
    *,
    uploads: Sequence[tuple[str, bytes]],
    source_hint: str | None = None,
    settings: Settings | None = None,
) -> IngestResponse:
    """Write uploaded CSV/Markdown files to a temp corpus and index them.

    Uploads live only for the duration of indexing; all durable state goes to
    the configured vector, metadata and BM25 stores.
    """
    if not uploads:
        raise ValueError("no uploaded files were provided")
    config = settings or get_settings()
    known_families = config.file_families

    with tempfile.TemporaryDirectory(prefix="discovery-uploads-") as tmp:
        target_dir = Path(tmp)
        for raw_name, content in uploads:
            name = Path(raw_name).name
            if source_hint and not any(
                name.lower().startswith(family) for family in known_families
            ):
                name = f"{source_hint}_{name}"
            (target_dir / name).write_bytes(content)
        return ingest_corpus(
            corpus_dir=target_dir, source_hint=None, settings=config
        )


def _ingest_response(
    report: IngestionReport, index_report: Any
) -> IngestResponse:
    """Convert loader/indexer reports to the API response schema."""
    return IngestResponse(
        files_seen=len(report.files_seen),
        files_by_family=dict(report.files_by_family),
        records_indexed=report.records_indexed,
        records_skipped=report.records_skipped,
        chunks_indexed=report.chunks_indexed,
        quote_less_count=report.quote_less_count,
        enrichment_counts=dict(report.enrichment_counts),
        chunks_by_platform=dict(report.chunks_by_platform),
        coverage_gaps=list(report.coverage_gaps),
        errors=[
            {"source_file": error.source_file, "message": error.message}
            for error in report.errors
        ],
        indexed=index_report.chunks_upserted,
        embedding_dim=index_report.embedding_dim,
        vector_count=index_report.vector_count,
        metadata_count=index_report.metadata_count,
        bm25_documents=index_report.bm25_documents,
        store_paths=dict(asdict(index_report)["store_paths"]),
    )


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def _reviews_for_ranking(settings: Settings) -> list[ChunkRecord]:
    """Load verbatim customer chunks for theme quantification."""
    metadata = SQLiteMetaStore(settings.meta_db)
    return [
        chunk
        for chunk_id in metadata.all_ids()
        if (chunk := metadata.get(chunk_id)) is not None
        and is_customer_chunk(chunk)
    ]


def _one_star_count(chunks: Sequence[ChunkRecord]) -> int:
    return sum(1 for chunk in chunks if chunk.rating is not None and chunk.rating <= 1.0)


def _retrieval_diagnostics(
    *,
    question_id: str,
    filters: Mapping[str, Any],
    top_k: int,
    retriever: StratifiedRetriever,
    settings: Settings,
) -> RetrievalDiagnosticsSchema:
    """Expose raw-vs-stratified top-k diagnostics for the bias requirement."""
    spec_id = question_id if question_id in QUESTION_SPECS else "q1"
    spec = QUESTION_SPECS[spec_id]
    metadata_filters, _ = split_filters(spec.id, dict(filters))
    result: RetrievalResult = retriever.retrieve(
        spec.retrieval_query, metadata_filters, top_k
    )
    metadata = SQLiteMetaStore(settings.meta_db)
    raw_chunks = [
        chunk
        for chunk_id in result.raw_top_k
        if (chunk := metadata.get(chunk_id)) is not None
    ]
    return RetrievalDiagnosticsSchema(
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


def _schema(model: Any, schema_cls: Any) -> Any:
    return schema_cls.model_validate(model.model_dump())


def analyze(
    *,
    question_id: str = "all",
    question: str | None = None,
    filters: Mapping[str, Any] | None = None,
    top_k: int | None = None,
    include_opportunities: bool = True,
    dry_run: bool = False,
    candidate_ideas: Sequence[str] = (),
    settings: Settings | None = None,
    retriever: StratifiedRetriever | None = None,
    analyst: Analyst | None = None,
    runner: DiscoveryRunner | None = None,
    register: bool = True,
) -> AnalyzeResponse:
    """Run grounded discovery, ranking and evidence logging as one operation."""
    config = settings or get_settings()
    active_filters = dict(filters or {})
    active_top_k = top_k or config.top_k
    active_retriever = retriever or build_stratified_retriever(config)
    active_analyst = analyst or build_analyst(config, force_offline=dry_run)
    active_runner = runner or DiscoveryRunner(
        retriever=active_retriever,
        analyst=active_analyst,
        settings=config,
    )

    if question and question.strip():
        insights = [active_runner.run_question(question_id, active_filters, active_top_k, question_text=question)]
    else:
        question_ids = None if question_id == "all" else [question_id]
        insights = active_runner.run_all(
            filters=active_filters,
            top_k=active_top_k,
            question_ids=question_ids,
        )

    ranking: RankingResult | None = None
    if include_opportunities:
        ranking = build_opportunities(
            insights,
            reviewed_chunks=_reviews_for_ranking(config),
            candidate_ideas=list(candidate_ideas),
        )

    themes = list(ranking.themes) if ranking else []
    opportunities = list(ranking.opportunities) if ranking else []
    rejections = list(ranking.rejected_ideas) if ranking else []

    run_id = _new_run_id()
    evidence_log = EvidenceLog()
    evidence_log.log_insights(insights, run_id=run_id)
    if ranking is not None:
        evidence_log.log_themes(themes, insights, run_id=run_id)
        evidence_log.log_scores(opportunities, insights, run_id=run_id)
        evidence_log.log_rejections(rejections)

    evidence_log_error: str | None = None
    try:
        evidence_log.validate(
            insights, themes, opportunities, rejections, run_id=run_id
        )
    except EvidenceLedgerError as exc:
        evidence_log_error = str(exc)

    unavailable_filters: list[str] = []
    per_question: dict[str, dict[str, Any]] = {}
    gaps: list[str] = []
    for insight in insights:
        per_question[insight.question_id] = dict(insight.evidence_distribution)
        for gap in insight.observability_gaps:
            if gap not in gaps:
                gaps.append(gap)
        for name in insight.evidence_distribution.get("unavailable_filters", []):
            if name not in unavailable_filters:
                unavailable_filters.append(name)
    if ranking is not None:
        for opportunity in opportunities:
            for gap in opportunity.observability_gaps:
                if gap not in gaps:
                    gaps.append(gap)

    if dry_run:
        provider_mode = "offline deterministic"
    elif config.llm_provider == "groq":
        provider_mode = "groq analyst (offline fallback on error)"
    else:
        provider_mode = "offline analyst"

    response = AnalyzeResponse(
        run_id=run_id,
        created_at=datetime.now(timezone.utc),
        provider_mode=provider_mode,
        analyst_error=getattr(active_analyst, "last_error", None),
        evidence_log_error=evidence_log_error,
        insights=[_schema(item, InsightSchema) for item in insights],
        themes=[_schema(item, ThemeSchema) for item in themes],
        metrics=[_schema(item, ThemeMetricsSchema) for item in (ranking.metrics if ranking else [])],
        opportunities=[_schema(item, OpportunitySchema) for item in opportunities],
        rejected_ideas=[_schema(item, RejectedIdeaSchema) for item in rejections],
        evidence_log=[
            _schema(entry, EvidenceEntrySchema) for entry in evidence_log.entries
        ],
        evidence_distribution={
            "by_finding": per_question,
            "unavailable_filters": unavailable_filters,
        },
        observability_gaps=gaps,
        retrieval=_retrieval_diagnostics(
            question_id=insights[0].question_id if insights else question_id,
            filters=active_filters,
            top_k=active_top_k,
            retriever=active_retriever,
            settings=config,
        ) if insights and insights[0].question_id in QUESTION_SPECS else None,
    )

    if register:
        register_run(
            RunContext(
                response=response,
                insights=insights,
                ranking=ranking,
                evidence_entries=list(evidence_log.entries),
            )
        )
    return response


def analyze_from_request(
    request: AnalyzeRequest, *, settings: Settings | None = None, **kwargs: Any
) -> AnalyzeResponse:
    """Convenience adapter for API handlers and CLI argument objects."""
    return analyze(
        question_id=request.question_id,
        question=request.question,
        filters=request.filters.as_dict(),
        top_k=request.top_k,
        include_opportunities=request.include_opportunities,
        dry_run=request.dry_run,
        candidate_ideas=request.candidate_ideas,
        settings=settings,
        **kwargs,
    )


def ask_question(
    request: AskRequest, *, settings: Settings | None = None, **kwargs: Any
) -> AnalyzeResponse:
    """Answer a custom in-scope question (or refuse out-of-scope)."""
    return analyze(
        question_id="custom",
        question=request.question,
        filters=request.filters.as_dict(),
        top_k=request.top_k,
        include_opportunities=False,
        dry_run=request.dry_run,
        settings=settings,
        **kwargs,
    )


def load_run(path: str | Path) -> AnalyzeResponse:
    """Load a serialized ``analyze --json-report`` payload."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        raise ValueError(
            "legacy insight-only JSON cannot be exported; re-run analyze "
            "with the current CLI version"
        )
    return AnalyzeResponse.model_validate(payload)


# ---------------------------------------------------------------------------
# Evaluation and reporting
# ---------------------------------------------------------------------------


def run_evaluation(
    *,
    min_recall: float = 0.8,
    report_path: str | Path | None = None,
    settings: Settings | None = None,
) -> EvalResponse:
    """Invoke the Phase 6 golden-set harness through the shared API."""
    from eval.run_eval import DEFAULT_REPORT_PATH, run_eval
    from eval.metrics import EvalReport

    target = Path(report_path) if report_path else DEFAULT_REPORT_PATH
    report: EvalReport = run_eval(
        output_path=target, min_recall=min_recall, settings=settings
    )
    return EvalResponse(
        passed=report.passed,
        report=json.loads(report.model_dump_json()),
        report_path=str(target),
    )


def build_report(
    run: RunContext | AnalyzeResponse,
    *,
    format: ReportFormat = "html",
) -> ReportResponse:
    """Render a Gmail-ready summary payload (no email is sent here)."""
    from src.api.report import build_report as render_report

    response = run.response if isinstance(run, RunContext) else run
    return render_report(response, format=format)
