"""FastAPI interface for the discovery engine (PRD FR-7.1).

Start locally with::

    uvicorn src.api.app:app --reload

The API accepts n8n HTTP Request nodes as well as plain JSON clients. It never
sends email; ``/report/summary`` only returns a Gmail-ready payload.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUploadFile

from src.api import services
from src.api.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    AskRequest,
    ExportType,
    IngestRequest,
    IngestResponse,
    ReportFormat,
    ReportResponse,
)

app = FastAPI(
    title="Urban Company Discovery Engine API",
    version="0.1.0",
    description=(
        "Bias-aware RAG over customer evidence. All insights and opportunities "
        "are grounded in verbatim quotes and constrained to customer-side ideas."
    ),
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
async def ingest(request: Request) -> IngestResponse:
    """Ingest from CORPUS_DIR (JSON) or from uploaded CSV/Markdown files."""
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        corpus_dir = form.get("corpus_dir")
        source_hint = form.get("source_hint")
        uploads = [
            (item.filename or "upload.csv", await item.read())
            for item in form.getlist("files")
            if isinstance(item, StarletteUploadFile)
        ]
        try:
            if uploads:
                return await run_in_threadpool(
                    services.ingest_uploads,
                    uploads=uploads,
                    source_hint=source_hint,
                )
            return await run_in_threadpool(
                services.ingest_corpus,
                corpus_dir=corpus_dir,
                source_hint=source_hint,
            )
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    body = await request.body()
    payload = IngestRequest.model_validate_json(body) if body else IngestRequest()
    try:
        return await run_in_threadpool(
            services.ingest_corpus,
            corpus_dir=payload.corpus_dir,
            source_hint=payload.source_hint,
        )
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(payload: AnalyzeRequest | None = None) -> AnalyzeResponse:
    """Run grounded workflows (all 8 presets) or a custom in-scope question."""
    request = payload or AnalyzeRequest()
    try:
        return services.analyze_from_request(request)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/ask", response_model=AnalyzeResponse)
def ask(payload: AskRequest) -> AnalyzeResponse:
    """Answer a custom user question (in-scope only) with grounded evidence."""
    try:
        return services.ask_question(payload)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/export/csv")
def export_csv(
    type: ExportType = Query(..., description="CSV export to download"),
    run_id: str | None = Query(default=None, description="Run id; defaults to latest"),
    bom: bool = Query(default=False, description="Prefix the CSV with a UTF-8 BOM for Excel"),
) -> Response:
    """Download Insights, Opportunity Rankings or the AI Evidence Log."""
    try:
        run = services.get_run(run_id)
    except services.RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    response = run.response
    if type == "insights":
        from src.api.exporters import export_insights

        content = export_insights(response.insights, bom=bom)
    elif type == "opportunities":
        from src.api.exporters import export_opportunities

        content = export_opportunities(
            response.opportunities, response.rejected_ideas, bom=bom
        )
    else:
        from src.api.exporters import export_evidence_log

        content = export_evidence_log(response.evidence_log, bom=bom)

    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{type}.csv"'},
    )


@app.get("/report/summary", response_model=ReportResponse)
def report_summary(
    format: ReportFormat = Query(default="html"),
    run_id: str | None = Query(default=None, description="Run id; defaults to latest"),
) -> ReportResponse:
    """Return a Gmail-ready subject/body payload without sending any email."""
    try:
        run = services.get_run(run_id)
    except services.RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return services.build_report(run, format=format)


__all__ = ["app"]
