"""Phase 7 tests: shared services, FastAPI endpoints, exports and reports."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.analysis.analyst import OfflineAnalyst
from src.api import services
from src.api.app import app
from src.api.cli import main as cli_main
from src.api.exporters import (
    export_evidence_log,
    export_insights,
    export_opportunities,
)
from src.api.report import build_report
from src.api.schemas import AnalyzeResponse, EvalResponse, IngestResponse
from src.config import Settings
from src.ingestion.indexer import IndexReport
from src.ingestion.models import ChunkRecord, IngestionReport
from src.rag.sqlite_meta import SQLiteMetaStore
from src.rag.stratified import RetrievalResult

TEXT_ONE = "The team sent a confirmation after the booking was complete."
TEXT_TWO = "I would not book again because the technician never arrived."


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        corpus_dir=tmp_path / "docs",
        vector_dir=tmp_path / "chroma",
        meta_db=tmp_path / "metadata.sqlite",
        bm25_index=tmp_path / "bm25.pkl",
        top_k=5,
    )


def _chunk(doc_id: str, text: str, rating: float = 5.0) -> ChunkRecord:
    return ChunkRecord(
        doc_id=doc_id,
        chunk_id=f"{doc_id}:0",
        text=text,
        source_platform="play_store",
        city="Bengaluru",
        service_category="plumbing",
        source_url=f"https://example.com/{doc_id}",
        rating=rating,
    )


class FakeRetriever:
    def __init__(self, chunks: list[ChunkRecord]) -> None:
        self.chunks = chunks

    def retrieve(
        self, query: str, filters: dict[str, Any], top_k: int
    ) -> RetrievalResult:
        del query, filters
        selected = self.chunks[:top_k]
        return RetrievalResult(
            chunks=selected,
            scores={chunk.chunk_id: 1.0 for chunk in selected},
            strata_counts={"app_map_reviews": len(selected)},
            platform_distribution={"play_store": len(selected)},
            platform_shares={"play_store": 1.0},
            evidence_distribution={"counts": {"play_store": len(selected)}},
            gaps=[],
            raw_top_k=[chunk.chunk_id for chunk in selected],
            raw_platform_distribution={"play_store": len(selected)},
        )


def _ingest_response() -> IngestResponse:
    return IngestResponse(
        files_seen=1,
        files_by_family={"play": 1},
        records_indexed=2,
        records_skipped=0,
        chunks_indexed=2,
        quote_less_count=0,
        enrichment_counts={},
        chunks_by_platform={"play_store": 2},
        coverage_gaps=[],
        errors=[],
        indexed=2,
        embedding_dim=4,
        vector_count=2,
        metadata_count=2,
        bm25_documents=2,
        store_paths={},
    )


@pytest.fixture()
def run(tmp_path: Path) -> AnalyzeResponse:
    services.clear_runs()
    settings = _settings(tmp_path)
    chunks = [
        _chunk("api-1", TEXT_ONE),
        _chunk("api-2", TEXT_TWO, rating=1.0),
    ]
    SQLiteMetaStore(settings.meta_db).upsert(chunks)
    return services.analyze(
        question_id="q1",
        filters={"city": "Bengaluru"},
        top_k=2,
        include_opportunities=True,
        dry_run=True,
        candidate_ideas=["offer a discount"],
        settings=settings,
        retriever=FakeRetriever(chunks),
        analyst=OfflineAnalyst(),
    )


def test_analyze_registers_run_and_keeps_full_citation_linkage(
    run: AnalyzeResponse,
) -> None:
    assert run.run_id.startswith("run-")
    assert run.analyst_error is None
    assert run.evidence_log_error is None
    assert run.insights[0].status == "answered"
    assert run.evidence_log
    assert run.opportunities
    assert all(item.target_segment for item in run.opportunities)
    assert all(item.segment_justification for item in run.opportunities)

    required = {
        "doc_id",
        "chunk_id",
        "source_platform",
        "city",
        "service_category",
        "source_url",
        "quote",
    }
    for citation in run.evidence_log[0].citation.model_dump():
        assert citation in required or citation in {
            "author",
            "rating",
            "churn_signal",
            "unmet_need",
            "post_service_expectation",
            "offline_alternative_mentioned",
        }

    assert run.retrieval is not None
    assert run.retrieval.raw_one_star == 1
    assert run.retrieval.stratified_one_star == 1
    assert any("discount" in idea.idea for idea in run.rejected_ideas)
    assert services.get_run(run.run_id).response.run_id == run.run_id


def test_csv_exports_include_verbatim_quotes_and_rejections(
    run: AnalyzeResponse,
) -> None:
    insights_text = export_insights(run.insights).decode("utf-8")
    assert insights_text.startswith(
        "finding_title,status,observation_status,statement,doc_id,chunk_id,"
        "source_platform,city,service_category,source_url"
    )
    assert "verbatim_quote" in insights_text
    assert TEXT_ONE in insights_text
    assert TEXT_TWO in insights_text
    assert "question_id" not in insights_text
    assert not any(f"q{number}" in insights_text for number in range(1, 9))

    opportunities_text = export_opportunities(
        run.opportunities, run.rejected_ideas
    ).decode("utf-8")
    assert "rejected_idea" in opportunities_text
    assert "offer a discount" in opportunities_text
    rows = list(csv.reader(io.StringIO(opportunities_text)))
    widths = {len(row) for row in rows}
    assert len(widths) == 1
    assert widths.pop() == len(rows[0])
    assert "target_segment" in rows[0]

    evidence_text = export_evidence_log(run.evidence_log).decode("utf-8")
    assert "finding,claim_id,theme_id,score_id,doc_id" in evidence_text
    assert TEXT_ONE in evidence_text


def test_report_payload_is_gmail_ready_without_sending_email(
    run: AnalyzeResponse,
) -> None:
    markdown = build_report(run, format="markdown")
    assert markdown.subject.startswith("Urban Company discovery report")
    assert markdown.content_type == "text/markdown; charset=utf-8"
    assert "<table" not in markdown.body
    assert "Evidence distribution" in markdown.body
    assert "| Finding |" in markdown.body
    assert "| Question |" not in markdown.body
    assert "Verbatim evidence" in markdown.body
    assert "Findings" in markdown.body
    assert "Source:" in markdown.body
    assert TEXT_ONE[:20] in markdown.body
    assert "https://example.com/api-1" in markdown.body
    assert "by_question" not in markdown.evidence_distribution
    assert "by_finding" in markdown.evidence_distribution
    assert not any(f"q{number}" in markdown.body for number in range(1, 9))

    html = build_report(run, format="html")
    assert html.content_type.startswith("text/html")
    assert "<table" in html.body
    assert "Findings" in html.body
    assert "https://example.com/api-1" in html.body
    assert not any(f"q{number}" in html.body for number in range(1, 9))


def test_fastapi_endpoints(run: AnalyzeResponse, monkeypatch: Any) -> None:
    ingest_response = _ingest_response()
    monkeypatch.setattr(
        services, "ingest_corpus", lambda **_: ingest_response
    )

    def fake_analyze(payload: Any, **kwargs: Any) -> AnalyzeResponse:
        del payload, kwargs
        services.register_response(run)
        return run

    monkeypatch.setattr(services, "analyze_from_request", fake_analyze)

    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}

        ingested = client.post("/ingest", json={"corpus_dir": "docs"})
        assert ingested.status_code == 200
        assert ingested.json()["indexed"] == 2

        analyzed = client.post("/analyze", json={"dry_run": True})
        assert analyzed.status_code == 200
        assert analyzed.json()["run_id"] == run.run_id

        no_body = client.post("/analyze")
        assert no_body.status_code == 200

        insights = client.get("/export/csv", params={"type": "insights"})
        assert insights.status_code == 200
        assert 'filename="insights.csv"' in insights.headers["content-disposition"]
        assert TEXT_ONE in insights.text

        opportunities = client.get("/export/csv", params={"type": "opportunities"})
        assert opportunities.status_code == 200
        assert "offer a discount" in opportunities.text
        assert "target_segment" in opportunities.text

        evidence = client.get("/export/csv", params={"type": "evidence_log"})
        assert evidence.status_code == 200
        assert "doc_id" in evidence.text

        excel_csv = client.get(
            "/export/csv", params={"type": "insights", "bom": True}
        )
        assert excel_csv.status_code == 200
        assert excel_csv.content.startswith(b"\xef\xbb\xbf")

        missing = client.get(
            "/export/csv",
            params={"type": "insights", "run_id": "run-does-not-exist"},
        )
        assert missing.status_code == 404

        markdown = client.get(
            "/report/summary", params={"format": "markdown"}
        )
        assert markdown.status_code == 200
        assert "Verbatim evidence" in markdown.json()["body"]
        body = markdown.json()["body"]
        assert "Findings" in body
        assert "Source:" in body

        html_report = client.get("/report/summary", params={"format": "html"})
        assert html_report.status_code == 200
        assert "text/html" in html_report.json()["content_type"]


def test_ingest_upload_endpoint_reads_uploaded_files(
    monkeypatch: Any,
) -> None:
    captured: dict[str, Any] = {}
    response = _ingest_response()

    def fake_uploads(
        *, uploads: list[tuple[str, bytes]], source_hint: str | None = None
    ) -> IngestResponse:
        captured["uploads"] = uploads
        captured["source_hint"] = source_hint
        return response

    monkeypatch.setattr(services, "ingest_uploads", fake_uploads)
    with TestClient(app) as client:
        result = client.post(
            "/ingest",
            files=[("files", ("reviews.csv", b"col\nvalue\n"))],
            data={"source_hint": "play"},
        )
    assert result.status_code == 200
    assert captured["uploads"] == [("reviews.csv", b"col\nvalue\n")]
    assert captured["source_hint"] == "play"


def test_ingest_uploads_writes_temp_corpus(
    tmp_path: Path, monkeypatch: Any
) -> None:
    settings = _settings(tmp_path)
    captured: dict[str, Any] = {}

    def fake_ingest_corpus(
        *, corpus_dir: str | Path, source_hint: str | None = None, settings: Any = None
    ) -> IngestResponse:
        del source_hint, settings
        directory = Path(corpus_dir)
        captured["names"] = sorted(path.name for path in directory.glob("*"))
        captured["content"] = (directory / "play_reviews.csv").read_bytes()
        return _ingest_response()

    monkeypatch.setattr(services, "ingest_corpus", fake_ingest_corpus)
    services.ingest_uploads(
        uploads=[("reviews.csv", b"col\nvalue\n")],
        source_hint="play",
        settings=settings,
    )
    assert captured["names"] == ["play_reviews.csv"]
    assert captured["content"] == b"col\nvalue\n"


def test_service_ingest_maps_reports_to_response(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setattr(
        services,
        "load_corpus",
        lambda config: ([], IngestionReport(files_seen=["a.csv"], records_indexed=1)),
    )
    monkeypatch.setattr(
        services,
        "index_chunks",
        lambda chunks, config: IndexReport(
            chunks_upserted=1,
            embedding_dim=4,
            vector_count=1,
            metadata_count=1,
            bm25_documents=1,
            store_paths={"vector": "v", "metadata": "m", "bm25": "b"},
        ),
    )
    response = services.ingest_corpus(corpus_dir=str(tmp_path))
    assert response.files_seen == 1
    assert response.indexed == 1
    assert response.store_paths["metadata"] == "m"


def test_cli_export_report_and_eval_commands(
    run: AnalyzeResponse, tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    csv_path = tmp_path / "insights.csv"
    assert cli_main(
        ["export", "--type", "insights", "--output", str(csv_path)]
    ) == 0
    rows = list(csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8"))))
    assert rows and rows[0]["doc_id"]

    report_path = tmp_path / "summary.md"
    assert cli_main(
        ["report", "--format", "markdown", "--output", str(report_path)]
    ) == 0
    assert "Subject: Urban Company discovery report" in capsys.readouterr().out
    assert "Verbatim evidence" in report_path.read_text(encoding="utf-8")

    input_path = tmp_path / "run.json"
    input_path.write_text(run.model_dump_json(), encoding="utf-8")
    output_path = tmp_path / "evidence.csv"
    assert cli_main(
        [
            "export",
            "--type",
            "evidence_log",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    ) == 0
    assert "source_url" in output_path.read_text(encoding="utf-8")

    monkeypatch.setattr(
        "src.api.cli.services.run_evaluation",
        lambda **_: EvalResponse(
            passed=True,
            report={
                "gates": {"groundedness": True, "constraint": True},
                "groundedness": {
                    "claims": 3,
                    "fabricated_quotes": 0,
                    "ungrounded_claims": 0,
                },
                "retrieval": {"mean_recall": 1.0},
            },
            report_path="eval/report.json",
        ),
    )
    assert cli_main(["eval"]) == 0
    output = capsys.readouterr().out
    assert "groundedness=PASS" in output
    assert "Evaluation: PASS" in output





