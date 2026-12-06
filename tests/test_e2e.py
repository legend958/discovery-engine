"""Phase 8 acceptance: n8n workflow wiring and the local delivery chain.

The workflow JSON is validated without n8n installed, and the API chain that
feeds the Gmail node is exercised in-process with a small offline run. Live
Gmail delivery still requires n8n plus OAuth credentials and is not mocked
here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

from src.analysis.analyst import OfflineAnalyst
from src.api import services
from src.api.app import app
from src.api.cli import main as cli_main
from src.api.schemas import AnalyzeResponse
from src.config import PROJECT_ROOT, Settings
from src.ingestion.models import ChunkRecord
from src.rag.sqlite_meta import SQLiteMetaStore
from src.rag.stratified import RetrievalResult

WORKFLOW_PATH = PROJECT_ROOT / "n8n" / "discovery_report_workflow.json"
EXPORT_TYPES = ("insights", "opportunities", "evidence_log")
BINARY_PROPERTIES = {
    "Export Insights": "insights_csv",
    "Export Opportunities": "opportunities_csv",
    "Export Evidence Log": "evidence_log_csv",
}
CSV_MARKERS = {
    "insights": "verbatim_quote",
    "opportunities": "citation_count",
    "evidence_log": "verbatim_quote",
}


class _Retriever:
    """Deterministic retriever over the fixture chunks."""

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


@pytest.fixture()
def run(tmp_path: Path) -> Iterator[AnalyzeResponse]:
    services.clear_runs()
    settings = Settings(
        _env_file=None,
        corpus_dir=tmp_path / "docs",
        vector_dir=tmp_path / "chroma",
        meta_db=tmp_path / "metadata.sqlite",
        bm25_index=tmp_path / "bm25.pkl",
        top_k=3,
    )
    chunks = [
        ChunkRecord(
            doc_id=f"e2e-{index}",
            chunk_id=f"e2e-{index}:0",
            text=text,
            source_platform="play_store",
            city="Bengaluru",
            service_category="plumbing",
            source_url=f"https://example.com/e2e-{index}",
            rating=rating,
        )
        for index, (text, rating) in enumerate(
            (
                ("The team confirmed the booking right after payment.", 5.0),
                ("I will not rebook; the technician never arrived.", 1.0),
            )
        )
    ]
    SQLiteMetaStore(settings.meta_db).upsert(chunks)
    response = services.analyze(
        question_id="q1",
        top_k=2,
        include_opportunities=True,
        dry_run=True,
        candidate_ideas=["offer a discount"],
        settings=settings,
        retriever=_Retriever(chunks),
        analyst=OfflineAnalyst(),
    )
    yield response
    services.clear_runs()


def test_workflow_json_is_wired_for_import() -> None:
    workflow = json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))
    nodes = {node["name"]: node for node in workflow["nodes"]}
    required = {
        "Manual Trigger",
        "Report Request",
        "Workflow Config",
        "Analyze",
        *BINARY_PROPERTIES,
        "Report Summary",
        "Prepare Email",
        "Send Report",
    }
    assert required <= set(nodes)
    assert all(node.get("id") and node.get("type") and node.get("typeVersion") for node in nodes.values())
    assert len({node["id"] for node in workflow["nodes"]}) == len(workflow["nodes"])

    connections = workflow["connections"]
    for source, groups in connections.items():
        assert source in nodes
        for group in groups["main"]:
            for edge in group:
                assert edge["node"] in nodes
                assert edge["type"] == "main"

    webhook = nodes["Report Request"]
    assert webhook["type"] == "n8n-nodes-base.webhook"
    assert webhook["parameters"]["httpMethod"] == "POST"
    assert webhook["parameters"]["path"] == "discovery-report"
    assert webhook["parameters"]["responseMode"] == "onReceived"
    assert any(
        edge["node"] == "Workflow Config"
        for group in connections["Report Request"]["main"]
        for edge in group
    )

    analyze = nodes["Analyze"]["parameters"]
    assert analyze["method"] == "POST"
    assert analyze["sendBody"] is True
    assert "/analyze" in analyze["url"]
    for key in (
        "question_id",
        "filters",
        "include_opportunities",
        "dry_run",
        "top_k",
    ):
        assert key in analyze["jsonBody"]

    config = json.dumps(nodes["Workflow Config"]["parameters"])
    assert "$json.body" in config
    for name in (
        "baseUrl",
        "recipient",
        "dryRun",
        "topK",
        "questionId",
        "filters",
        "includeOpportunities",
    ):
        assert f'"{name}"' in config
    assert "you@example.com" in config
    assert "candidateIdeas" not in config
    assert "candidate_ideas" not in analyze["jsonBody"]

    for name, binary_property in BINARY_PROPERTIES.items():
        params = nodes[name]["parameters"]
        assert params["method"] == "GET"
        assert "/export/csv?type=" in params["url"]
        assert "run_id=" in params["url"]
        assert "$('Analyze')" in params["url"]
        response_options = params["options"]["response"]["response"]
        assert response_options["responseFormat"] == "file"
        assert response_options["outputPropertyName"] == binary_property

    report_url = nodes["Report Summary"]["parameters"]["url"]
    assert "/report/summary?format=html" in report_url
    assert "run_id=" in report_url

    code = nodes["Prepare Email"]["parameters"]["jsCode"]
    assert "isExecuted" in code and "return []" in code
    assert "bodyInput.subject" in code
    assert "bodyInput.html" in code
    assert "bodyInput.recipient" in code
    for name in (*BINARY_PROPERTIES, "Report Summary"):
        assert f"from('{name}')" in code
    for binary_property in BINARY_PROPERTIES.values():
        assert f".binary.{binary_property}" in code

    incoming: dict[str, int] = {}
    for source in (*BINARY_PROPERTIES, "Report Summary"):
        for group in connections[source]["main"]:
            for edge in group:
                if edge["node"] == "Prepare Email":
                    incoming[source] = edge["index"]
    assert incoming == dict.fromkeys(
        ("Export Insights", "Export Opportunities", "Export Evidence Log", "Report Summary"),
        0,
    )

    gmail = nodes["Send Report"]
    assert gmail["type"] == "n8n-nodes-base.gmail"
    assert gmail["parameters"]["emailType"] == "html"
    assert "$('Prepare Email')" in gmail["parameters"]["message"]
    attachments = gmail["parameters"]["options"]["attachmentsUi"]["attachmentsBinary"]
    assert set(attachments[0]["property"].split(",")) == set(BINARY_PROPERTIES.values())
    assert "credentials" not in gmail

    assert all("credentials" not in node for node in workflow["nodes"])
    raw = WORKFLOW_PATH.read_text(encoding="utf-8").lower()
    assert "api_key=" not in raw and "client_secret=" not in raw


def test_api_chain_produces_report_and_all_csvs(
    run: AnalyzeResponse, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_analyze(payload: Any, **kwargs: Any) -> AnalyzeResponse:
        del payload, kwargs
        services.register_response(run)
        return run

    monkeypatch.setattr(services, "analyze_from_request", fake_analyze)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        analyzed = client.post("/analyze", json={"question_id": "q1", "dry_run": True})
        assert analyzed.status_code == 200
        run_id = analyzed.json()["run_id"]
        assert run_id == run.run_id

        for export_type in EXPORT_TYPES:
            response = client.get(
                "/export/csv", params={"type": export_type, "run_id": run_id}
            )
            assert response.status_code == 200
            assert response.headers["content-disposition"] == (
                f'attachment; filename="{export_type}.csv"'
            )
            assert CSV_MARKERS[export_type] in response.text

        html = client.get(
            "/report/summary", params={"format": "html", "run_id": run_id}
        )
        assert html.status_code == 200
        payload = html.json()
        assert payload["run_id"] == run_id
        assert payload["content_type"].startswith("text/html")
        assert "<table" in payload["body"]
        assert "Urban Company discovery report" in payload["subject"]

        markdown = client.get(
            "/report/summary", params={"format": "markdown", "run_id": run_id}
        )
        assert markdown.status_code == 200
        assert "<table" not in markdown.json()["body"]


def test_cli_export_all_writes_three_csvs(
    run: AnalyzeResponse, tmp_path: Path
) -> None:
    run_file = tmp_path / "run.json"
    run_file.write_text(run.model_dump_json(), encoding="utf-8")
    output_dir = tmp_path / "exports"
    assert (
        cli_main(
            [
                "export",
                "--type",
                "all",
                "--input",
                str(run_file),
                "--output",
                str(output_dir),
                "--bom",
            ]
        )
        == 0
    )
    for export_type in EXPORT_TYPES:
        target = output_dir / f"{export_type}.csv"
        assert target.exists()
        content = target.read_bytes()
        assert content.startswith(b"\xef\xbb\xbf")
        assert CSV_MARKERS[export_type] in content.decode("utf-8-sig")
