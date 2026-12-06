"""Tests for the Streamlit UI service layer and formatting helpers."""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any

from src.analysis.analyst import OfflineAnalyst
from src.analysis.models import (
    Claim,
    Citation,
    EvidenceEntry,
    Insight,
    Opportunity,
    RankingResult,
    RejectedIdea,
)
from src.config import Settings
from src.ingestion.models import ChunkRecord
from src.rag.sqlite_meta import SQLiteMetaStore
from src.rag.stratified import RetrievalResult
from src.ui.formatting import markdown_table
from src.ui.services import (
    DiscoveryRun,
    RetrievalSummary,
    clean_evidence_id,
    corpus_count,
    corpus_csv,
    corpus_distribution,
    corpus_rows,
    evidence_log_csv,
    filter_options,
    insights_csv,
    opportunities_csv,
    rejected_ideas_csv,
    report_bundle_zip,
    report_html,
    report_markdown,
    report_request_payload,
    run_discovery,
    run_json,
    send_report_via_n8n,
    store_status,
)

TEXT_ONE = "The team sent a confirmation after the booking was complete."
TEXT_TWO = "I would not book again because the technician never arrived."


def _settings(tmp_path: Any) -> Settings:
    return Settings(
        _env_file=None,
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


def _citation(chunk: ChunkRecord) -> Citation:
    return Citation(
        doc_id=chunk.doc_id,
        chunk_id=chunk.chunk_id,
        source_platform=chunk.source_platform,
        city=chunk.city,
        service_category=chunk.service_category,
        source_url=chunk.source_url,
        author=chunk.author,
        quote=chunk.text,
        rating=chunk.rating,
    )


def test_store_status_and_filter_options(tmp_path: Any) -> None:
    settings = _settings(tmp_path)
    assert store_status(settings)["ready"] is False

    chunk = _chunk("ui-1", TEXT_ONE)
    SQLiteMetaStore(settings.meta_db).upsert([chunk])
    settings.vector_dir.mkdir(parents=True)
    settings.bm25_index.write_text("index", encoding="utf-8")

    status = store_status(settings)
    assert status["ready"] is True
    assert status["metadata_count"] == 1

    options = filter_options(settings)
    assert options["city"] == ["Bengaluru"]
    assert options["service_category"] == ["plumbing"]
    assert options["platform"] == ["play_store"]


def test_csv_exports_include_verbatim_quotes_and_rejection_reasons(tmp_path: Any) -> None:
    chunk = _chunk("ui-1", TEXT_ONE)
    citation = _citation(chunk)
    insight = Insight(
        question_id="q1",
        question="What do customers expect once a booking is complete?",
        answer="Grounded answer.",
        claims=[Claim(statement="A grounded claim.", citations=[citation])],
        citations=[citation],
    )
    ranking = RankingResult(
        opportunities=[
            Opportunity(
                opportunity_id="opp-1",
                theme_id="theme-1",
                title="Post-booking clarity",
                hypothesis="Improve confirmation clarity.",
                target_segment="plumbing customers in Bengaluru",
                segment_justification="6 of 6 cited chunks are plumbing in Bengaluru.",
                segment_evidence={"citation_count": 6},
                rationale="Grounded rationale.",
                frequency=1,
                share=0.5,
                severity=0.6,
                alignment=0.8,
                rank=1,
                citations=[citation],
            )
        ],
        rejected_ideas=[
            RejectedIdea(
                idea_id="candidate-1",
                idea="offer a discount",
                reasons=["prohibited: discount"],
            )
        ],
    )

    insights_text = insights_csv([insight])
    assert "ui-1" in insights_text
    assert "finding_title" in insights_text
    assert "Customers expect a clear, pressure-free close to service" in insights_text
    assert "What do customers expect once a booking is complete?" not in insights_text
    assert TEXT_ONE in insights_text
    assert "A grounded claim." in insights_text

    opportunities_text = opportunities_csv(ranking)
    assert "Post-booking clarity" in opportunities_text
    assert "0.800" in opportunities_text

    rejected_text = rejected_ideas_csv(ranking)
    assert "offer a discount" in rejected_text
    assert "prohibited: discount" in rejected_text

    evidence_text = evidence_log_csv(
        [
            EvidenceEntry(
                insight_id="streamlit:q1",
                claim_id="streamlit:q1:c1",
                citation=citation,
            )
        ]
    )
    assert TEXT_ONE in evidence_text
    assert "streamlit:" not in evidence_text
    assert "finding,claim_id" in evidence_text
    assert "Customers expect a clear, pressure-free close to service" in evidence_text
    assert ",c1," in evidence_text
    assert "q1" not in evidence_text
    assert clean_evidence_id("streamlit:q1:c1") == "c1"


def test_markdown_table_handles_empty_and_pipe_values() -> None:
    table = markdown_table(
        ("a", "b"),
        [("x|y", "line1\nline2")],
    )
    assert "x\\|y" in table
    assert "line1 line2" in table

    empty = markdown_table(("a", "b"), [])
    assert "| _ | _ |" in empty


def test_run_discovery_uses_injected_services_without_candidate_ideas(
    tmp_path: Any, monkeypatch: Any
) -> None:
    settings = _settings(tmp_path)
    chunks = [
        _chunk("ui-1", TEXT_ONE),
        _chunk("ui-2", TEXT_TWO, rating=1.0),
    ]
    by_id = {chunk.chunk_id: chunk for chunk in chunks}

    class FakeMetaStore:
        def all_ids(self) -> list[str]:
            return list(by_id)

        def get(self, chunk_id: str) -> ChunkRecord | None:
            return by_id.get(chunk_id)

        def count(self) -> int:
            return len(by_id)

    class FakeRetriever:
        def retrieve(self, query: str, filters: dict[str, Any], top_k: int) -> RetrievalResult:
            del query, filters
            selected = chunks[:top_k]
            scores = {chunk.chunk_id: 1.0 for chunk in selected}
            return RetrievalResult(
                chunks=selected,
                scores=scores,
                strata_counts={"app_map_reviews": len(selected)},
                platform_distribution={"play_store": len(selected)},
                platform_shares={"play_store": 1.0},
                evidence_distribution={"counts": {"play_store": len(selected)}},
                gaps=[],
                raw_top_k=[chunk.chunk_id for chunk in selected],
                raw_platform_distribution={"play_store": len(selected)},
            )

    monkeypatch.setattr(
        "src.ui.services.build_stratified_retriever", lambda _: FakeRetriever()
    )
    monkeypatch.setattr(
        "src.ui.services.build_analyst", lambda *_, **__: OfflineAnalyst()
    )
    monkeypatch.setattr(
        "src.ui.services.SQLiteMetaStore", lambda _: FakeMetaStore()
    )

    result = run_discovery(
        question_id="q1",
        filters={"city": "Bengaluru"},
        top_k=2,
        include_opportunities=True,
        dry_run=True,
        settings=settings,
    )

    assert result.provider_mode == "offline deterministic"
    assert result.analyst_error is None
    assert result.evidence_log_error is None
    assert result.insights[0].status == "answered"
    assert len(result.evidence_entries) >= 2
    assert result.retrieval.raw_one_star == 1
    assert result.retrieval.stratified_one_star == 1
    assert result.ranking is not None
    assert not any(
        "offer a discount" in idea.idea for idea in result.ranking.rejected_ideas
    )


def test_corpus_browser_filters_counts_and_csv(tmp_path: Any) -> None:
    settings = _settings(tmp_path)
    SQLiteMetaStore(settings.meta_db).upsert(
        [_chunk("ui-1", TEXT_ONE), _chunk("ui-2", TEXT_TWO, rating=1.0)]
    )

    rows = corpus_rows(
        settings=settings,
        platform="play_store",
        city="Bengaluru",
        service_category="plumbing",
        limit=10,
    )
    assert {row["doc_id"] for row in rows} == {"ui-1", "ui-2"}
    assert rows[0]["text"] in (TEXT_ONE, TEXT_TWO)
    assert corpus_count(settings=settings, rating="1") == 1
    assert corpus_count(settings=settings, search="confirmation") == 1
    assert corpus_distribution("source_platform", settings=settings) == {"play_store": 2}

    exported = corpus_csv(settings=settings, rating="5")
    assert "ui-1" in exported
    assert TEXT_ONE in exported
    assert "ui-2" not in exported


def test_report_builders_and_n8n_request(
    tmp_path: Any, monkeypatch: Any
) -> None:
    chunk = _chunk("ui-1", TEXT_ONE)
    citation = _citation(chunk)
    insight = Insight(
        question_id="q1",
        question="What do customers expect once a booking is complete?",
        answer="Grounded answer.",
        claims=[Claim(statement="A grounded claim.", citations=[citation])],
        citations=[citation],
    )
    ranking = RankingResult(
        opportunities=[
            Opportunity(
                opportunity_id="opp-1",
                theme_id="theme-1",
                title="Post-booking clarity",
                hypothesis="Improve confirmation clarity.",
                target_segment="plumbing customers in Bengaluru",
                segment_justification="6 of 6 cited chunks are plumbing in Bengaluru.",
                segment_evidence={"citation_count": 6},
                rationale="Grounded rationale.",
                frequency=1,
                share=0.5,
                severity=0.6,
                alignment=0.8,
                rank=1,
                citations=[citation],
            )
        ]
    )
    result = DiscoveryRun(
        insights=[insight],
        ranking=ranking,
        retrieval=RetrievalSummary(
            question_id="q1",
            top_k=5,
            strata={},
            platforms={},
            raw_platforms={},
            gaps=[],
            stratified_one_star=0,
            raw_one_star=0,
            stratified_count=1,
            raw_count=1,
        ),
        evidence_entries=[
            EvidenceEntry(
                insight_id="streamlit:q1",
                claim_id="streamlit:q1:c1",
                citation=citation,
                theme_id="theme-1",
                score_id="score-1",
            )
        ],
        provider_mode="offline deterministic",
        analyst_error=None,
        evidence_log_error=None,
    )

    html = report_html(result)
    markdown = report_markdown(result)
    assert "<table" in html
    assert "# Urban Company" in markdown
    assert TEXT_ONE in html and TEXT_ONE in markdown
    assert "Grounded answer." in html and "Grounded answer." in markdown
    assert "A grounded claim." in html and "A grounded claim." in markdown
    assert "https://example.com/ui-1" in html
    assert "https://example.com/ui-1" in markdown
    assert "Source:" in html
    assert not any(f"q{number}" in html for number in range(1, 9))
    assert not any(f"q{number}" in markdown for number in range(1, 9))

    bundle = report_bundle_zip(result)
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        names = set(archive.namelist())
        assert names == {
            "discovery_report.html",
            "discovery_report.md",
            "insights.csv",
            "evidence_log.csv",
            "discovery_run.json",
        }
        assert "opportunities.csv" not in names
        assert "rejected_ideas.csv" not in names

    exported_json = json.loads(run_json(result))
    assert "ranking" not in exported_json
    assert "opportunities" not in exported_json
    assert "rejected_ideas" not in exported_json
    assert "question_id" not in exported_json
    assert not any(f"q{number}" in json.dumps(exported_json) for number in range(1, 9))

    payload = report_request_payload(
        recipient="reader@example.com",
        base_url="https://engine.example/",
        dry_run=True,
        top_k=5,
        filters={"city": "Bengaluru"},
    )
    assert payload["baseUrl"] == "https://engine.example"
    assert payload["filters"] == {"city": "Bengaluru"}

    captured: dict[str, Any] = {}

    class FakeResponse:
        status_code = 200
        text = "Workflow got started"

    class FakeClient:
        def __init__(self, timeout: float) -> None:
            captured["timeout"] = timeout

        def __enter__(self) -> "FakeClient":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def post(self, url: str, json: Any, headers: Any) -> FakeResponse:
            captured.update(url=url, json=json, headers=headers)
            return FakeResponse()

    monkeypatch.setattr("src.ui.services.httpx.Client", FakeClient)
    delivery = send_report_via_n8n(
        webhook_url="https://n8n.example/webhook/discovery-report",
        payload=payload,
        token="secret-token",
    )
    assert delivery.ok and delivery.status_code == 200
    assert "n8n" not in delivery.message.lower()
    assert captured["url"].endswith("/webhook/discovery-report")
    assert captured["json"] == payload
    assert captured["headers"]["X-Discovery-Token"] == "secret-token"
    invalid = send_report_via_n8n(webhook_url="not-a-url", payload=payload)
    assert invalid.ok is False
    assert "n8n" not in invalid.message.lower()
