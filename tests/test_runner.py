"""Phase 4 tests: grounded workflows, gap flags and 1:1 evidence log."""

from __future__ import annotations

from typing import Any, Sequence

import pytest

from src.analysis.analyst import AnalystDraft, DraftClaim, OfflineAnalyst
from src.analysis.evidence_log import EvidenceLedgerError, EvidenceLog
from src.analysis.models import Insight
from src.analysis.questions import QUESTION_SPECS, finding_title
from src.analysis.runner import DiscoveryRunner
from src.api.cli import main as cli_main
from src.config import PROJECT_ROOT, Settings
from src.ingestion.indexer import index_chunks
from src.ingestion.models import BehavioralSignals, ChunkRecord
from src.rag.hybrid import build_hybrid_retriever
from src.rag.stratified import StratifiedRetriever


class FakeAnalyst:
    """Returns queued drafts to exercise validation and retry behaviour."""

    def __init__(self, drafts: Sequence[AnalystDraft]) -> None:
        self.drafts = list(drafts)
        self.calls = 0

    def analyze(
        self,
        *,
        spec: Any,
        evidence: Sequence[ChunkRecord],
        scores: dict[str, float],
        gaps: Sequence[str],
        filters: dict[str, Any],
        prompt: str,
        strict: bool = False,
    ) -> AnalystDraft:
        index = min(self.calls, len(self.drafts) - 1)
        self.calls += 1
        return self.drafts[index]


def _chunk(
    doc_id: str,
    platform: str,
    city: str,
    category: str,
    text: str,
    *,
    rating: float | None = None,
    signals: BehavioralSignals | None = None,
    customer: bool = True,
) -> ChunkRecord:
    return ChunkRecord(
        doc_id=doc_id,
        chunk_id=f"{doc_id}:0",
        text=text,
        source_platform=platform,
        city=city,
        service_category=category,
        rating=rating,
        behavioral_signals=signals or BehavioralSignals(),
        has_verbatim_text=customer,
        file_family="unit",
        source_file="unit.csv",
        source_ref=f"unit:{doc_id}",
        source_url=f"https://example.com/{doc_id}",
        author="Tester",
    )


@pytest.fixture
def sample_chunks() -> list[ChunkRecord]:
    return [
        _chunk(
            "a1",
            "play_store",
            "Bengaluru",
            "plumbing",
            "After the booking was complete the team sent a confirmation and followed up.",
            rating=5,
            signals=BehavioralSignals(post_service_expectation=True),
        ),
        _chunk(
            "a2",
            "google_maps",
            "Mumbai",
            "ac_service_repair",
            "The technician arrived on time but I had to call twice for an update.",
            rating=4,
        ),
        _chunk(
            "a3",
            "play_store",
            "Chennai",
            "deep_cleaning",
            "Worst service ever, never again. I will not rebook.",
            rating=1,
            signals=BehavioralSignals(churn_signal=True),
        ),
        _chunk(
            "a4",
            "app_store",
            "Hyderabad",
            "electrical",
            "I wish the app showed the exact arrival window; I needed the service urgently.",
            rating=3,
            signals=BehavioralSignals(unmet_need=True),
        ),
        _chunk(
            "c1",
            "reddit",
            "Bengaluru",
            "other",
            "I asked neighbours in a WhatsApp group and found a local technician outside the app.",
            signals=BehavioralSignals(offline_alternative_mentioned=True),
        ),
        _chunk(
            "c2",
            "reddit",
            "Delhi",
            "plumbing",
            "Family recommended a plumber when the leak started, so I used them instead.",
            signals=BehavioralSignals(offline_alternative_mentioned=True),
        ),
        _chunk(
            "c3",
            "reddit",
            "Mumbai",
            "other",
            "I came back to the app because the first experience was good.",
            signals=BehavioralSignals(repeat_user_signal=True),
        ),
        _chunk(
            "m1",
            "ir_filing",
            "Pan-India",
            "other",
            "Repeat customers contributed to net transaction value in the shareholder letter.",
            customer=False,
        ),
    ]


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        corpus_dir=PROJECT_ROOT / "docs",
        vector_dir=tmp_path / "chroma",
        meta_db=tmp_path / "metadata.sqlite",
        bm25_index=tmp_path / "bm25.pkl",
        embedding_dim=64,
    )


@pytest.fixture
def retriever(settings, sample_chunks) -> StratifiedRetriever:
    index_chunks(sample_chunks, settings)
    return StratifiedRetriever(build_hybrid_retriever(settings), settings, min_quota=1)


@pytest.fixture
def runner(retriever, settings) -> DiscoveryRunner:
    return DiscoveryRunner(
        retriever=retriever,
        analyst=OfflineAnalyst(max_claims=3),
        settings=settings,
        min_claims=2,
    )


def test_all_eight_workflows_produce_grounded_insights(
    runner, sample_chunks
) -> None:
    texts = {chunk.chunk_id: chunk.text for chunk in sample_chunks}
    insights = runner.run_all(top_k=8)

    assert len(insights) == len(QUESTION_SPECS) == 8
    assert [insight.question_id for insight in insights] == list(QUESTION_SPECS)
    for insight in insights:
        assert insight.status == "answered"
        assert insight.question
        assert finding_title(insight.question_id) in insight.answer
        assert insight.question not in insight.answer
        assert len(insight.claims) >= 2
        assert insight.evidence_distribution["counts"]
        assert "strata" in insight.evidence_distribution
        assert insight.observability_gaps
        assert len(insight.citations) == sum(
            len(claim.citations) for claim in insight.claims
        )
        for claim in insight.claims:
            assert claim.observation_status in {"observed", "inferred"}
            for citation in claim.citations:
                assert citation.doc_id
                assert citation.source_platform != "ir_filing"
                assert citation.city
                assert citation.service_category
                assert citation.quote == texts[citation.chunk_id]


def test_uncited_and_fabricated_claims_are_rejected(retriever, settings, sample_chunks) -> None:
    uncited = AnalystDraft(
        answer="uncited",
        claims=[DraftClaim(statement="A claim without a citation.")],
    )
    fabricated = AnalystDraft(
        answer="fabricated",
        claims=[
            DraftClaim(
                statement="A claim with a made-up quote.",
                chunk_ids=["a1:0"],
                quote="this text is not in the supplied chunk",
            )
        ],
    )
    valid = AnalystDraft(
        answer="valid",
        claims=[
            DraftClaim(
                statement="A cited claim.",
                chunk_ids=["a1:0"],
                quote=sample_chunks[0].text,
            )
        ],
    )
    fake = FakeAnalyst([uncited, fabricated, valid])

    rejected = DiscoveryRunner(
        retriever=retriever,
        analyst=fake,
        settings=settings,
        min_claims=1,
        max_attempts=2,
    ).run_question("q1", top_k=8)
    assert rejected.status == "insufficient_evidence"
    assert not rejected.claims
    assert "no citation" in rejected.rejected_answers[0]
    assert "not verbatim" in rejected.rejected_answers[1]

    accepted = DiscoveryRunner(
        retriever=retriever,
        analyst=FakeAnalyst([uncited, fabricated, valid]),
        settings=settings,
        min_claims=1,
        max_attempts=3,
    ).run_question("q1", top_k=8)
    assert accepted.status == "answered"
    assert len(accepted.claims) == 1
    assert accepted.claims[0].citations[0].doc_id == "a1"


def test_silent_churner_statement_is_flagged_inferred(
    retriever, settings, sample_chunks
) -> None:
    draft = AnalystDraft(
        answer="silent churn claim",
        claims=[
            DraftClaim(
                statement="Silent churners likely leave no trace, so this churn is inferred.",
                chunk_ids=["a1:0"],
                quote=sample_chunks[0].text,
                observation_status="observed",
            )
        ],
    )
    insight = DiscoveryRunner(
        retriever=retriever,
        analyst=FakeAnalyst([draft]),
        settings=settings,
        min_claims=1,
        max_attempts=1,
    ).run_question("q6", top_k=8)

    assert insight.status == "answered"
    assert insight.claims[0].observation_status == "inferred"
    assert any("flagged inferred" in gap for gap in insight.observability_gaps)


def test_evidence_log_is_one_to_one(runner) -> None:
    insights: list[Insight] = runner.run_all(top_k=8)
    evidence_log = EvidenceLog()
    entries = evidence_log.log_insights(insights, run_id="test")
    expected = sum(len(insight.citations) for insight in insights)

    assert len(entries) == expected
    assert len(evidence_log.entries) == expected
    evidence_log.validate(insights, run_id="test")
    assert evidence_log.to_rows()[0]["doc_id"] == entries[0].citation.doc_id

    evidence_log.entries.append(entries[0].model_copy(deep=True))
    with pytest.raises(EvidenceLedgerError, match="duplicate|1:1|expected"):
        evidence_log.validate(insights, run_id="test")


def test_unavailable_filters_are_gaps_and_unknown_filters_rejected(runner) -> None:
    insight = runner.run_question(
        "q5", {"city": "Bengaluru", "household_type": "family"}, top_k=8
    )
    assert insight.status == "answered"
    assert insight.segment_filters["household_type"] == "family"
    assert any(
        "household_type" in gap and "not applied" in gap
        for gap in insight.observability_gaps
    )
    assert "household_type" in insight.evidence_distribution["unavailable_filters"]

    with pytest.raises(ValueError, match="not allowed"):
        runner.run_question("q1", {"favourite_colour": "blue"}, top_k=8)


def test_no_customer_evidence_returns_insufficient_evidence(runner) -> None:
    insight = runner.run_question("q1", {"city": "Nowhere"}, top_k=5)
    assert insight.status == "insufficient_evidence"
    assert insight.claims == []
    assert insight.citations == []
    assert any("insufficient_evidence" in gap for gap in insight.observability_gaps)
    assert insight.rejected_answers


def test_cli_analyze_dry_run_reports_insights(
    monkeypatch, runner, retriever, settings, capsys
) -> None:
    monkeypatch.setattr("src.api.cli.get_settings", lambda: settings)
    monkeypatch.setattr("src.api.cli.build_stratified_retriever", lambda _: retriever)

    exit_code = cli_main(["analyze", "--dry-run", "--question", "q5", "--top-k", "8"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "q5: answered" in captured.out
    assert "Evidence log entries:" in captured.out
    assert "offline dry run" in captured.out
