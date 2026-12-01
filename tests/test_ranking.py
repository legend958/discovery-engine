"""Phase 5 tests: clustering, quantification, ranking and constraint gate."""

from __future__ import annotations

import pytest

from src.analysis.clusterer import ThemeClusterer
from src.analysis.constraints import check_constraint
from src.analysis.evidence_log import EvidenceLedgerError, EvidenceLog
from src.analysis.models import Citation, Insight
from src.analysis.quantifier import Quantifier
from src.analysis.ranker import build_opportunities
from src.api.cli import main as cli_main
from src.config import PROJECT_ROOT, Settings
from src.ingestion.indexer import index_chunks
from src.ingestion.models import ChunkRecord
from src.rag.hybrid import build_hybrid_retriever
from src.rag.stratified import StratifiedRetriever


def _citation(
    doc_id: str,
    text: str,
    *,
    city: str = "Bengaluru",
    category: str = "plumbing",
    platform: str = "play_store",
    rating: float | None = None,
    churn: bool = False,
    unmet: bool = False,
    post: bool = False,
    offline: bool = False,
) -> Citation:
    return Citation(
        doc_id=doc_id,
        chunk_id=f"{doc_id}:0",
        source_platform=platform,
        city=city,
        service_category=category,
        source_url=f"https://example.com/{doc_id}",
        author="Tester",
        quote=text,
        rating=rating,
        churn_signal=churn,
        unmet_need=unmet,
        post_service_expectation=post,
        offline_alternative_mentioned=offline,
    )


def _insight(
    question_id: str,
    statement: str,
    citation: Citation,
    *,
    observation_status: str = "observed",
    segment_filters: dict[str, str] | None = None,
) -> Insight:
    from src.analysis.models import Claim

    return Insight(
        question_id=question_id,
        question=f"Grounded question {question_id}",
        answer="grounded answer",
        segment_filters=dict(segment_filters or {}),
        claims=[
            Claim(
                statement=statement,
                citations=[citation],
                observation_status=observation_status,  # type: ignore[arg-type]
            )
        ],
        citations=[citation],
        observability_gaps=["youtube reviews are absent from the corpus"],
    )


@pytest.fixture
def insights() -> list[Insight]:
    return [
        _insight(
            "q1",
            "[play_store / Bengaluru / plumbing] After the booking was complete the team sent a confirmation.",
            _citation(
                "d1",
                "After the booking was complete the team sent a confirmation.",
                rating=5,
                post=True,
            ),
        ),
        _insight(
            "q2",
            "[reddit / Delhi / plumbing] I needed a plumber when the leak started.",
            _citation(
                "d2",
                "I needed a plumber when the leak started.",
                platform="reddit",
                city="Delhi",
            ),
        ),
        _insight(
            "q3",
            "[reddit / Bengaluru / other] I asked neighbours in a WhatsApp group and found a local technician outside the app.",
            _citation(
                "d3",
                "I asked neighbours in a WhatsApp group and found a local technician outside the app.",
                platform="reddit",
                category="other",
                offline=True,
            ),
        ),
        _insight(
            "q4",
            "[play_store / Chennai / other] I want to again repeat Pooja she did excellent work.",
            _citation(
                "d4",
                "I want to again repeat Pooja she did excellent work.",
                city="Chennai",
                category="other",
                rating=5,
            ),
        ),
        _insight(
            "q5",
            "[google_maps / Mumbai / ac_service_repair] Slots are not showing and the booking got rescheduled.",
            _citation(
                "d5",
                "Slots are not showing and the booking got rescheduled.",
                platform="google_maps",
                city="Mumbai",
                category="ac_service_repair",
                rating=1,
            ),
        ),
        _insight(
            "q6",
            "[reddit / Bengaluru / ac_service_repair] Repeated failures and poor diagnosis; the issue was not resolved.",
            _citation(
                "d6",
                "Repeated failures and poor diagnosis; the issue was not resolved.",
                platform="reddit",
                category="ac_service_repair",
                rating=2,
                churn=True,
            ),
        ),
        _insight(
            "q6",
            "[play_store / Bengaluru / other] I am loyal but a discount was offered to new users.",
            _citation(
                "d7",
                "I am loyal but a discount was offered to new users.",
                category="other",
                rating=4,
            ),
        ),
        _insight(
            "q8",
            "[app_store / Hyderabad / electrical] I wish the app showed the exact arrival window.",
            _citation(
                "d8",
                "I wish the app showed the exact arrival window.",
                platform="app_store",
                city="Hyderabad",
                category="electrical",
                rating=3,
                unmet=True,
            ),
        ),
        _insight(
            "q7",
            "InstaHelp warranty refund and redo were handled outside the core booking.",
            _citation(
                "d9",
                "InstaHelp warranty refund and redo were handled outside the core booking.",
                platform="reddit",
                category="other",
            ),
        ),
    ]


@pytest.fixture
def reviewed_chunks(insights: list[Insight]) -> list[ChunkRecord]:
    chunks = [
        ChunkRecord(
            doc_id=citation.doc_id,
            chunk_id=citation.chunk_id,
            text=citation.quote,
            source_platform=citation.source_platform,  # type: ignore[arg-type]
            city=citation.city,
            service_category=citation.service_category,  # type: ignore[arg-type]
            rating=citation.rating,
            source_url=citation.source_url,
            author=citation.author,
        )
        for insight in insights
        for citation in insight.citations
    ]
    for index in range(11):
        chunks.append(
            ChunkRecord(
                doc_id=f"filler-{index}",
                chunk_id=f"filler-{index}:0",
                text="Routine customer feedback about a completed service.",
                source_platform="play_store",
                city="Pune" if index % 2 else "Mumbai",
                service_category="deep_cleaning",
                source_url=f"https://example.com/filler-{index}",
            )
        )
    return chunks


def test_clustering_assigns_grounded_claims_to_distinct_themes(insights) -> None:
    result = ThemeClusterer().cluster(insights)

    assert len(result.themes) >= 5
    assert len({theme.theme_id for theme in result.themes}) == len(result.themes)
    for theme in result.themes:
        assert theme.citations
        assert theme.claims
        assert theme.source_question_ids
        assert theme.evidence_ids == sorted({c.chunk_id for c in theme.citations})
        assert "youtube reviews are absent" in " ".join(theme.observability_gaps)

    excluded = " ".join(text for text, _ in result.excluded_claims).lower()
    assert "instahelp" in excluded
    assert not any(
        "instahelp" in " ".join(c.quote for c in theme.citations).lower()
        for theme in result.themes
    )


def test_quantification_uses_documented_reviewed_records_denominator(
    insights, reviewed_chunks
) -> None:
    themes = ThemeClusterer().cluster(insights).themes
    metrics = Quantifier().quantify(themes, reviewed_chunks=reviewed_chunks)

    assert metrics
    for metric in metrics:
        assert metric.denominator == len(reviewed_chunks) == 20
        assert 1 <= metric.frequency <= metric.denominator
        assert metric.share == round(metric.frequency / metric.denominator, 4)
        assert 0.0 <= metric.severity <= 1.0
        assert "reviewed customer chunks" in metric.denominator_note
        assert all(0.0 <= value <= 1.0 for value in metric.city_shares.values())
        assert all(
            0.0 <= value <= 1.0
            for value in metric.service_category_shares.values()
        )


def test_ranker_rejects_prohibited_idea_and_logs_reason(
    insights, reviewed_chunks
) -> None:
    ranking = build_opportunities(
        insights,
        reviewed_chunks=reviewed_chunks,
        candidate_ideas=[
            "offer a discount",
            "increase partner pay",
            "launch a membership",
            "change pricing",
        ],
    )

    assert ranking.opportunities
    assert all(item.constraint_status == "allowed" for item in ranking.opportunities)
    for opportunity in ranking.opportunities:
        text = f"{opportunity.title} {opportunity.hypothesis}".lower()
        for forbidden in ("discount", "coupon", "membership", "pricing", "partner pay"):
            assert forbidden not in text

    rejected = {item.idea: item.reasons for item in ranking.rejected_ideas}
    assert "offer a discount" in rejected
    assert any("discount" in reason for reason in rejected["offer a discount"])
    assert any(
        "pay" in reason for reason in rejected["increase partner pay"]
    )
    assert any("membership" in reason for reason in rejected["launch a membership"])
    assert any("pricing" in reason for reason in rejected["change pricing"])

    evidence_log = EvidenceLog()
    evidence_log.log_insights(insights)
    evidence_log.log_rejections(ranking.rejected_ideas)
    assert any("offer a discount" in row["idea"] for row in evidence_log.rejection_rows())
    evidence_log.validate(insights, rejections=ranking.rejected_ideas)


def test_all_opportunities_are_grounded_and_ranked(insights, reviewed_chunks) -> None:
    ranking = build_opportunities(insights, reviewed_chunks=reviewed_chunks)
    opportunities = ranking.opportunities

    assert opportunities
    assert [item.rank for item in opportunities] == list(
        range(1, len(opportunities) + 1)
    )
    alignments = [item.alignment for item in opportunities]
    assert alignments == sorted(alignments, reverse=True)
    for opportunity in opportunities:
        assert opportunity.citations
        assert opportunity.frequency >= 1
        assert opportunity.share > 0
        assert 0.0 <= opportunity.severity <= 1.0
        assert 0.0 <= opportunity.alignment <= 1.0
        assert "reviewed records" in opportunity.rationale
        assert "verbatim customer quote" in opportunity.rationale
        assert "not a measured lift" in opportunity.rationale
        assert opportunity.target_segment
        assert opportunity.segment_justification
        assert opportunity.segment_evidence["citation_count"] >= 1
        assert all(citation.quote for citation in opportunity.citations)


def test_target_segment_is_justified_by_filters_and_citations(reviewed_chunks) -> None:
    insights = [
        _insight(
            "q1",
            "[play_store / Bengaluru / plumbing] After the booking was complete the team sent a confirmation.",
            _citation(
                "s1",
                "After the booking was complete the team sent a confirmation.",
                city="Bengaluru",
                category="plumbing",
                post=True,
            ),
            segment_filters={
                "city": "Bengaluru",
                "service_category": "plumbing",
                "household_type": "family",
                "acquisition_channel": "referral",
            },
        ),
        _insight(
            "q7",
            "[play_store / Bengaluru / plumbing] The status update came late after the booking.",
            _citation(
                "s2",
                "The status update came late after the booking.",
                city="Bengaluru",
                category="plumbing",
                rating=2.0,
            ),
            segment_filters={"city": "Bengaluru", "service_category": "plumbing"},
        ),
    ]

    ranking = build_opportunities(insights, reviewed_chunks=reviewed_chunks)
    opportunity = next(
        item
        for item in ranking.opportunities
        if item.theme_id == "post_booking_confirmation"
    )

    assert "plumbing" in opportunity.target_segment.lower()
    assert "Bengaluru" in opportunity.target_segment
    assert "household type=family" in opportunity.target_segment
    assert "acquisition channel=referral" in opportunity.target_segment
    assert "discovery filters" in opportunity.segment_justification
    assert "household_type=family" in opportunity.segment_justification
    assert "acquisition_channel=referral" in opportunity.segment_justification
    assert "2 of 2 cited chunks are from Bengaluru" in opportunity.segment_justification
    assert "2 of 2 cited chunks are plumbing" in opportunity.segment_justification
    assert "post-booking expectation" in opportunity.segment_justification
    assert (
        opportunity.segment_evidence["explicit_filters"]["service_category"]
        == "plumbing"
    )


def test_out_of_scope_categories_do_not_influence_ranking(
    insights, reviewed_chunks
) -> None:
    clean = build_opportunities(insights[:-1], reviewed_chunks=reviewed_chunks[:-1])
    with_scope = build_opportunities(insights, reviewed_chunks=reviewed_chunks)

    clean_rank = [
        (item.opportunity_id, item.alignment, item.frequency)
        for item in clean.opportunities
    ]
    with_scope_rank = [
        (item.opportunity_id, item.alignment, item.frequency)
        for item in with_scope.opportunities
    ]
    assert clean_rank == with_scope_rank
    assert any(
        any("out of scope" in reason for reason in item.reasons)
        for item in with_scope.rejected_ideas
    )


def test_evidence_log_links_themes_and_scores_1_to_1(
    insights, reviewed_chunks
) -> None:
    ranking = build_opportunities(
        insights,
        reviewed_chunks=reviewed_chunks,
        candidate_ideas=["offer a discount"],
    )
    evidence_log = EvidenceLog()
    evidence_log.log_insights(insights, run_id="test")
    evidence_log.log_themes(ranking.themes, insights, run_id="test")
    evidence_log.log_scores(ranking.opportunities, insights, run_id="test")
    evidence_log.log_rejections(ranking.rejected_ideas)

    evidence_log.validate(
        insights,
        ranking.themes,
        ranking.opportunities,
        ranking.rejected_ideas,
        run_id="test",
    )
    rows = evidence_log.to_rows()
    assert any(row["theme_id"] for row in rows)
    assert any(row["score_id"] for row in rows)
    assert all(row["doc_id"] and row["quote"] for row in rows)

    score_entry = next(entry for entry in evidence_log.entries if entry.score_id)
    evidence_log.entries.append(score_entry.model_copy(deep=True))
    with pytest.raises(EvidenceLedgerError, match="score evidence entries"):
        evidence_log.validate(
            insights,
            ranking.themes,
            ranking.opportunities,
            ranking.rejected_ideas,
            run_id="test",
        )


def test_constraint_gate_patterns() -> None:
    for text in (
        "offer a discount",
        "issue coupons to repeat customers",
        "start a membership program",
        "change pricing for repeat bookings",
        "increase service professional pay",
        "manage partner performance",
    ):
        assert check_constraint(text).status == "rejected"

    allowed = check_constraint(
        "Let customers request the same professional again for a core-category service."
    )
    assert allowed.status == "allowed"


def test_cli_analyze_can_emit_opportunities(
    monkeypatch, capsys, tmp_path, reviewed_chunks
) -> None:
    settings = Settings(
        _env_file=None,
        corpus_dir=PROJECT_ROOT / "docs",
        vector_dir=tmp_path / "chroma",
        meta_db=tmp_path / "metadata.sqlite",
        bm25_index=tmp_path / "bm25.pkl",
        embedding_dim=64,
    )
    index_chunks(reviewed_chunks, settings)
    retriever = StratifiedRetriever(
        build_hybrid_retriever(settings), settings, min_quota=1
    )

    monkeypatch.setattr("src.api.cli.get_settings", lambda: settings)
    monkeypatch.setattr("src.api.cli.build_stratified_retriever", lambda _: retriever)

    assert cli_main(["analyze", "--dry-run", "--opportunities", "--top-k", "8"]) == 0
    output = capsys.readouterr().out
    assert "Themes:" in output
    assert "Opportunities:" in output
    assert "Evidence log entries:" in output
