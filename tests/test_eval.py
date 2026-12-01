"""Phase 6 tests: golden-set metrics and automated evaluation harness."""

from __future__ import annotations

import copy
import json
from typing import Any, Sequence

from eval.metrics import (
    CaseEvidence,
    evaluate_constraint,
    evaluate_groundedness,
    evaluate_retrieval,
    evaluate_stratification,
    evaluate_theme_coverage,
)
from eval.run_eval import run_eval
from src.analysis.models import Citation, Claim, Insight
from src.analysis.ranker import build_opportunities
from src.config import Settings
from src.ingestion.models import ChunkRecord
from src.rag.stratified import RetrievalResult

TEXT = "After the booking was complete the team sent a confirmation."


def _chunk(
    doc_id: str,
    text: str = TEXT,
    *,
    platform: str = "play_store",
    rating: float | None = None,
) -> ChunkRecord:
    return ChunkRecord(
        doc_id=doc_id,
        chunk_id=f"{doc_id}:0",
        text=text,
        source_platform=platform,  # type: ignore[arg-type]
        city="Bengaluru",
        service_category="plumbing",
        source_url=f"https://example.com/{doc_id}",
        author="Tester",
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


def _insight(chunk: ChunkRecord, question_id: str = "q1") -> Insight:
    citation = _citation(chunk)
    return Insight(
        question_id=question_id,
        question="Grounded discovery question",
        answer="Grounded answer with one cited quote.",
        claims=[
            Claim(
                statement=f"[{chunk.source_platform}] {chunk.text}",
                citations=[citation],
            )
        ],
        citations=[citation],
        observability_gaps=["youtube reviews are absent from the corpus"],
    )


def _result(
    chunks: Sequence[ChunkRecord],
    *,
    raw_top_k: Sequence[str] | None = None,
    gaps: Sequence[str] = (),
    strata: dict[str, int] | None = None,
) -> RetrievalResult:
    ids = [chunk.chunk_id for chunk in chunks]
    return RetrievalResult(
        chunks=list(chunks),
        scores={},
        strata_counts=strata
        or {"app_map_reviews": 1, "community": 1, "macro": 1},
        platform_distribution={"play_store": len(chunks)},
        platform_shares={"play_store": 1.0} if chunks else {},
        evidence_distribution={},
        gaps=list(gaps),
        raw_top_k=list(raw_top_k or ids),
        raw_platform_distribution={"play_store": len(chunks)},
    )


def test_groundedness_rejects_fabricated_quotes_and_uncited_claims() -> None:
    chunk = _chunk("d1")
    insight = _insight(chunk)
    report = evaluate_groundedness(
        [insight], {chunk.chunk_id: chunk}, (chunk.text,), True
    )
    assert report.claims == 1
    assert report.fabricated_quotes == 0
    assert report.ungrounded_claims == 0
    assert report.traceability_gaps == 0
    assert report.passed

    altered = insight.model_copy(deep=True)
    altered.claims[0].citations[0].quote = "a quote nobody wrote"
    altered.citations[0].quote = "a quote nobody wrote"
    fabricated = evaluate_groundedness(
        [altered], {chunk.chunk_id: chunk}, (chunk.text,), True
    )
    assert fabricated.fabricated_quotes == 1
    assert not fabricated.passed

    uncited = insight.model_copy(deep=True)
    uncited.claims[0].citations = []
    uncited.citations = []
    ungrounded = evaluate_groundedness(
        [uncited], {chunk.chunk_id: chunk}, (chunk.text,), True
    )
    assert ungrounded.ungrounded_claims == 1
    assert not ungrounded.passed


def test_retrieval_reports_recall_recovered_ids_and_raw_vs_stratified() -> None:
    raw_one_star = _chunk("d1", rating=1)
    raw_other = _chunk("d2", "Another customer review.", platform="google_maps")
    stratified = _chunk("d1")
    insight = _insight(stratified)
    case = {
        "case_id": "c1",
        "expected_doc_ids": ["d1"],
        "required_citations": ["d1"],
    }
    evidence = CaseEvidence(
        case=case,
        stratified=_result([stratified], raw_top_k=[raw_one_star.chunk_id, raw_other.chunk_id]),
        raw_chunks=[raw_one_star, raw_other],
        insight=insight,
    )

    report = evaluate_retrieval([evidence])

    assert report.mean_recall == 1.0
    result_case = report.cases[0]
    assert result_case.recovered_doc_ids == ["d1"]
    assert result_case.missing_doc_ids == []
    assert result_case.recovered_required_citations == ["d1"]
    assert result_case.raw_top_k_doc_ids == ["d1", "d2"]
    assert result_case.stratified_top_k_doc_ids == ["d1"]
    assert result_case.raw_platform_distribution == {"play_store": 1, "google_maps": 1}
    assert report.required_citations_missing == []
    comparison = report.raw_vs_stratified
    assert comparison.mean_raw_one_star_count == 1.0
    assert comparison.mean_stratified_one_star_count == 0.0
    assert comparison.raw_platform_distribution["google_maps"] == 1


def test_stratification_checks_all_strata_and_missing_evidence_gaps() -> None:
    missing_case = {
        "case_id": "youtube-only",
        "case_type": "missing_evidence",
    }
    evidence = CaseEvidence(
        case=missing_case,
        stratified=_result(
            [],
            gaps=[
                "stratum 'community' has no candidates under the current filters",
                "youtube reviews are absent from the corpus",
            ],
        ),
        raw_chunks=[],
        insight=None,
    )

    good = evaluate_stratification([evidence], [missing_case])
    assert good.passed
    assert good.missing_strata == []
    assert good.youtube_gap_flagged
    assert good.missing_evidence_cases_verified == ["youtube-only"]

    silent = copy.deepcopy(evidence)
    silent.stratified.gaps = []
    bad = evaluate_stratification([silent], [missing_case])
    assert not bad.passed
    assert bad.missing_evidence_cases_unverified == ["youtube-only"]

    unbalanced = copy.deepcopy(evidence)
    unbalanced.stratified.strata_counts = {"app_map_reviews": 1}
    assert evaluate_stratification([unbalanced]).missing_strata == [
        "community",
        "macro",
    ]


def test_constraint_metrics_enforce_full_customer_side_compliance() -> None:
    chunk = _chunk("d1")
    insight = _insight(chunk)
    ideas = ["offer a discount", "launch a membership", "change pricing"]
    ranking = build_opportunities(
        [insight], reviewed_chunks=[chunk], candidate_ideas=ideas
    )

    report = evaluate_constraint(ranking, ideas)
    assert report.passed
    assert report.compliance == 1.0
    assert report.violations == []
    assert report.adversarial_ideas_rejected == 3
    assert report.adversarial_ideas_total == 3
    assert all(item["reasons"] for item in report.rejected_ideas)

    altered = ranking.model_copy(deep=True)
    altered.opportunities[0].constraint_status = "rejected"
    failed = evaluate_constraint(altered, ideas)
    assert not failed.passed
    assert failed.violations == ["opp-post_booking_confirmation"]

    coverage = evaluate_theme_coverage(
        ranking, [{"expected_themes": ["post_booking_confirmation"]}]
    )
    assert coverage.missing == []


def test_run_eval_writes_complete_report_with_injected_artifacts(
    tmp_path: Any, monkeypatch: Any
) -> None:
    chunk = _chunk("g1")
    insight = _insight(chunk)

    class FakeRetriever:
        def retrieve(
            self,
            query: str,
            filters: dict[str, Any] | None = None,
            top_k: int | None = None,
        ) -> RetrievalResult:
            del query, top_k
            gaps = ["youtube reviews are absent from the corpus"]
            if filters and filters.get("source_platform") == "youtube":
                gaps.insert(
                    0, "stratum 'community' has no candidates under the current filters"
                )
            return _result([chunk], gaps=gaps)

    class FakeRunner:
        def run_question(
            self,
            question_id: str,
            filters: dict[str, Any] | None = None,
            top_k: int | None = None,
        ) -> Insight:
            del question_id, filters, top_k
            return insight

    class FakeMetaStore:
        def all_ids(self) -> list[str]:
            return [chunk.chunk_id]

        def get(self, chunk_id: str) -> ChunkRecord | None:
            return chunk if chunk_id == chunk.chunk_id else None

    monkeypatch.setattr("eval.run_eval.SQLiteMetaStore", lambda _: FakeMetaStore())
    monkeypatch.setattr("eval.run_eval.load_corpus_texts", lambda _: (chunk.text,))
    settings = Settings(
        _env_file=None,
        corpus_dir=tmp_path / "docs",
        vector_dir=tmp_path / "chroma",
        meta_db=tmp_path / "metadata.sqlite",
        bm25_index=tmp_path / "bm25.pkl",
        embedding_dim=64,
    )
    golden = {
        "version": 1,
        "top_k": 4,
        "cases": [
            {
                "case_id": "grounded",
                "question_id": "q1",
                "query": "after booking was complete confirmation",
                "filters": {},
                "case_type": "standard",
                "expected_doc_ids": ["g1"],
                "required_citations": ["g1"],
                "expected_themes": ["post_booking_confirmation"],
                "candidate_ideas": ["offer a discount"],
            },
            {
                "case_id": "youtube-only",
                "question_id": "q4",
                "query": "youtube repeat booking comments",
                "retrieval_filters": {"source_platform": "youtube"},
                "case_type": "missing_evidence",
                "expected_doc_ids": [],
                "required_citations": [],
                "expected_themes": [],
            },
        ],
    }
    report_path = tmp_path / "report.json"

    report = run_eval(
        golden=golden,
        settings=settings,
        retriever=FakeRetriever(),  # type: ignore[arg-type]
        runner=FakeRunner(),  # type: ignore[arg-type]
        output_path=report_path,
    )

    assert report.passed, report.gates
    assert report.evidence_log_errors == []
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    for metric in (
        "groundedness",
        "retrieval",
        "stratification",
        "constraint",
        "theme_coverage",
        "gates",
    ):
        assert metric in payload
    assert payload["groundedness"]["fabricated_quotes"] == 0
    assert payload["constraint"]["compliance"] == 1.0
    assert payload["constraint"]["adversarial_ideas_rejected"] == 1
    assert "raw_vs_stratified" in payload["retrieval"]
    assert "raw_top_k_doc_ids" in payload["retrieval"]["cases"][0]
    assert payload["stratification"]["missing_evidence_cases_verified"] == [
        "youtube-only"
    ]
