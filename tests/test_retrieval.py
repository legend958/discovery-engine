"""Phase 3 retrieval tests: hybrid fusion, stratification, grounded prompts."""

from __future__ import annotations

import pytest

from src.config import PROJECT_ROOT, Settings
from src.ingestion.indexer import index_chunks
from src.ingestion.models import BehavioralSignals, ChunkRecord
from src.rag.hybrid import build_hybrid_retriever
from src.rag.prompts import (
    CONSTRAINT_INSTRUCTION,
    DISCOVERY_QUESTIONS,
    GAP_INSTRUCTION,
    GROUNDEDNESS_INSTRUCTION,
    SYSTEM_PROMPT,
    format_discovery_prompt,
    format_evidence_block,
)
from src.rag.stratified import StratifiedRetriever


def _chunk(
    doc_id: str,
    platform: str,
    category: str,
    text: str,
    rating: float | None = None,
    churn: bool = False,
) -> ChunkRecord:
    return ChunkRecord(
        doc_id=doc_id,
        chunk_id=f"{doc_id}:0",
        text=text,
        source_platform=platform,
        city="Bengaluru" if platform != "ir_filing" else "Pan-India",
        service_category=category,
        rating=rating,
        file_family="unit",
        source_file="unit.csv",
        source_ref=f"unit:{doc_id}",
        source_url=f"https://example.com/{doc_id}",
        author="Tester",
        behavioral_signals=BehavioralSignals(churn_signal=churn),
    )


@pytest.fixture
def sample_chunks():
    return [
        _chunk("a1", "play_store", "other", "Worst service ever, never again", 1, True),
        _chunk("a2", "play_store", "other", "Bad service and poor support", 1, True),
        _chunk("a3", "google_maps", "plumbing", "Good plumbing service", 5),
        _chunk("a4", "app_store", "ac_service_repair", "AC service was quick", 5),
        _chunk("c1", "reddit", "other", "Neighbours and a local technician for service"),
        _chunk("c2", "reddit", "other", "Family recommended another service"),
        _chunk("m1", "ir_filing", "other", "Repeat service customers drive net transaction value"),
    ]


@pytest.fixture
def retriever(tmp_path, sample_chunks):
    settings = Settings(
        _env_file=None,
        corpus_dir=PROJECT_ROOT / "docs",
        vector_dir=tmp_path / "chroma",
        meta_db=tmp_path / "metadata.sqlite",
        bm25_index=tmp_path / "bm25.pkl",
        embedding_dim=64,
    )
    index_chunks(sample_chunks, settings)
    return build_hybrid_retriever(settings), settings


def test_hybrid_fusion_and_metadata_filters(retriever) -> None:
    hybrid, _ = retriever
    results = hybrid.retrieve("bad service", None, 5)

    assert results
    assert all(item.score > 0 for item in results)
    assert len({item.chunk_id for item in results}) == len(results)

    filtered_ids = {
        item.chunk_id
        for item in hybrid.retrieve("service", {"source_platform": "reddit"}, 5)
    }
    assert filtered_ids and filtered_ids <= {"c1:0", "c2:0"}

    churn_ids = {
        item.chunk_id
        for item in hybrid.retrieve(
            "service", {"behavioral_signal": "churn_signal"}, 5
        )
    }
    assert churn_ids <= {"a1:0", "a2:0"}


def test_stratification_includes_all_populated_strata(retriever) -> None:
    hybrid, settings = retriever
    stratified = StratifiedRetriever(hybrid, settings, min_quota=1)
    result = stratified.retrieve("service", top_k=6)

    assert {"app_map_reviews", "community", "macro"} <= set(result.strata_counts)
    assert result.platform_distribution.get("ir_filing", 0) >= 1
    assert result.platform_distribution.get("reddit", 0) >= 1
    assert abs(sum(result.platform_shares.values()) - 1.0) < 1e-3
    assert result.evidence_distribution["counts"] == result.platform_distribution
    assert any("youtube" in gap for gap in result.gaps)
    assert len(result.raw_top_k) == 6
    assert len(result.chunks) == 6


def test_stratification_reduces_one_star_dominance(retriever) -> None:
    hybrid, settings = retriever
    result = StratifiedRetriever(hybrid, settings, min_quota=1).retrieve(
        "service", top_k=5
    )
    one_star = sum(1 for chunk in result.chunks if chunk.rating == 1)
    assert one_star < 5
    assert result.strata_counts.get("macro", 0) >= 1


def test_empty_strata_and_quota_gaps_are_reported(retriever) -> None:
    hybrid, settings = retriever
    result = StratifiedRetriever(hybrid, settings, min_quota=3).retrieve(
        "service", {"source_platform": "play_store"}, top_k=5
    )

    assert set(result.strata_counts) == {"app_map_reviews"}
    assert any("community" in gap and "no candidates" in gap for gap in result.gaps)
    assert any("macro" in gap and "no candidates" in gap for gap in result.gaps)
    assert any("app_map_reviews" in gap and "below quota 3" in gap for gap in result.gaps)

    full = StratifiedRetriever(hybrid, settings, min_quota=3).retrieve(
        "service", top_k=6
    )
    assert any("below quota 3" in gap and "redistributed" in gap for gap in full.gaps)


def test_prompt_templates_enforce_grounding_and_constraints(retriever) -> None:
    hybrid, _ = retriever
    result = StratifiedRetriever(hybrid, min_quota=1).retrieve("service", top_k=3)

    assert len(DISCOVERY_QUESTIONS) == 8
    for instruction in (GROUNDEDNESS_INSTRUCTION, GAP_INSTRUCTION, CONSTRAINT_INSTRUCTION):
        assert instruction in SYSTEM_PROMPT
    for forbidden in ("discount", "coupon", "membership", "pricing", "pay"):
        assert forbidden in CONSTRAINT_INSTRUCTION

    evidence = format_evidence_block(result.chunks, result.scores)
    assert "doc_id=" in evidence
    assert 'VERBATIM QUOTE: "' in evidence

    prompt = format_discovery_prompt(
        DISCOVERY_QUESTIONS["q1"],
        evidence,
        result.gaps,
        {"city": "Bengaluru"},
    )
    assert DISCOVERY_QUESTIONS["q1"] in prompt
    assert "city': 'Bengaluru'" in prompt
    assert GROUNDEDNESS_INSTRUCTION in prompt
    assert GAP_INSTRUCTION in prompt
    assert CONSTRAINT_INSTRUCTION in prompt
