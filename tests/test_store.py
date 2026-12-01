"""Phase 2 storage/indexing tests."""

from __future__ import annotations

import pytest

from src.config import PROJECT_ROOT, Settings
from src.ingestion.indexer import index_chunks
from src.ingestion.models import ChunkRecord
from src.rag.bm25_index import BM25FileIndex
from src.rag.chroma_store import ChromaStore
from src.rag.embeddings import LocalHashEmbedder
from src.rag.sqlite_meta import SQLiteMetaStore


@pytest.fixture
def store_settings(tmp_path):
    return Settings(
        _env_file=None,
        corpus_dir=PROJECT_ROOT / "docs",
        vector_dir=tmp_path / "chroma",
        meta_db=tmp_path / "metadata.sqlite",
        bm25_index=tmp_path / "bm25.pkl",
        embedding_dim=64,
    )


def _chunk(
    doc_id: str,
    platform: str,
    city: str,
    category: str,
    text: str,
    has_text: bool = True,
) -> ChunkRecord:
    return ChunkRecord(
        doc_id=doc_id,
        chunk_id=f"{doc_id}:0",
        text=text if has_text else "",
        source_platform=platform,
        city=city,
        service_category=category,
        has_verbatim_text=has_text,
        file_family="unit",
        source_file="unit.csv",
        source_ref="unit:0",
        author="Tester",
    )


@pytest.fixture
def sample_chunks():
    return [
        _chunk("a", "play_store", "Bengaluru", "plumbing", "Leaking pipe and tap repair"),
        _chunk("b", "google_maps", "Mumbai", "ac_service_repair", "AC service was excellent"),
        _chunk("c", "reddit", "Chennai", "other", "Asked neighbours for a recommendation", False),
    ]


def test_local_embedder_is_deterministic() -> None:
    embedder = LocalHashEmbedder(dimension=64)
    first = embedder.embed_one("leaking pipe repair")
    second = embedder.embed_one("leaking pipe repair")

    assert first == second
    assert len(first) == 64
    assert abs(sum(value * value for value in first) - 1.0) < 1e-6


def test_metadata_store_upsert_get_and_filters(store_settings, sample_chunks) -> None:
    store = SQLiteMetaStore(store_settings.meta_db)
    assert store.upsert(sample_chunks) == 3
    assert store.upsert(sample_chunks) == 3
    assert store.count() == 3

    fetched = store.get("a:0")
    assert fetched is not None
    assert fetched.source_platform == "play_store"
    assert fetched.behavioral_signals.churn_signal is False

    assert store.filter_ids({"source_platform": "google_maps"}) == {"b:0"}
    assert store.filter_ids({"city": "Bengaluru"}) == {"a:0"}
    assert store.filter_ids({"has_verbatim_text": False}) == {"c:0"}
    assert store.filter_ids({"behavioral_signal": "churn_signal"}) == set()

    store.clear()
    assert store.count() == 0


def test_vector_store_query_and_filters(store_settings, sample_chunks) -> None:
    store = ChromaStore(store_settings.vector_dir)
    embedder = LocalHashEmbedder(dimension=64)
    store.upsert(sample_chunks, embedder.embed([chunk.text for chunk in sample_chunks]))

    assert store.count() == 3
    results = store.query(embedder.embed_one("pipe leaking"), None, 2)
    assert len(results) == 2
    assert {item.chunk_id for item in results} <= {"a:0", "b:0", "c:0"}

    filtered = store.query(
        embedder.embed_one("AC service"), {"source_platform": "google_maps"}, 5
    )
    assert [item.chunk_id for item in filtered] == ["b:0"]

    id_filtered = store.query(
        embedder.embed_one("leaking pipe"), None, 5, allowed_ids={"c:0"}
    )
    assert [item.chunk_id for item in id_filtered] == ["c:0"]

    store.clear()
    assert store.count() == 0


def test_bm25_index_persists_and_respects_allowed_ids(store_settings, sample_chunks) -> None:
    index = BM25FileIndex(store_settings.bm25_index)
    index.build(sample_chunks)
    assert index.count() == 3

    results = index.query("plumbing", None, 2)
    assert len(results) == 2
    assert all(item.chunk_id in {"a:0", "b:0", "c:0"} for item in results)

    restricted = index.query("plumbing", {"b:0"}, 5)
    assert [item.chunk_id for item in restricted] == ["b:0"]

    reloaded = BM25FileIndex(store_settings.bm25_index)
    assert reloaded.count() == 3

    reloaded.clear()
    assert reloaded.count() == 0
    assert not store_settings.bm25_index.exists()


def test_index_chunks_is_idempotent(store_settings, sample_chunks) -> None:
    first = index_chunks(sample_chunks, store_settings)
    second = index_chunks(sample_chunks, store_settings)

    assert first.chunks_upserted == second.chunks_upserted == 3
    assert first.vector_count == second.vector_count == 3
    assert first.metadata_count == second.metadata_count == 3
    assert first.bm25_documents == second.bm25_documents == 3
    assert first.embedding_dim == 64
