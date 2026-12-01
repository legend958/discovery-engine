"""Upsert normalized chunks into vector, metadata and BM25 stores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.config import Settings, get_settings
from src.ingestion.models import ChunkRecord
from src.rag.bm25_index import BM25FileIndex
from src.rag.chroma_store import ChromaStore
from src.rag.embeddings import Embedder, LocalHashEmbedder
from src.rag.sqlite_meta import SQLiteMetaStore
from src.rag.store import BM25Index, MetadataStore, VectorStore


@dataclass(frozen=True)
class IndexReport:
    chunks_upserted: int
    embedding_dim: int
    vector_count: int
    metadata_count: int
    bm25_documents: int
    store_paths: dict[str, str]


def build_embedder(settings: Settings) -> Embedder:
    """Local deterministic embedder; provider-backed embeddings come later."""
    return LocalHashEmbedder(dimension=settings.embedding_dim)


def index_chunks(
    chunks: Sequence[ChunkRecord],
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    vector_store: VectorStore | None = None,
    metadata_store: MetadataStore | None = None,
    bm25_index: BM25Index | None = None,
) -> IndexReport:
    """Index chunks idempotently by chunk_id."""
    config = settings or get_settings()
    config.ensure_store_dirs()

    embeddings_engine = embedder or build_embedder(config)
    vectors = vector_store or ChromaStore(config.vector_dir)
    metadata = metadata_store or SQLiteMetaStore(config.meta_db)
    keywords = bm25_index or BM25FileIndex(config.bm25_index)

    embeddings = embeddings_engine.embed([chunk.text for chunk in chunks])
    vectors.upsert(chunks, embeddings)
    metadata.upsert(chunks)
    keywords.build(chunks)

    return IndexReport(
        chunks_upserted=len(chunks),
        embedding_dim=embeddings_engine.dimension,
        vector_count=vectors.count(),
        metadata_count=metadata.count(),
        bm25_documents=keywords.count(),
        store_paths={
            "vector": str(config.vector_dir),
            "metadata": str(config.meta_db),
            "bm25": str(config.bm25_index),
        },
    )
