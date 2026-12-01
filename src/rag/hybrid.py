"""Hybrid vector + BM25 retrieval with metadata filtering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from src.config import Settings, get_settings
from src.ingestion.indexer import build_embedder
from src.rag.bm25_index import BM25FileIndex
from src.rag.chroma_store import ChromaStore
from src.rag.embeddings import Embedder
from src.rag.sqlite_meta import SQLiteMetaStore
from src.rag.store import BM25Index, MetadataStore, ScoredID, VectorStore, normalize_filters

DEFAULT_RRF_K = 60


@dataclass(frozen=True)
class Candidate:
    chunk_id: str
    score: float
    vector_score: float | None = None
    bm25_score: float | None = None
    vector_rank: int | None = None
    bm25_rank: int | None = None


def fuse_rankings(
    vector_hits: Iterable[ScoredID],
    keyword_hits: Iterable[ScoredID],
    rrf_k: int = DEFAULT_RRF_K,
) -> list[Candidate]:
    """Fuse two ranked lists with reciprocal rank fusion."""
    state: dict[str, dict[str, Any]] = {}

    for rank, hit in enumerate(vector_hits, start=1):
        entry = state.setdefault(
            hit.chunk_id,
            {
                "chunk_id": hit.chunk_id,
                "score": 0.0,
                "vector_score": None,
                "bm25_score": None,
                "vector_rank": None,
                "bm25_rank": None,
            },
        )
        entry["score"] += 1.0 / (rrf_k + rank)
        entry["vector_score"] = hit.score
        entry["vector_rank"] = rank

    for rank, hit in enumerate(keyword_hits, start=1):
        entry = state.setdefault(
            hit.chunk_id,
            {
                "chunk_id": hit.chunk_id,
                "score": 0.0,
                "vector_score": None,
                "bm25_score": None,
                "vector_rank": None,
                "bm25_rank": None,
            },
        )
        entry["score"] += 1.0 / (rrf_k + rank)
        entry["bm25_score"] = hit.score
        entry["bm25_rank"] = rank

    candidates = [Candidate(**entry) for entry in state.values()]
    candidates.sort(key=lambda item: item.score, reverse=True)
    return candidates


class HybridRetriever:
    """Dense + sparse retrieval with metadata filtering."""

    def __init__(
        self,
        vector_store: VectorStore,
        metadata_store: MetadataStore,
        bm25_index: BM25Index,
        embedder: Embedder,
        settings: Settings | None = None,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        self.vector = vector_store
        self.metadata = metadata_store
        self.keywords = bm25_index
        self.embedder = embedder
        self.settings = settings or get_settings()
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
        allowed_ids: set[str] | None = None,
        platform: str | Iterable[str] | None = None,
    ) -> list[Candidate]:
        """Return fused candidates after applying all metadata filters."""
        limit = top_k or self.settings.top_k
        if limit <= 0:
            return []

        normalized = normalize_filters(filters)
        if platform is not None:
            requested = [platform] if isinstance(platform, str) else list(platform)
            existing = normalized.get("source_platform")
            if existing:
                requested = [name for name in requested if name in existing]
                if not requested:
                    return []
            normalized["source_platform"] = requested

        metadata_allowed = self.metadata.filter_ids(normalized)
        if allowed_ids is not None:
            metadata_allowed &= allowed_ids
        if normalized and not metadata_allowed:
            return []

        # Chroma handles the standard metadata fields server-side; only
        # behavioral-signal filters need the client-side allowed_ids intersection.
        vector_filters = {
            key: value
            for key, value in normalized.items()
            if key != "behavioral_signal"
        }
        vector_allowed = allowed_ids if allowed_ids is not None else None
        if "behavioral_signal" in normalized:
            signal_allowed = self.metadata.filter_ids(
                {"behavioral_signal": normalized["behavioral_signal"]}
            )
            vector_allowed = (
                signal_allowed if vector_allowed is None else vector_allowed & signal_allowed
            )

        vector_hits = self.vector.query(
            self.embedder.embed_one(query), vector_filters, limit, vector_allowed
        )
        keyword_hits = self.keywords.query(query, metadata_allowed or allowed_ids, limit)
        return fuse_rankings(vector_hits, keyword_hits, self.rrf_k)[:limit]


def build_hybrid_retriever(settings: Settings | None = None) -> HybridRetriever:
    """Construct a retriever over the local stores configured in .env."""
    config = settings or get_settings()
    return HybridRetriever(
        vector_store=ChromaStore(config.vector_dir),
        metadata_store=SQLiteMetaStore(config.meta_db),
        bm25_index=BM25FileIndex(config.bm25_index),
        embedder=build_embedder(config),
        settings=config,
    )
