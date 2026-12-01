"""ChromaDB-backed vector store."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import chromadb

from src.ingestion.models import ChunkRecord
from src.rag.store import ScoredID, VectorStore, normalize_filters

COLLECTION_NAME = "discovery_chunks"


def _metadata_for(chunk: ChunkRecord) -> dict[str, Any]:
    return {
        "doc_id": chunk.doc_id,
        "chunk_id": chunk.chunk_id,
        "source_platform": chunk.source_platform,
        "city": chunk.city or "unknown",
        "service_category": chunk.service_category,
        "file_family": chunk.file_family or "unknown",
        "has_verbatim_text": int(chunk.has_verbatim_text),
        "metadata_origin": chunk.metadata_origin,
        "rating": float(chunk.rating or 0.0),
        "source_ref": chunk.source_ref or "",
    }


def _chroma_where(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    normalized = normalize_filters(filters)
    clauses: list[dict[str, Any]] = []
    for key in ("source_platform", "city", "service_category", "file_family", "doc_id"):
        values = normalized.get(key)
        if not values:
            continue
        values = [value if value else "unknown" for value in values]
        clauses.append({key: {"$in": values}} if len(values) > 1 else {key: values[0]})
    if "has_verbatim_text" in normalized:
        clauses.append({"has_verbatim_text": int(normalized["has_verbatim_text"])})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class ChromaStore(VectorStore):
    def __init__(
        self,
        path: Path | str,
        collection: str = COLLECTION_NAME,
        max_batch_size: int = 5000,
    ) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(path))
        self._collection_name = collection
        self._max_batch_size = max_batch_size
        self._collection = self._client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

    def _reset_collection(self) -> None:
        try:
            self._client.delete_collection(self._collection_name)
        except Exception:  # noqa: BLE001 - collection may not exist yet
            pass
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name, metadata={"hnsw:space": "cosine"}
        )

    def upsert(
        self, chunks: Sequence[ChunkRecord], embeddings: Sequence[list[float]]
    ) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        for start in range(0, len(chunks), self._max_batch_size):
            batch = chunks[start : start + self._max_batch_size]
            batch_embeddings = embeddings[start : start + self._max_batch_size]
            self._collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                embeddings=[list(vector) for vector in batch_embeddings],
                metadatas=[_metadata_for(chunk) for chunk in batch],
                documents=[chunk.text or " " for chunk in batch],
            )

    def query(
        self,
        embedding: list[float],
        filters: dict[str, Any] | None,
        top_k: int,
        allowed_ids: set[str] | None = None,
    ) -> list[ScoredID]:
        available = self._collection.count()
        if not available or top_k <= 0:
            return []
        # When the caller supplies metadata-derived IDs, fetch broadly and
        # filter afterwards so the final top-k is not truncated prematurely.
        requested = available if allowed_ids is not None else min(top_k, available)
        result = self._collection.query(
            query_embeddings=[list(embedding)],
            n_results=requested,
            where=_chroma_where(filters),
            include=["distances"],
        )
        ids = result.get("ids", [[]])[0]
        distances = result.get("distances", [[]])[0]
        scored = [
            ScoredID(chunk_id=chunk_id, score=1.0 / (1.0 + float(distance)))
            for chunk_id, distance in zip(ids, distances)
        ]
        if allowed_ids is not None:
            scored = [item for item in scored if item.chunk_id in allowed_ids]
        return scored[:top_k]

    def count(self) -> int:
        return self._collection.count()

    def get_all(self) -> dict[str, list[float]]:
        """Return every stored embedding keyed by chunk_id for inspection/export."""
        result = self._collection.get(include=["embeddings"])
        ids = result.get("ids")
        embeddings = result.get("embeddings")
        if ids is None:
            ids = []
        if embeddings is None:
            embeddings = []
        return {
            str(chunk_id): [float(value) for value in vector]
            for chunk_id, vector in zip(ids, embeddings)
        }

    def clear(self) -> None:
        self._reset_collection()
