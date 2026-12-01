"""Abstract store interfaces shared by Chroma/SQLite/BM25 implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from src.ingestion.models import ChunkRecord

FILTERABLE_FIELDS = (
    "source_platform",
    "city",
    "service_category",
    "file_family",
    "doc_id",
)


def normalize_filters(filters: dict[str, Any] | None) -> dict[str, Any]:
    """Keep only supported, non-empty filter values."""
    normalized: dict[str, Any] = {}
    for key, value in (filters or {}).items():
        if value is None or value == "" or value == []:
            continue
        if key in FILTERABLE_FIELDS:
            normalized[key] = [value] if isinstance(value, str) else list(value)
        elif key == "has_verbatim_text":
            normalized[key] = bool(value)
        elif key == "behavioral_signal":
            normalized[key] = str(value)
    return normalized


@dataclass(frozen=True)
class ScoredID:
    chunk_id: str
    score: float


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, chunks: Sequence[ChunkRecord], embeddings: Sequence[list[float]]) -> None:
        """Insert or replace vectors keyed by chunk_id."""

    @abstractmethod
    def query(
        self,
        embedding: list[float],
        filters: dict[str, Any] | None,
        top_k: int,
        allowed_ids: set[str] | None = None,
    ) -> list[ScoredID]:
        """Return scored chunk IDs ranked by vector similarity.

        `allowed_ids` lets the hybrid layer apply metadata filters that live in
        the metadata store (e.g. behavioral signals) to vector results.
        """

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def clear(self) -> None: ...


class MetadataStore(ABC):
    @abstractmethod
    def upsert(self, chunks: Iterable[ChunkRecord]) -> int:
        """Insert or replace full chunk payloads keyed by chunk_id."""

    @abstractmethod
    def get(self, chunk_id: str) -> ChunkRecord | None: ...

    @abstractmethod
    def filter_ids(self, filters: dict[str, Any] | None) -> set[str]: ...

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def all_ids(self) -> list[str]: ...

    @abstractmethod
    def clear(self) -> None: ...


class BM25Index(ABC):
    @abstractmethod
    def build(self, chunks: Sequence[ChunkRecord]) -> None:
        """Rebuild and persist the keyword index deterministically."""

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def save(self) -> None: ...

    @abstractmethod
    def query(
        self, text: str, allowed_ids: set[str] | None, top_k: int
    ) -> list[ScoredID]: ...

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def clear(self) -> None: ...
