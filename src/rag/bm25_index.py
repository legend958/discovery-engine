"""Persistent BM25 keyword index over normalized chunk text."""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Sequence

from rank_bm25 import BM25Okapi

from src.ingestion.models import ChunkRecord
from src.rag.store import BM25Index, ScoredID

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    tokens = TOKEN_PATTERN.findall(text.lower())
    return tokens or [""]


class BM25FileIndex(BM25Index):
    def __init__(self, index_path: Path | str) -> None:
        self.path = Path(index_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._index: BM25Okapi | None = None
        self._ids: list[str] = []
        self.load()

    def build(self, chunks: Sequence[ChunkRecord]) -> None:
        self._ids = [chunk.chunk_id for chunk in chunks]
        corpus = [tokenize(chunk.text) for chunk in chunks]
        self._index = BM25Okapi(corpus) if corpus else None
        self.save()

    def load(self) -> None:
        if not self.path.exists():
            self._index = None
            self._ids = []
            return
        with self.path.open("rb") as handle:
            state = pickle.load(handle)
        self._ids = list(state.get("ids", []))
        self._index = state.get("index")

    def save(self) -> None:
        with self.path.open("wb") as handle:
            pickle.dump({"ids": self._ids, "index": self._index}, handle, protocol=pickle.HIGHEST_PROTOCOL)

    def query(
        self, text: str, allowed_ids: set[str] | None, top_k: int
    ) -> list[ScoredID]:
        if self._index is None or top_k <= 0:
            return []
        scores = self._index.get_scores(tokenize(text))
        scored = [
            ScoredID(chunk_id=chunk_id, score=float(score))
            for chunk_id, score in zip(self._ids, scores)
            if allowed_ids is None or chunk_id in allowed_ids
        ]
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def count(self) -> int:
        return len(self._ids)

    def clear(self) -> None:
        self._index = None
        self._ids = []
        if self.path.exists():
            self.path.unlink()
