"""Local deterministic embeddings used until a provider client is wired.

`LocalHashEmbedder` needs no network/credentials and is reproducible, which is
required for the Phase 2 idempotency checks. Phase 3/4 can swap in a configured
 embedding provider behind the same interface.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol, Sequence

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    dimension: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_one(self, text: str) -> list[float]: ...


class LocalHashEmbedder:
    """Signed hashing embedder over unigrams and bigrams."""

    def __init__(self, dimension: int = 384) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension

    def _add_token(self, vector: list[float], token: str, weight: float) -> None:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "big") % self.dimension
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign * weight

    def embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        tokens = TOKEN_PATTERN.findall(text.lower())
        for token in tokens:
            self._add_token(vector, token, 1.0)
        for first, second in zip(tokens, tokens[1:]):
            self._add_token(vector, f"{first}_{second}", 0.5)

        norm = math.sqrt(sum(value * value for value in vector))
        if norm:
            vector = [value / norm for value in vector]
        return vector

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_one(text) for text in texts]
