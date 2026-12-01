"""Analyst interface and an offline, deterministic grounded implementation.

No provider credentials are required for Phase 4 dry runs. The
:class:`Analyst` protocol keeps the runner injectable so a provider-backed
client can replace :class:`OfflineAnalyst` in a later phase without changing
validation or the evidence log.
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence

from pydantic import BaseModel, Field

from src.analysis.gaps import classify_observation, is_customer_chunk
from src.analysis.questions import QuestionSpec, finding_title
from src.config import Settings, get_settings
from src.ingestion.models import ChunkRecord


class DraftClaim(BaseModel):
    """A claim before validation; citations are chunk ids supplied to the analyst."""

    statement: str
    chunk_ids: list[str] = Field(default_factory=list)
    quote: str | None = None
    observation_status: str = "observed"


class AnalystDraft(BaseModel):
    """Structured output expected from an analyst client."""

    answer: str
    claims: list[DraftClaim] = Field(default_factory=list)


class Analyst(Protocol):
    """Callable contract for grounded draft generation."""

    def analyze(
        self,
        *,
        spec: QuestionSpec,
        evidence: Sequence[ChunkRecord],
        scores: dict[str, float],
        gaps: Sequence[str],
        filters: dict[str, Any],
        prompt: str,
        strict: bool = False,
    ) -> AnalystDraft: ...


_SIGNAL_BOOSTS: dict[str, tuple[str, ...]] = {
    "q1": ("post_service_expectation",),
    "q5": ("offline_alternative_mentioned",),
    "q6": ("churn_signal", "repeat_user_signal"),
    "q8": ("unmet_need",),
}


class OfflineAnalyst:
    """Deterministic analyst that builds claims only from supplied chunks.

    Claims are assembled from metadata plus a verbatim excerpt, and each claim
    cites exactly one supplied chunk. Because the analyst never invents a
    doc_id or quote, dry runs cannot fabricate evidence.
    """

    def __init__(self, max_claims: int = 4, snippet_chars: int = 180) -> None:
        self.max_claims = max_claims
        self.snippet_chars = snippet_chars

    def analyze(
        self,
        *,
        spec: QuestionSpec,
        evidence: Sequence[ChunkRecord],
        scores: dict[str, float],
        gaps: Sequence[str],
        filters: dict[str, Any],
        prompt: str,
        strict: bool = False,
    ) -> AnalystDraft:
        del prompt  # Offline drafts are built directly from structured evidence.
        eligible = [chunk for chunk in evidence if is_customer_chunk(chunk)]
        if strict:
            eligible = [
                chunk for chunk in eligible if len(chunk.text.strip()) >= 20
            ]

        ranked = sorted(
            eligible,
            key=lambda chunk: (
                -self._relevance(chunk, spec),
                -scores.get(chunk.chunk_id, 0.0),
                evidence.index(chunk),
            ),
        )

        claims: list[DraftClaim] = []
        selected_chunks: list[ChunkRecord] = []
        seen_doc_ids: set[str] = set()
        for chunk in ranked:
            if len(claims) >= self.max_claims:
                break
            if chunk.doc_id in seen_doc_ids:
                continue
            seen_doc_ids.add(chunk.doc_id)
            selected_chunks.append(chunk)

            statement = (
                f"[{chunk.source_platform} / {chunk.city or 'unspecified'} / "
                f"{chunk.service_category}] {self._snippet(chunk.text)}"
            )
            claims.append(
                DraftClaim(
                    statement=statement,
                    chunk_ids=[chunk.chunk_id],
                    quote=chunk.text,
                    observation_status=classify_observation(statement, [chunk]),
                )
            )

        platforms = sorted({chunk.source_platform for chunk in selected_chunks})
        location_note = (
            " Segment filters were applied."
            if filters
            else " No segment filters were applied."
        )
        answer = (
            f"Offline grounded draft — {finding_title(spec.id)}. "
            f"Based on {len(claims)} cited customer quote(s)"
            + (f" across {len(platforms)} platform(s)." if platforms else ".")
            + location_note
            + " Silent-churner statements remain inferred unless directly observed."
        )
        return AnalystDraft(answer=answer, claims=claims)

    def _relevance(self, chunk: ChunkRecord, spec: QuestionSpec) -> int:
        text = chunk.text.lower()
        score = sum(1 for keyword in spec.keywords if keyword in text)
        for signal_name in _SIGNAL_BOOSTS.get(spec.id, ()):
            if getattr(chunk.behavioral_signals, signal_name, False):
                score += 3
        return score

    def _snippet(self, text: str) -> str:
        cleaned = " ".join(text.split())
        if len(cleaned) <= self.snippet_chars:
            return cleaned
        return cleaned[: self.snippet_chars].rstrip() + " ..."


def build_analyst(
    settings: Settings | None = None, *, force_offline: bool = False
) -> Analyst:
    """Select the analyst from .env, with a deterministic offline default.

    ``--dry-run`` in the CLI calls this with ``force_offline=True`` so eval and
    tests remain reproducible even when a provider is configured.
    """
    config = settings or get_settings()
    if force_offline:
        return OfflineAnalyst()
    if config.llm_provider == "groq":
        from src.analysis.groq_analyst import build_groq_analyst

        return build_groq_analyst(config)
    return OfflineAnalyst()
