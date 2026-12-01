"""Groq-backed grounded analyst with an offline deterministic fallback."""

from __future__ import annotations

import json
from typing import Any, Protocol, Sequence

from pydantic import BaseModel, Field

from src.analysis.analyst import AnalystDraft, DraftClaim, OfflineAnalyst
from src.analysis.gaps import is_customer_chunk
from src.analysis.questions import QuestionSpec
from src.config import Settings, get_settings
from src.ingestion.models import ChunkRecord
from src.rag.groq import GroqChatClient
from src.rag.prompts import (
    STRICT_RETRY_INSTRUCTION,
    SYSTEM_PROMPT,
    format_discovery_prompt,
    format_evidence_block,
)
from src.rag.providers import resolve_llm_provider

RESPONSE_FORMAT_INSTRUCTION = (
    "Return ONLY valid JSON, with no markdown fences, using this shape: "
    '{"answer":"short grounded answer",'
    '"claims":[{"statement":"finding",'
    '"chunk_id":"one supplied chunk_id",'
    '"quote":"the VERBATIM QUOTE copied exactly",'
    '"observation_status":"observed or inferred"}]}. '
    "Use at most four claims. Every chunk_id and quote must come from the "
    "supplied evidence block; never invent or rephrase a quote."
)

OBSERVATION_STATUSES = frozenset({"observed", "inferred"})


class ChatClient(Protocol):
    """The subset of a chat client needed by this analyst."""

    def chat(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 800,
        json_response: bool = False,
    ) -> str: ...


class _LLMClaim(BaseModel):
    statement: str
    chunk_id: str
    quote: str
    observation_status: str = "observed"


class _LLMResponse(BaseModel):
    answer: str = ""
    claims: list[_LLMClaim] = Field(default_factory=list)


def _extract_json(content: str) -> str:
    """Tolerate fenced or chatty responses while still requiring JSON."""
    text = content.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Groq response did not contain a JSON object")
    return text[start : end + 1]


class GroqAnalyst:
    """Builds claims from Groq output, rejecting anything not verbatim.

    The runner remains the final validator. This analyst additionally requires
    a verbatim quote on every claim so a provider cannot produce an uncited
    statement that slips through validation.
    """

    def __init__(
        self,
        *,
        client: ChatClient,
        fallback: OfflineAnalyst | None = None,
        max_claims: int = 4,
    ) -> None:
        self.client = client
        self.fallback = fallback or OfflineAnalyst(max_claims=max_claims)
        self.max_claims = max_claims
        self.last_error: str | None = None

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
        del prompt  # The analyst builds its own prompt from structured evidence.
        try:
            user_prompt = (
                format_discovery_prompt(
                    spec.text,
                    format_evidence_block(evidence, scores),
                    gaps,
                    filters,
                )
                + "\n\n"
                + RESPONSE_FORMAT_INSTRUCTION
            )
            if strict:
                user_prompt += "\n\n" + STRICT_RETRY_INSTRUCTION
            content = self.client.chat(
                system=SYSTEM_PROMPT,
                user=user_prompt,
                temperature=0.0,
                max_tokens=1000,
                json_response=True,
            )
            draft = self._parse(content, evidence)
            self.last_error = None
            return draft
        except Exception as exc:  # noqa: BLE001 - fall back on any provider failure
            self.last_error = f"{type(exc).__name__}: {exc}"
            fallback_draft = self.fallback.analyze(
                spec=spec,
                evidence=evidence,
                scores=scores,
                gaps=gaps,
                filters=filters,
                prompt="",
                strict=strict,
            )
            fallback_draft.answer = (
                f"[offline fallback: {self.last_error}] {fallback_draft.answer}"
            )
            return fallback_draft

    def _parse(
        self, content: str, evidence: Sequence[ChunkRecord]
    ) -> AnalystDraft:
        data = _LLMResponse.model_validate_json(_extract_json(content))
        chunks_by_id = {chunk.chunk_id: chunk for chunk in evidence}
        claims: list[DraftClaim] = []
        used: set[str] = set()

        for item in data.claims:
            chunk = chunks_by_id.get(item.chunk_id.strip())
            if chunk is None or not is_customer_chunk(chunk):
                continue
            if not item.statement.strip() or item.quote != chunk.text:
                continue
            if chunk.chunk_id in used:
                continue
            used.add(chunk.chunk_id)
            claims.append(
                DraftClaim(
                    statement=item.statement.strip(),
                    chunk_ids=[chunk.chunk_id],
                    quote=chunk.text,
                    observation_status=(
                        item.observation_status
                        if item.observation_status in OBSERVATION_STATUSES
                        else "observed"
                    ),
                )
            )
            if len(claims) >= self.max_claims:
                break

        if not claims:
            raise ValueError("Groq response contained no verbatim grounded claims")
        answer = data.answer.strip() or "Grounded answer from the supplied evidence."
        return AnalystDraft(answer=answer, claims=claims)


def build_groq_analyst(settings: Settings | None = None) -> GroqAnalyst:
    """Construct a Groq analyst from the configured provider settings."""
    config = settings or get_settings()
    if config.llm_provider != "groq":
        raise ValueError("LLM_PROVIDER must be 'groq' to build GroqAnalyst")
    spec = resolve_llm_provider(config)
    if not spec.api_key:
        raise ValueError("GROQ_API_KEY must be set when LLM_PROVIDER=groq")
    client = GroqChatClient(
        api_key=spec.api_key,
        model=spec.model,
        base_url=spec.base_url,
    )
    return GroqAnalyst(client=client)
