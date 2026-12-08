"""Quote-grounded prompt templates for the discovery workflows."""

from __future__ import annotations

from typing import Any, Iterable

from src.ingestion.models import ChunkRecord

CONSTRAINT_INSTRUCTION = (
    "Opportunity areas, hypotheses and recommendations must operate strictly "
    "from the customer's side. Never propose discounts, coupons, memberships, "
    "pricing changes, or changes to service-professional pay or management."
)

GROUNDEDNESS_INSTRUCTION = (
    "Use ONLY the supplied evidence. Every claim must cite a doc_id and be "
    "supported by a verbatim customer quote. Never invent, paraphrase as a "
    "quote, or attribute developer/owner responses to customers."
)

GAP_INSTRUCTION = (
    "Explicitly label any statement about silent churners as inferred unless "
    "it is directly observed in the evidence. If the evidence is insufficient "
    "or a source stratum is missing, say so plainly instead of guessing."
)

TOPIC_BOUNDARY_INSTRUCTION = (
    "Only answer questions about Urban Company, Indian home services, the "
    "provided customer-feedback dataset, the 7 problem clusters, retention, "
    "and customer-side solutions. If the user asks about anything unrelated "
    "(for example world politics, sports, general trivia, coding help), "
    "refuse politely and state that you can only answer Urban Company/home-"
    "services discovery questions. Do not answer off-topic queries."
)

SYSTEM_PROMPT = (
    "You are a rigorous customer-discovery analyst. "
    + GROUNDEDNESS_INSTRUCTION
    + " "
    + GAP_INSTRUCTION
    + " "
    + CONSTRAINT_INSTRUCTION
    + " "
    + TOPIC_BOUNDARY_INSTRUCTION
)

STRICT_RETRY_INSTRUCTION = (
    "Your previous answer was rejected. Return only claims that each cite a "
    "supplied chunk_id and reproduce one supplied VERBATIM QUOTE exactly. "
    "Uncited, fabricated, or non-customer claims will be rejected again."
)


def format_evidence_block(
    chunks: Iterable[ChunkRecord], scores: dict[str, float] | None = None
) -> str:
    """Render retrieved chunks as a citation-ready evidence block."""
    lines: list[str] = []
    scores = scores or {}
    for index, chunk in enumerate(chunks, start=1):
        lines.append(
            f"[{index}] doc_id={chunk.doc_id} chunk_id={chunk.chunk_id} "
            f"platform={chunk.source_platform} city={chunk.city or 'unspecified'} "
            f"category={chunk.service_category} rating={chunk.rating} "
            f"source_url={chunk.source_url or 'unavailable'} "
            f"author={chunk.author or 'unavailable'} "
            f"score={scores.get(chunk.chunk_id, 0.0):.4f}"
        )
        lines.append(f'VERBATIM QUOTE: "{chunk.text}"')
    return "\n".join(lines) if lines else "NO EVIDENCE SUPPLIED."


def format_gap_block(gaps: Iterable[str]) -> str:
    items = list(gaps)
    if not items:
        return "No retrieval gaps reported."
    return "\n".join(f"- {gap}" for gap in items)


def format_discovery_prompt(
    question: str,
    evidence_block: str,
    gaps: Iterable[str],
    segment_filters: dict[str, Any] | None = None,
) -> str:
    """Build the full user prompt for one discovery workflow."""
    filters = segment_filters or {}
    return (
        f"DISCOVERY QUESTION: {question}\n\n"
        f"SEGMENT FILTERS: {filters or 'none'}\n\n"
        f"EVIDENCE:\n{evidence_block}\n\n"
        f"RETRIEVAL GAPS / OBSERVABILITY GAPS:\n{format_gap_block(gaps)}\n\n"
        "INSTRUCTIONS:\n"
        f"1. {GROUNDEDNESS_INSTRUCTION}\n"
        f"2. {GAP_INSTRUCTION}\n"
        f"3. {CONSTRAINT_INSTRUCTION}\n"
        f"4. {TOPIC_BOUNDARY_INSTRUCTION}\n"
        "5. Return grounded findings with inline [doc_id] citations, then a "
        "short list of observability gaps. Do not answer from prior knowledge."
    )
