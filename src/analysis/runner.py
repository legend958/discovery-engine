"""Eight-question grounded discovery workflow executor (PRD FR-4)."""

from __future__ import annotations

from typing import Any, Sequence

from src.analysis.analyst import Analyst, AnalystDraft, OfflineAnalyst
from src.analysis.gaps import build_gap_report, classify_observation, is_customer_chunk
from src.analysis.models import Citation, Claim, Insight
from src.analysis.questions import (
    QUESTION_SPECS,
    get_question_spec,
    split_filters,
)
from src.config import Settings, get_settings
from src.ingestion.models import ChunkRecord
from src.rag.prompts import (
    STRICT_RETRY_INSTRUCTION,
    format_discovery_prompt,
    format_evidence_block,
)
from src.rag.stratified import RetrievalResult, StratifiedRetriever, build_stratified_retriever


def _citation_for(chunk: ChunkRecord) -> Citation:
    """Build a citation from indexed metadata; quote is always the stored text."""
    return Citation(
        doc_id=chunk.doc_id,
        chunk_id=chunk.chunk_id,
        source_platform=chunk.source_platform,
        city=chunk.city,
        service_category=chunk.service_category,
        source_url=chunk.source_url,
        author=chunk.author,
        quote=chunk.text,
        rating=chunk.rating,
        churn_signal=chunk.behavioral_signals.churn_signal,
        unmet_need=chunk.behavioral_signals.unmet_need,
        post_service_expectation=chunk.behavioral_signals.post_service_expectation,
        offline_alternative_mentioned=chunk.behavioral_signals.offline_alternative_mentioned,
    )


def _validate_draft(
    draft: AnalystDraft, chunks_by_id: dict[str, ChunkRecord]
) -> tuple[list[Claim], list[str]]:
    """Convert a draft to claims, rejecting uncited or ungrounded ones."""
    errors: list[str] = []
    claims: list[Claim] = []
    used_chunk_ids: set[str] = set()

    for index, raw in enumerate(draft.claims, start=1):
        if not raw.statement.strip():
            errors.append(f"claim {index} has an empty statement")
            continue
        if not raw.chunk_ids:
            errors.append(f"claim {index} has no citation")
            continue

        citations: list[Citation] = []
        for chunk_id in raw.chunk_ids:
            chunk = chunks_by_id.get(chunk_id)
            if chunk is None:
                errors.append(f"claim {index} cites unknown chunk_id '{chunk_id}'")
                continue
            if not is_customer_chunk(chunk):
                errors.append(
                    f"claim {index} cites non-customer chunk '{chunk_id}' "
                    f"({chunk.source_platform})"
                )
                continue
            if raw.quote is not None and raw.quote != chunk.text:
                errors.append(f"claim {index} quote is not verbatim for '{chunk_id}'")
                continue
            if chunk_id in used_chunk_ids:
                errors.append(f"claim {index} reuses citation '{chunk_id}'")
                continue
            used_chunk_ids.add(chunk_id)
            citations.append(_citation_for(chunk))

        if citations:
            claims.append(
                Claim(
                    statement=raw.statement,
                    citations=citations,
                    observation_status=(
                        raw.observation_status
                        if raw.observation_status in {"observed", "inferred"}
                        else "observed"
                    ),
                )
            )

    if not claims:
        errors.append("no valid cited claims in answer")
    return claims, errors


class DiscoveryRunner:
    """Runs a structured workflow per question with citation validation."""

    def __init__(
        self,
        retriever: StratifiedRetriever | None = None,
        analyst: Analyst | None = None,
        settings: Settings | None = None,
        min_claims: int = 2,
        max_attempts: int = 2,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever or build_stratified_retriever(self.settings)
        self.analyst = analyst or OfflineAnalyst()
        self.min_claims = max(1, min_claims)
        self.max_attempts = max(1, max_attempts)

    def run_question(
        self,
        question_id: str,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> Insight:
        spec = get_question_spec(question_id)
        metadata_filters, unavailable_filters = split_filters(question_id, filters)

        retrieval: RetrievalResult = self.retriever.retrieve(
            spec.retrieval_query, metadata_filters, top_k
        )
        chunks = retrieval.chunks
        chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        prompt = format_discovery_prompt(
            spec.text,
            format_evidence_block(chunks, retrieval.scores),
            retrieval.gaps,
            filters or {},
        )

        rejected: list[str] = []
        valid_claims: list[Claim] | None = None
        draft: AnalystDraft | None = None

        for attempt in range(self.max_attempts):
            attempt_prompt = (
                prompt
                if attempt == 0
                else f"{prompt}\n\n{STRICT_RETRY_INSTRUCTION}"
            )
            draft = self.analyst.analyze(
                spec=spec,
                evidence=chunks,
                scores=retrieval.scores,
                gaps=retrieval.gaps,
                filters=filters or {},
                prompt=attempt_prompt,
                strict=attempt > 0,
            )
            claims, errors = _validate_draft(draft, chunks_by_id)
            if len(claims) < self.min_claims:
                errors.append(
                    f"only {len(claims)} cited claim(s); need {self.min_claims}"
                )
            if not errors:
                valid_claims = claims
                break
            rejected.append(f"attempt {attempt + 1}: " + "; ".join(errors))

        claims = valid_claims or []
        for claim in claims:
            supporting = [
                chunks_by_id[citation.chunk_id]
                for citation in claim.citations
                if citation.chunk_id in chunks_by_id
            ]
            # The runner owns this label so an analyst cannot promote an
            # inferred silent-churner statement into observed evidence.
            claim.observation_status = classify_observation(
                claim.statement, supporting
            )

        status = "answered" if valid_claims else "insufficient_evidence"
        gap_report = build_gap_report(
            retrieval, chunks, unavailable_filters, claims
        )
        gaps = gap_report.gaps
        if status == "insufficient_evidence":
            gaps.append(
                f"no answer passed citation validation after {self.max_attempts} "
                "attempt(s); marked insufficient_evidence"
            )

        answer = draft.answer if draft is not None else ""
        if status == "insufficient_evidence":
            answer = (
                "Insufficient evidence: the retrieved chunks did not support "
                f"a grounded answer for {spec.id}."
            )

        evidence_distribution = dict(retrieval.evidence_distribution)
        evidence_distribution["unavailable_filters"] = list(unavailable_filters)

        citations = [
            citation for claim in claims for citation in claim.citations
        ]
        return Insight(
            question_id=spec.id,
            question=spec.text,
            segment_filters=dict(filters or {}),
            answer=answer,
            claims=claims,
            citations=citations,
            evidence_distribution=evidence_distribution,
            observability_gaps=gaps,
            rejected_answers=rejected,
            status=status,
        )

    def run_all(
        self,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
        question_ids: Sequence[str] | None = None,
    ) -> list[Insight]:
        """Run every workflow (or a selected subset) in PRD order."""
        ids = list(question_ids) if question_ids is not None else list(QUESTION_SPECS)
        return [self.run_question(qid, filters, top_k) for qid in ids]


def build_discovery_runner(
    settings: Settings | None = None, analyst: Analyst | None = None
) -> DiscoveryRunner:
    """Construct a runner over the local stores configured in .env."""
    config = settings or get_settings()
    return DiscoveryRunner(
        retriever=build_stratified_retriever(config),
        analyst=analyst or OfflineAnalyst(),
        settings=config,
    )
