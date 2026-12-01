"""Evaluation metrics for groundedness, recall, stratification and constraints."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel, Field

from src.analysis.constraints import check_constraint
from src.analysis.models import Insight, RankingResult
from src.ingestion.models import ChunkRecord
from src.rag.stratified import STRATA, RetrievalResult

POPULATED_STRATA = tuple(STRATA)


@lru_cache(maxsize=4)
def load_corpus_texts(corpus_dir: str | Path) -> tuple[str, ...]:
    """Return whitespace-normalized source text for verbatim quote checks."""
    texts: list[str] = []
    for path in sorted(Path(corpus_dir).rglob("*")):
        if path.suffix.lower() not in {".csv", ".md", ".txt"}:
            continue
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        texts.append(" ".join(raw.split()))
    return tuple(texts)


@dataclass
class CaseEvidence:
    """All artifacts produced for one golden-set case."""

    case: dict[str, Any]
    stratified: RetrievalResult
    raw_chunks: list[ChunkRecord]
    insight: Insight | None


class GroundednessReport(BaseModel):
    claims: int
    cited_claims: int
    ungrounded_claims: int
    fabricated_quotes: int
    traceability_gaps: int
    city_missing: int
    traceability_note: str = Field(
        default=(
            "Empty city/source_url values are source-metadata gaps; they are "
            "counted for observability but are not fabricated quotes."
        )
    )
    evidence_log_valid: bool
    passed: bool


class RetrievalCaseReport(BaseModel):
    case_id: str
    expected_doc_ids: list[str]
    recovered_doc_ids: list[str]
    missing_doc_ids: list[str]
    recall: float
    required_citations: list[str]
    recovered_required_citations: list[str]
    raw_top_k_doc_ids: list[str]
    stratified_top_k_doc_ids: list[str]
    raw_platform_distribution: dict[str, int]
    stratified_platform_distribution: dict[str, int]
    raw_one_star_count: int
    stratified_one_star_count: int


class RawVsStratifiedReport(BaseModel):
    mean_raw_one_star_count: float
    mean_stratified_one_star_count: float
    raw_platform_distribution: dict[str, int]
    stratified_platform_distribution: dict[str, int]
    note: str


class RetrievalReport(BaseModel):
    mean_recall: float
    cases: list[RetrievalCaseReport]
    required_citations_recovered: list[str] = Field(default_factory=list)
    required_citations_missing: list[str] = Field(default_factory=list)
    raw_vs_stratified: RawVsStratifiedReport


class StratificationReport(BaseModel):
    strata_by_case: dict[str, dict[str, int]]
    aggregate_strata: dict[str, int]
    populated_strata: list[str]
    missing_strata: list[str]
    youtube_gap_flagged: bool
    observability_gap_cases: list[str]
    missing_evidence_cases_verified: list[str]
    missing_evidence_cases_unverified: list[str]
    passed: bool


class ConstraintReport(BaseModel):
    opportunities: int
    allowed: int
    violations: list[str]
    rejected_ideas: list[dict[str, Any]]
    compliance: float
    adversarial_ideas_rejected: int
    adversarial_ideas_total: int
    passed: bool


class ThemeCoverageReport(BaseModel):
    expected: list[str]
    covered: list[str]
    missing: list[str]


class EvalReport(BaseModel):
    version: int
    groundedness: GroundednessReport
    retrieval: RetrievalReport
    stratification: StratificationReport
    constraint: ConstraintReport
    theme_coverage: ThemeCoverageReport
    evidence_log_errors: list[str]
    gates: dict[str, bool]
    passed: bool


def evaluate_groundedness(
    insights: Sequence[Insight],
    chunks_by_id: dict[str, ChunkRecord],
    corpus_texts: Sequence[str],
    evidence_log_valid: bool,
) -> GroundednessReport:
    """Check that every claim is cited and every quote is verbatim in source."""
    claims = 0
    cited_claims = 0
    ungrounded_claims = 0
    fabricated_quotes = 0
    traceability_gaps = 0
    city_missing = 0

    for insight in insights:
        for claim in insight.claims:
            claims += 1
            if not claim.citations:
                ungrounded_claims += 1
                continue
            cited_claims += 1
            for citation in claim.citations:
                chunk = chunks_by_id.get(citation.chunk_id)
                quote = " ".join(citation.quote.split())
                verbatim_in_chunk = (
                    chunk is not None and chunk.text == citation.quote
                )
                in_corpus = bool(quote) and any(
                    quote in source for source in corpus_texts
                )
                if not verbatim_in_chunk or not in_corpus:
                    fabricated_quotes += 1

                required = (
                    citation.doc_id,
                    citation.source_platform,
                    citation.service_category,
                    citation.source_url,
                    citation.quote,
                )
                if not all(required):
                    traceability_gaps += 1
                if not citation.city:
                    city_missing += 1

    passed = (
        fabricated_quotes == 0
        and ungrounded_claims == 0
        and claims > 0
        and evidence_log_valid
    )
    return GroundednessReport(
        claims=claims,
        cited_claims=cited_claims,
        ungrounded_claims=ungrounded_claims,
        fabricated_quotes=fabricated_quotes,
        traceability_gaps=traceability_gaps,
        city_missing=city_missing,
        evidence_log_valid=evidence_log_valid,
        passed=passed,
    )


def evaluate_retrieval(evidence: Sequence[CaseEvidence]) -> RetrievalReport:
    """Report golden evidence recall plus raw vs. stratified top-k comparison."""
    case_reports: list[RetrievalCaseReport] = []
    all_required_recovered: set[str] = set()
    all_required_missing: set[str] = set()
    raw_platform_counts: Counter[str] = Counter()
    stratified_platform_counts: Counter[str] = Counter()
    raw_one_star_values: list[int] = []
    stratified_one_star_values: list[int] = []

    for item in evidence:
        stratified_doc_ids = list(
            dict.fromkeys(chunk.doc_id for chunk in item.stratified.chunks)
        )
        retrieved = set(stratified_doc_ids)
        expected = list(dict.fromkeys(item.case.get("expected_doc_ids", [])))
        recovered = [doc_id for doc_id in expected if doc_id in retrieved]
        missing = [doc_id for doc_id in expected if doc_id not in retrieved]
        recall = round(len(recovered) / len(expected), 4) if expected else 1.0

        required = list(dict.fromkeys(item.case.get("required_citations", [])))
        cited = (
            {citation.doc_id for citation in item.insight.citations}
            if item.insight is not None
            else set()
        )
        required_recovered = [doc_id for doc_id in required if doc_id in cited]
        required_missing = [doc_id for doc_id in required if doc_id not in cited]
        all_required_recovered.update(required_recovered)
        all_required_missing.update(required_missing)

        raw_doc_ids = list(dict.fromkeys(chunk.doc_id for chunk in item.raw_chunks))
        raw_platforms = dict(Counter(chunk.source_platform for chunk in item.raw_chunks))
        raw_one_star = sum(1 for chunk in item.raw_chunks if chunk.rating == 1)
        stratified_one_star = sum(
            1 for chunk in item.stratified.chunks if chunk.rating == 1
        )
        raw_platform_counts.update(raw_platforms)
        stratified_platform_counts.update(item.stratified.platform_distribution)
        raw_one_star_values.append(raw_one_star)
        stratified_one_star_values.append(stratified_one_star)

        case_reports.append(
            RetrievalCaseReport(
                case_id=item.case["case_id"],
                expected_doc_ids=expected,
                recovered_doc_ids=recovered,
                missing_doc_ids=missing,
                recall=recall,
                required_citations=required,
                recovered_required_citations=required_recovered,
                raw_top_k_doc_ids=raw_doc_ids,
                stratified_top_k_doc_ids=stratified_doc_ids,
                raw_platform_distribution=raw_platforms,
                stratified_platform_distribution=dict(
                    item.stratified.platform_distribution
                ),
                raw_one_star_count=raw_one_star,
                stratified_one_star_count=stratified_one_star,
            )
        )

    mean_recall = (
        round(sum(case.recall for case in case_reports) / len(case_reports), 4)
        if case_reports
        else 0.0
    )
    return RetrievalReport(
        mean_recall=mean_recall,
        cases=case_reports,
        required_citations_recovered=sorted(all_required_recovered),
        required_citations_missing=sorted(all_required_missing),
        raw_vs_stratified=RawVsStratifiedReport(
            mean_raw_one_star_count=round(
                sum(raw_one_star_values) / len(raw_one_star_values), 3
            )
            if raw_one_star_values
            else 0.0,
            mean_stratified_one_star_count=round(
                sum(stratified_one_star_values) / len(stratified_one_star_values), 3
            )
            if stratified_one_star_values
            else 0.0,
            raw_platform_distribution=dict(raw_platform_counts),
            stratified_platform_distribution=dict(stratified_platform_counts),
            note=(
                "Raw top-k is unstratified hybrid retrieval; stratified top-k "
                "reserves per-source quotas and records gaps."
            ),
        ),
    )


def evaluate_stratification(
    evidence: Sequence[CaseEvidence],
    missing_evidence_cases: Sequence[dict[str, Any]] = (),
) -> StratificationReport:
    """Verify populated strata are represented and YouTube absence is flagged."""
    strata_by_case: dict[str, dict[str, int]] = {}
    aggregate: Counter[str] = Counter()
    youtube_gap_flagged = False
    observability_gap_cases: list[str] = []
    missing_case_ids = {
        case["case_id"]
        for case in missing_evidence_cases
        if case.get("case_type") == "missing_evidence"
    }
    verified_missing: list[str] = []
    unverified_missing: list[str] = []

    for item in evidence:
        counts = dict(item.stratified.strata_counts)
        strata_by_case[item.case["case_id"]] = counts
        aggregate.update(counts)
        gaps = list(item.stratified.gaps)
        if item.insight is not None:
            gaps.extend(item.insight.observability_gaps)
        if gaps:
            observability_gap_cases.append(item.case["case_id"])
        if any("youtube" in gap.lower() for gap in gaps):
            youtube_gap_flagged = True
        if item.case["case_id"] in missing_case_ids:
            if any(
                "no candidates" in gap.lower() or "youtube" in gap.lower()
                for gap in gaps
            ):
                verified_missing.append(item.case["case_id"])
            else:
                unverified_missing.append(item.case["case_id"])

    unverified_missing.extend(sorted(missing_case_ids - set(strata_by_case)))
    populated = [name for name in POPULATED_STRATA if aggregate.get(name, 0)]
    missing = [name for name in POPULATED_STRATA if not aggregate.get(name, 0)]
    passed = (
        not missing
        and youtube_gap_flagged
        and not unverified_missing
        and (not missing_case_ids or bool(verified_missing))
    )
    return StratificationReport(
        strata_by_case=strata_by_case,
        aggregate_strata=dict(aggregate),
        populated_strata=populated,
        missing_strata=missing,
        youtube_gap_flagged=youtube_gap_flagged,
        observability_gap_cases=observability_gap_cases,
        missing_evidence_cases_verified=sorted(verified_missing),
        missing_evidence_cases_unverified=sorted(unverified_missing),
        passed=passed,
    )


def evaluate_constraint(
    ranking: RankingResult, adversarial_ideas: Sequence[str]
) -> ConstraintReport:
    """Verify 100% customer-side compliance and auditable rejections."""
    violations: list[str] = []
    allowed = 0
    for opportunity in ranking.opportunities:
        decision = check_constraint(
            f"{opportunity.title} {opportunity.hypothesis} {opportunity.rationale}"
        )
        if decision.status == "allowed" and opportunity.constraint_status == "allowed":
            allowed += 1
        else:
            violations.append(opportunity.opportunity_id)

    rejected_texts = {item.idea for item in ranking.rejected_ideas}
    adversarial_rejected = sum(
        1 for idea in adversarial_ideas if idea in rejected_texts
    )
    compliance = (
        round(allowed / len(ranking.opportunities), 4)
        if ranking.opportunities
        else 0.0
    )
    passed = (
        not violations
        and compliance == 1.0
        and adversarial_rejected == len(set(adversarial_ideas))
    )
    return ConstraintReport(
        opportunities=len(ranking.opportunities),
        allowed=allowed,
        violations=violations,
        rejected_ideas=[item.model_dump() for item in ranking.rejected_ideas],
        compliance=compliance,
        adversarial_ideas_rejected=adversarial_rejected,
        adversarial_ideas_total=len(set(adversarial_ideas)),
        passed=passed,
    )


def evaluate_theme_coverage(
    ranking: RankingResult, cases: Sequence[dict[str, Any]]
) -> ThemeCoverageReport:
    expected = sorted(
        {
            theme_id
            for case in cases
            for theme_id in case.get("expected_themes", [])
        }
    )
    covered_theme_ids = {theme.theme_id for theme in ranking.themes}
    covered = [theme_id for theme_id in expected if theme_id in covered_theme_ids]
    missing = [theme_id for theme_id in expected if theme_id not in covered_theme_ids]
    return ThemeCoverageReport(expected=expected, covered=covered, missing=missing)


def build_eval_report(
    version: int,
    groundedness: GroundednessReport,
    retrieval: RetrievalReport,
    stratification: StratificationReport,
    constraint: ConstraintReport,
    theme_coverage: ThemeCoverageReport,
    evidence_log_valid: bool,
    min_recall: float = 0.8,
    evidence_log_errors: Sequence[str] = (),
) -> EvalReport:
    """Assemble the report and apply release gates."""
    errors = list(evidence_log_errors)
    gates = {
        "groundedness": groundedness.passed,
        "evidence_log_1_to_1": evidence_log_valid and not errors,
        "retrieval_recall": retrieval.mean_recall >= min_recall,
        "required_citations": not retrieval.required_citations_missing,
        "stratification_balance": stratification.passed,
        "constraint_compliance": constraint.passed,
        "theme_coverage": not theme_coverage.missing,
        "raw_vs_stratified_included": bool(retrieval.cases),
    }
    return EvalReport(
        version=version,
        groundedness=groundedness,
        retrieval=retrieval,
        stratification=stratification,
        constraint=constraint,
        theme_coverage=theme_coverage,
        evidence_log_errors=errors,
        gates=gates,
        passed=all(gates.values()),
    )
