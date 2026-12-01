"""Automated golden-set evaluation for the grounded discovery engine.

Usage (from the repository root)::

    python -m eval.run_eval

The harness retrieves each curated case with both raw and stratified top-k,
runs the engine's discovery workflow for grounded insights, ranks
opportunities through the real constraint gate, and writes ``eval/report.json``
with groundedness, recall, stratification and constraint metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.analysis.evidence_log import EvidenceLedgerError, EvidenceLog
from src.analysis.gaps import is_customer_chunk
from src.analysis.models import Insight
from src.analysis.ranker import RankingResult, build_opportunities
from src.analysis.runner import DiscoveryRunner, build_discovery_runner
from src.config import Settings, get_settings
from src.rag.sqlite_meta import SQLiteMetaStore
from src.rag.stratified import RetrievalResult, StratifiedRetriever, build_stratified_retriever

from eval.metrics import (
    CaseEvidence,
    EvalReport,
    build_eval_report,
    evaluate_constraint,
    evaluate_groundedness,
    evaluate_retrieval,
    evaluate_stratification,
    evaluate_theme_coverage,
    load_corpus_texts,
)

DEFAULT_GOLDEN_PATH = Path(__file__).with_name("golden_set.json")
DEFAULT_REPORT_PATH = Path(__file__).with_name("report.json")
RUN_ID = "golden-eval"


def load_golden_set(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the curated golden set."""
    target = Path(path) if path is not None else DEFAULT_GOLDEN_PATH
    payload = json.loads(target.read_text(encoding="utf-8"))
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"golden set '{target}' has no cases")
    for index, case in enumerate(cases, start=1):
        missing = [
            field
            for field in ("case_id", "question_id", "query")
            if not case.get(field)
        ]
        if missing:
            raise ValueError(f"golden case {index} is missing {missing}")
    return payload


def _case_filter_key(case: Mapping[str, Any]) -> tuple[str, str]:
    """Identify a unique runner call: question id plus its segment filters."""
    filters = case.get("filters") or {}
    return (
        str(case["question_id"]),
        json.dumps(filters, sort_keys=True, default=str),
    )


def _retrieval_filters(case: Mapping[str, Any]) -> dict[str, Any]:
    """Case-specific retrieval filters override workflow segment filters."""
    filters = case.get("retrieval_filters")
    return dict(filters) if filters is not None else dict(case.get("filters") or {})


def run_eval(
    *,
    golden: Mapping[str, Any] | None = None,
    settings: Settings | None = None,
    retriever: StratifiedRetriever | None = None,
    runner: DiscoveryRunner | None = None,
    output_path: str | Path | None = None,
    min_recall: float = 0.8,
) -> EvalReport:
    """Run the golden set against the engine and write a JSON report."""
    config = settings or get_settings()
    golden_set = dict(golden) if golden is not None else load_golden_set()
    cases: list[dict[str, Any]] = list(golden_set.get("cases", []))
    top_k = int(golden_set.get("top_k") or config.top_k)

    active_retriever = retriever or build_stratified_retriever(config)
    active_runner = runner or build_discovery_runner(config)

    metadata = SQLiteMetaStore(config.meta_db)
    chunks_by_id = {
        chunk_id: chunk
        for chunk_id in metadata.all_ids()
        if (chunk := metadata.get(chunk_id)) is not None
    }

    case_evidence: list[CaseEvidence] = []
    insights_by_key: dict[tuple[str, str], Insight] = {}
    insights: list[Insight] = []
    candidate_ideas: list[str] = []

    for case in cases:
        result: RetrievalResult = active_retriever.retrieve(
            str(case["query"]), _retrieval_filters(case), top_k
        )
        raw_chunks = [
            chunks_by_id[chunk_id]
            for chunk_id in result.raw_top_k
            if chunk_id in chunks_by_id
        ]

        insight: Insight | None = None
        if case.get("case_type") != "missing_evidence":
            key = _case_filter_key(case)
            if key not in insights_by_key:
                insights_by_key[key] = active_runner.run_question(
                    str(case["question_id"]),
                    dict(case.get("filters") or {}),
                    top_k,
                )
                insights.append(insights_by_key[key])
            insight = insights_by_key[key]

        case_evidence.append(
            CaseEvidence(
                case=case,
                stratified=result,
                raw_chunks=raw_chunks,
                insight=insight,
            )
        )
        candidate_ideas.extend(str(idea) for idea in case.get("candidate_ideas", []))

    reviewed_chunks = [
        chunk for chunk in chunks_by_id.values() if is_customer_chunk(chunk)
    ]
    ranking: RankingResult = build_opportunities(
        insights,
        reviewed_chunks=reviewed_chunks,
        candidate_ideas=candidate_ideas,
    )

    evidence_log = EvidenceLog()
    evidence_log_errors: list[str] = []
    try:
        evidence_log.log_insights(insights, run_id=RUN_ID)
        evidence_log.log_themes(ranking.themes, insights, run_id=RUN_ID)
        evidence_log.log_scores(ranking.opportunities, insights, run_id=RUN_ID)
        evidence_log.log_rejections(ranking.rejected_ideas)
        evidence_log.validate(
            insights,
            ranking.themes,
            ranking.opportunities,
            ranking.rejected_ideas,
            run_id=RUN_ID,
        )
    except EvidenceLedgerError as exc:
        evidence_log_errors.append(str(exc))

    groundedness = evaluate_groundedness(
        insights,
        chunks_by_id,
        load_corpus_texts(config.corpus_dir),
        not evidence_log_errors,
    )
    retrieval = evaluate_retrieval(case_evidence)
    stratification = evaluate_stratification(case_evidence, cases)
    constraint = evaluate_constraint(ranking, candidate_ideas)
    theme_coverage = evaluate_theme_coverage(ranking, cases)

    report = build_eval_report(
        version=int(golden_set.get("version", 1)),
        groundedness=groundedness,
        retrieval=retrieval,
        stratification=stratification,
        constraint=constraint,
        theme_coverage=theme_coverage,
        evidence_log_valid=not evidence_log_errors,
        min_recall=min_recall,
        evidence_log_errors=evidence_log_errors,
    )

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    return report


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m eval.run_eval``."""
    parser = argparse.ArgumentParser(prog="eval")
    parser.add_argument(
        "--golden-set",
        default=None,
        help=f"Golden-set JSON path (default: {DEFAULT_GOLDEN_PATH})",
    )
    parser.add_argument(
        "--report",
        default=None,
        help=f"Output report path (default: {DEFAULT_REPORT_PATH})",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=0.8,
        help="Minimum mean golden-evidence recall gate (default: 0.8)",
    )
    args = parser.parse_args(argv)

    report_path = Path(args.report) if args.report else DEFAULT_REPORT_PATH
    try:
        golden = load_golden_set(args.golden_set)
        report = run_eval(
            golden=golden,
            output_path=report_path,
            min_recall=args.min_recall,
        )
    except (EvidenceLedgerError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Evaluation failed: {exc}")
        return 1

    print(f"Report: {report_path}")
    print(
        "Groundedness: "
        f"claims={report.groundedness.claims} "
        f"fabricated_quotes={report.groundedness.fabricated_quotes} "
        f"ungrounded_claims={report.groundedness.ungrounded_claims}"
    )
    print(
        f"Retrieval mean recall: {report.retrieval.mean_recall:.4f} | "
        f"missing required citations={len(report.retrieval.required_citations_missing)}"
    )
    print(
        "Stratification: "
        f"strata={report.stratification.aggregate_strata} | "
        f"youtube_gap_flagged={report.stratification.youtube_gap_flagged} | "
        f"missing_evidence_verified={report.stratification.missing_evidence_cases_verified}"
    )
    print(
        f"Constraint compliance: {report.constraint.compliance:.4f} | "
        f"adversarial ideas rejected="
        f"{report.constraint.adversarial_ideas_rejected}/"
        f"{report.constraint.adversarial_ideas_total}"
    )
    print(
        "Raw vs stratified top-k: "
        f"raw_one_star_mean={report.retrieval.raw_vs_stratified.mean_raw_one_star_count} "
        f"stratified_one_star_mean="
        f"{report.retrieval.raw_vs_stratified.mean_stratified_one_star_count}"
    )
    print("Gates: " + ", ".join(
        f"{name}={'PASS' if value else 'FAIL'}"
        for name, value in report.gates.items()
    ))
    print(f"Evaluation: {'PASS' if report.passed else 'FAIL'}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
