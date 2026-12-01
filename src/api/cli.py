"""Phase 7 CLI — local equivalent of the FastAPI endpoints.

Every command delegates to :mod:`src.api.services`, so the CLI and HTTP API
share ingestion, analysis, ranking, evaluation and reporting behavior (ADR-2).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.analysis.analyst import build_analyst
from src.api import services
from src.config import PROJECT_ROOT, get_settings
from src.ingestion.export import export_chunks_to_text
from src.rag.stratified import build_stratified_retriever
from src.analysis.questions import QUESTION_SPECS


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="discovery-engine")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Load and normalize the local corpus")
    ingest.add_argument(
        "--corpus-dir",
        default=None,
        help="Override CORPUS_DIR (default: docs/ from settings)",
    )
    ingest.add_argument(
        "--json-report",
        action="store_true",
        help="Print the full ingestion report as JSON",
    )

    export_chunks = subparsers.add_parser(
        "export-chunks",
        help="Write indexed chunks and embeddings to data/*.txt",
    )
    export_chunks.add_argument(
        "--output-dir",
        default=None,
        help="Destination directory (default: data/ in the project root)",
    )
    export_chunks.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Export only the first N chunks (default: all)",
    )

    analyze = subparsers.add_parser(
        "analyze", help="Run grounded discovery workflows"
    )
    analyze.add_argument(
        "--dry-run",
        action="store_true",
        help="Use the deterministic offline analyst; no provider credentials needed",
    )
    analyze.add_argument(
        "--question",
        default="all",
        choices=["all", *QUESTION_SPECS],
        help="Run one question id or all eight (default: all)",
    )
    analyze.add_argument("--top-k", type=int, default=None, help="Retrieval top-k")
    for filter_name in (
        "city",
        "service_category",
        "household_type",
        "acquisition_channel",
    ):
        analyze.add_argument(f"--{filter_name.replace('_', '-')}", default=None)
    analyze.add_argument(
        "--opportunities",
        action="store_true",
        help="Also cluster, quantify and rank customer-side opportunities",
    )
    analyze.add_argument(
        "--candidate-idea",
        action="append",
        default=[],
        help="Screen a candidate idea through the constraint gate (repeatable)",
    )
    analyze.add_argument(
        "--json-report",
        action="store_true",
        help="Print the full AnalyzeResponse JSON (usable by export/report --input)",
    )

    evaluate = subparsers.add_parser(
        "eval", help="Run the golden-set evaluation harness"
    )
    evaluate.add_argument(
        "--min-recall",
        type=float,
        default=0.8,
        help="Minimum mean golden-evidence recall gate (default: 0.8)",
    )
    evaluate.add_argument(
        "--report",
        default=None,
        help="Output report path (default: eval/report.json)",
    )

    export = subparsers.add_parser(
        "export", help="Write a CSV for the latest (or selected) analysis run"
    )
    export.add_argument(
        "--type",
        required=True,
        choices=["insights", "opportunities", "evidence_log", "all"],
        help="'all' writes the three CSVs into --output (or data/exports/)",
    )
    export.add_argument("--run-id", default=None)
    export.add_argument(
        "--input",
        default=None,
        help="Load an AnalyzeResponse JSON produced by 'analyze --json-report'",
    )
    export.add_argument("--output", default=None, help="Destination CSV path")
    export.add_argument(
        "--bom",
        action="store_true",
        help="Prefix the CSV with a UTF-8 BOM for Excel compatibility",
    )
    export.add_argument(
        "--dry-run",
        action="store_true",
        help="Use the offline analyst when no prior run exists",
    )
    export.add_argument(
        "--question",
        default="all",
        choices=["all", *QUESTION_SPECS],
        help="Question scope when a fresh offline run is needed",
    )

    report = subparsers.add_parser(
        "report", help="Render the Gmail-ready discovery summary payload"
    )
    report.add_argument(
        "--format",
        choices=["html", "markdown"],
        default="html",
        help="Payload format (default: html)",
    )
    report.add_argument("--run-id", default=None)
    report.add_argument("--input", default=None)
    report.add_argument("--output", default=None, help="Write the body to this file")
    report.add_argument("--dry-run", action="store_true")
    report.add_argument(
        "--question",
        default="all",
        choices=["all", *QUESTION_SPECS],
    )

    return parser


def _print_ingest(response: Any) -> None:
    print(f"Files seen:    {response.files_seen}")
    print(
        f"Records:       {response.records_indexed} indexed, "
        f"{response.records_skipped} skipped"
    )
    print(f"Chunks:        {response.chunks_indexed}")
    print(f"Quote-less:    {response.quote_less_count}")
    print(f"Platforms:     {response.chunks_by_platform}")
    print(f"Gaps:          {response.coverage_gaps}")
    print(f"Indexed:       {response.indexed} chunks")
    print(
        "Stores:        "
        f"vector={response.vector_count}, metadata={response.metadata_count}, "
        f"bm25={response.bm25_documents}"
    )
    print(f"Errors:        {len(response.errors)}")
    for error in response.errors:
        print(f"  - {error.source_file}: {error.message}")


def _print_analyze(response: Any, *, dry_run: bool, settings: Any) -> None:
    if dry_run:
        mode = "offline dry run"
    elif settings.llm_provider == "groq":
        mode = "groq analyst (offline fallback on error)"
    else:
        mode = "offline analyst"
    print(f"Mode: {mode}")
    if response.analyst_error:
        print(f"Provider fallback: {response.analyst_error}")
    for insight in response.insights:
        print(
            f"{insight.question_id}: {insight.status} | "
            f"claims={len(insight.claims)} citations={len(insight.citations)}"
        )
        print(f"  Q: {insight.question}")
        for claim in insight.claims:
            print(f"  - [{claim.observation_status}] {claim.statement}")
            for citation in claim.citations:
                print(
                    f"      {citation.doc_id} | {citation.source_platform} | "
                    f"{citation.city} | {citation.service_category}"
                )
        for gap in insight.observability_gaps:
            print(f"  GAP: {gap}")
    print(f"Evidence log entries: {len(response.evidence_log)}")
    if response.opportunities or response.rejected_ideas:
        print(
            f"Themes: {len(response.themes)} | "
            f"Opportunities: {len(response.opportunities)} | "
            f"Rejected ideas: {len(response.rejected_ideas)}"
        )
    for opportunity in response.opportunities:
        print(
            f"  #{opportunity.rank} {opportunity.opportunity_id}: "
            f"{opportunity.title} | alignment={opportunity.alignment:.2f} "
            f"severity={opportunity.severity:.2f} "
            f"share={opportunity.share:.1%}"
        )
        print(
            f"      citations={len(opportunity.citations)} | {opportunity.rationale}"
        )
    for rejection in response.rejected_ideas:
        print(
            f"  REJECTED {rejection.idea_id}: {rejection.idea[:80]} | "
            f"reasons={rejection.reasons}"
        )


def _resolve_response(args: argparse.Namespace, settings: Any) -> Any:
    """Find a run for export/report, analyzing offline as a last resort."""
    if args.input:
        response = services.load_run(args.input)
        services.register_response(response)
        return response
    if args.run_id:
        return services.get_run(args.run_id).response
    try:
        return services.get_run().response
    except services.RunNotFoundError:
        print("No prior run found; running an offline analysis.")
        return services.analyze(
            question_id=args.question,
            include_opportunities=True,
            dry_run=True,
            settings=settings,
        )


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "ingest":
        response = services.ingest_corpus(corpus_dir=args.corpus_dir)
        if args.json_report:
            print(response.model_dump_json(indent=2))
        else:
            _print_ingest(response)
        return 0 if not response.errors else 1

    if args.command == "export-chunks":
        settings = get_settings()
        result = export_chunks_to_text(
            settings=settings,
            output_dir=args.output_dir,
            limit=args.limit,
        )
        print(f"Chunks: {result.chunks_file} ({result.chunks_written})")
        print(
            f"Embeddings: {result.embeddings_file} "
            f"({result.embeddings_written}, dim={result.embedding_dim})"
        )
        if result.missing_embeddings:
            print(f"Missing embeddings: {len(result.missing_embeddings)}")
            for chunk_id in result.missing_embeddings[:10]:
                print(f"  - {chunk_id}")
            return 1
        return 0

    if args.command == "analyze":
        settings = get_settings()
        analyst = build_analyst(settings, force_offline=args.dry_run)
        retriever = build_stratified_retriever(settings)
        filters = {
            name: value
            for name in (
                "city",
                "service_category",
                "household_type",
                "acquisition_channel",
            )
            if (value := getattr(args, name)) not in (None, "")
        }
        response = services.analyze(
            question_id=args.question,
            filters=filters,
            top_k=args.top_k,
            include_opportunities=args.opportunities,
            dry_run=args.dry_run,
            candidate_ideas=args.candidate_idea,
            settings=settings,
            retriever=retriever,
            analyst=analyst,
        )
        if response.evidence_log_error:
            print(f"Evidence log validation failed: {response.evidence_log_error}")
            return 1
        if args.json_report:
            print(response.model_dump_json(indent=2))
        else:
            _print_analyze(response, dry_run=args.dry_run, settings=settings)
        return 0

    if args.command == "eval":
        result = services.run_evaluation(
            min_recall=args.min_recall, report_path=args.report
        )
        report = result.report
        print(f"Report: {result.report_path}")
        groundedness = report.get("groundedness", {})
        retrieval = report.get("retrieval", {})
        print(
            "Groundedness: "
            f"claims={groundedness.get('claims', 0)} "
            f"fabricated_quotes={groundedness.get('fabricated_quotes', 0)} "
            f"ungrounded_claims={groundedness.get('ungrounded_claims', 0)}"
        )
        print(f"Retrieval mean recall: {retrieval.get('mean_recall', 0.0):.4f}")
        gates = report.get("gates", {})
        print(
            "Gates: "
            + ", ".join(
                f"{name}={'PASS' if value else 'FAIL'}"
                for name, value in gates.items()
            )
        )
        print(f"Evaluation: {'PASS' if result.passed else 'FAIL'}")
        return 0 if result.passed else 1

    if args.command == "export":
        from src.api.exporters import (
            export_evidence_log,
            export_insights,
            export_opportunities,
        )

        response = _resolve_response(args, get_settings())
        export_types = (
            ["insights", "opportunities", "evidence_log"]
            if args.type == "all"
            else [args.type]
        )
        output_dir = (
            Path(args.output).resolve()
            if args.output
            else PROJECT_ROOT / "data" / "exports"
        )
        written: list[str] = []
        for export_type in export_types:
            if export_type == "insights":
                content = export_insights(response.insights, bom=args.bom)
            elif export_type == "opportunities":
                content = export_opportunities(
                    response.opportunities, response.rejected_ideas, bom=args.bom
                )
            else:
                content = export_evidence_log(response.evidence_log, bom=args.bom)
            target = (
                output_dir / f"{export_type}.csv"
                if args.type == "all"
                else (output_dir if args.output else output_dir / f"{export_type}.csv")
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            written.append(f"{target} ({len(content)} bytes)")
        for line in written:
            print(f"Wrote: {line}")
        return 0

    if args.command == "report":
        response = _resolve_response(args, get_settings())
        result = services.build_report(response, format=args.format)
        if args.output:
            target = Path(args.output).resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(result.body, encoding="utf-8")
            print(f"Subject: {result.subject}")
            print(f"Wrote: {target} ({len(result.body)} bytes)")
        else:
            print(f"Subject: {result.subject}")
            print(result.body)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
