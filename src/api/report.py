"""Gmail-ready executive summary payload builders (PRD FR-7.2).

The engine only returns a subject and body. Delivery stays in n8n; no SMTP or
Gmail credentials are used here.
"""

from __future__ import annotations

import html
from typing import Any, Sequence

from src.analysis.questions import finding_title
from src.api.schemas import (
    AnalyzeResponse,
    CitationSchema,
    OpportunitySchema,
    ReportFormat,
    ReportResponse,
)

MAX_OPPORTUNITIES = 5
MAX_EVIDENCE = 5


def _subject(run: AnalyzeResponse) -> str:
    date = run.created_at.strftime("%Y-%m-%d")
    if len(run.insights) == 1:
        title = finding_title(run.insights[0].question_id)
        return f"Urban Company discovery report — {title} — {date}"
    answered = sum(1 for insight in run.insights if insight.status == "answered")
    return f"Urban Company discovery report — {answered} grounded findings — {date}"


def _quote_text(value: str, limit: int = 320) -> str:
    collapsed = " ".join(value.split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 3] + "..."


def _dedupe_citations(citations: Sequence[CitationSchema], limit: int | None = None) -> list[CitationSchema]:
    seen: set[str] = set()
    selected: list[CitationSchema] = []
    for citation in citations:
        key = f"{citation.doc_id}|{citation.chunk_id}|{citation.quote}"
        if key in seen:
            continue
        seen.add(key)
        selected.append(citation)
        if limit is not None and len(selected) >= limit:
            return selected
    return selected


def _top_evidence(
    opportunities: Sequence[OpportunitySchema], insights: Sequence[Any] = (), limit: int = MAX_EVIDENCE
) -> list[CitationSchema]:
    citations: list[CitationSchema] = []
    for opportunity in opportunities:
        citations.extend(opportunity.citations)
    if not citations:
        for insight in insights:
            citations.extend(getattr(insight, "citations", []) or [])
            for claim in getattr(insight, "claims", []) or []:
                citations.extend(getattr(claim, "citations", []) or [])
    return _dedupe_citations(citations, limit=limit)


def _distribution_rows(run: AnalyzeResponse) -> list[tuple[str, str, str]]:
    """Summarize per-finding evidence counts for the report body."""
    rows: list[tuple[str, str, str]] = []
    by_question = run.evidence_distribution.get("by_finding")
    if by_question is None:
        by_question = run.evidence_distribution.get("by_question", {})
    for question_id, distribution in (by_question or {}).items():
        counts = distribution.get("counts", {}) if isinstance(distribution, dict) else {}
        sources = ", ".join(
            f"{name}={count}" for name, count in sorted(counts.items())
        ) or "—"
        unavailable = (
            distribution.get("unavailable_filters", [])
            if isinstance(distribution, dict)
            else []
        )
        rows.append((finding_title(question_id), sources, ", ".join(unavailable) or "—"))
    return rows


def _source_link(url: str) -> str:
    value = str(url or "").strip()
    if value.startswith("http://") or value.startswith("https://"):
        return value
    return "Source link unavailable"


def _citation_location(citation: CitationSchema) -> str:
    return " / ".join(
        part
        for part in (
            citation.source_platform,
            citation.city or "unspecified",
            citation.service_category,
        )
        if part
    ) or "unspecified"



def _cluster_rows() -> list[tuple[str, str, str, str, str, str, str]]:
    try:
        from src.config import get_settings
        from src.ui.dashboard import build_dashboard_data
        data = build_dashboard_data(str(get_settings().meta_db))
    except Exception:
        return []
    rows = []
    for i, t in enumerate(data.themes[:7], start=1):
        rows.append((str(i), t.title, f"{t.impact_score:.1f}", f"{t.prevalence_pct:.1f}%", f"{t.dealbreaker_pct:.1f}%", f"{t.silent_churner_count:,}", _quote_text(t.example_quote, 160)))
    return rows

def _markdown(run: AnalyzeResponse) -> str:
    answered = sum(1 for insight in run.insights if insight.status == "answered")
    lines = [
        "# Urban Company - discovery report",
        "",
        f"**Run id:** `{run.run_id}`  ",
        f"**Generated:** {run.created_at.isoformat()}  ",
        f"**Analyst mode:** {run.provider_mode}  ",
        f"**Grounded answers:** {answered}/{len(run.insights)}  ",
        f"**Evidence entries:** {len(run.evidence_log)}",
    ]
    if run.evidence_log_error:
        lines += ["", f"**Evidence log warning:** {run.evidence_log_error}"]

    clusters = _cluster_rows()
    lines += ["", "## Top 7 problem clusters", ""]
    if clusters:
        lines += ["| # | Problem cluster | Impact | Prevalence | Dealbreaker | Silent churners | Sample quote |", "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
        for row in clusters:
            lines += ["| " + " | ".join(row) + " |"]
    else:
        lines.append("_Cluster summary unavailable._")

    lines += ["", "## Findings", ""]
    if run.insights:
        for insight in run.insights:
            lines += [
                f"### {finding_title(insight.question_id)}",
                "",
                insight.answer or "_No answer returned._",
                "",
                f"**Status:** {insight.status}  ",
                f"**Cited claims:** {len(insight.claims)}",
                "",
            ]
            if insight.observability_gaps:
                lines.append("**Observability gaps:**")
                lines += [f"- {gap}" for gap in insight.observability_gaps[:5]]
                lines.append("")
            if insight.claims:
                lines.append("**Claims and evidence:**")
                for index, claim in enumerate(insight.claims, start=1):
                    lines.append(f"- **Claim {index} [{claim.observation_status}]** {claim.statement}")
                    citations = _dedupe_citations(claim.citations)
                    if not citations:
                        lines.append("  - Source link unavailable")
                    for citation in citations:
                        lines.append(
                            f"  - \"{_quote_text(citation.quote)}\""
                        )
                        lines.append(
                            f"    - Source: {_source_link(citation.source_url)}"
                        )
                        lines.append(
                            f"    - Evidence: `{citation.doc_id}` · {_citation_location(citation)}"
                        )
                lines.append("")
    else:
        lines.append("_No grounded findings available._")

    lines += ["## Verbatim evidence (source links)", ""]
    evidence = _top_evidence(run.opportunities, run.insights, limit=MAX_EVIDENCE)
    if evidence:
        for citation in evidence:
            lines.append(f"- \"{_quote_text(citation.quote)}\"")
            lines.append(f"  - Source: {_source_link(citation.source_url)}")
            lines.append(f"  - Evidence: `{citation.doc_id}` · {_citation_location(citation)}")
    else:
        lines.append("_No grounded evidence available._")

    lines += ["", "## Evidence distribution", ""]
    distribution = _distribution_rows(run)
    if distribution:
        lines += [
            "| Finding | Platform counts | Unavailable filters |",
            "| --- | --- | --- |",
        ]
        lines += [
            f"| {finding} | {sources} | {unavailable} |"
            for finding, sources, unavailable in distribution
        ]
    else:
        lines.append("_No per-finding distribution available._")

    lines += ["", "## Observability gaps", ""]
    if run.observability_gaps:
        lines += [f"- {gap}" for gap in run.observability_gaps[:10]]
    else:
        lines.append("_None reported._")

    return "\n".join(lines)


def _table_cell(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _html(run: AnalyzeResponse) -> str:
    answered = sum(1 for insight in run.insights if insight.status == "answered")
    parts = [
        "<!doctype html><html><body>",
        "<h1>Urban Company - discovery report</h1>",
        "<ul>",
        f"<li><strong>Run id:</strong> {_table_cell(run.run_id)}</li>",
        f"<li><strong>Generated:</strong> {_table_cell(run.created_at.isoformat())}</li>",
        f"<li><strong>Analyst mode:</strong> {_table_cell(run.provider_mode)}</li>",
        f"<li><strong>Grounded answers:</strong> {answered}/{len(run.insights)}</li>",
        f"<li><strong>Evidence entries:</strong> {len(run.evidence_log)}</li>",
        "</ul>",
    ]
    if run.evidence_log_error:
        parts.append(f"<p><strong>Evidence log warning:</strong> {_table_cell(run.evidence_log_error)}</p>")

    clusters = _cluster_rows()
    parts.append("<h2>Top 7 problem clusters</h2>")
    if clusters:
        parts += ["<table border='1' cellpadding='6' cellspacing='0'>","<tr><th>#</th><th>Problem cluster</th><th>Impact</th><th>Prevalence</th><th>Dealbreaker</th><th>Silent churners</th><th>Sample quote</th></tr>"]
        for row in clusters:
            parts.append("<tr>" + "".join(f"<td>{_table_cell(v)}</td>" for v in row) + "</tr>")
        parts.append("</table>")
    else:
        parts.append("<p><em>Cluster summary unavailable.</em></p>")

    parts.append("<h2>Findings</h2>")
    if run.insights:
        for insight in run.insights:
            parts.append(f"<h3>{_table_cell(finding_title(insight.question_id))}</h3>")
            parts.append(f"<p>{_table_cell(insight.answer or 'No answer returned.')}</p>")
            parts.append(
                f"<p><strong>Status:</strong> {_table_cell(insight.status)}"
                f" &nbsp; <strong>Cited claims:</strong> {len(insight.claims)}</p>"
            )
            if insight.observability_gaps:
                parts.append("<p><strong>Observability gaps:</strong></p><ul>")
                for gap in insight.observability_gaps[:5]:
                    parts.append(f"<li>{_table_cell(gap)}</li>")
                parts.append("</ul>")
            if insight.claims:
                parts.append("<p><strong>Claims and evidence:</strong></p><ul>")
                for index, claim in enumerate(insight.claims, start=1):
                    parts.append(
                        f"<li><strong>Claim {index} [{_table_cell(claim.observation_status)}]</strong> "
                        f"{_table_cell(claim.statement)}"
                    )
                    citations = _dedupe_citations(claim.citations)
                    if not citations:
                        parts.append("<ul><li>Source link unavailable</li></ul>")
                    else:
                        parts.append("<ul>")
                        for citation in citations:
                            link = _source_link(citation.source_url)
                            link_html = (
                                f"<a href=\"{_table_cell(link)}\">{_table_cell(link)}</a>"
                                if link.startswith("http")
                                else _table_cell(link)
                            )
                            parts.append(
                                "<li>"
                                f"&ldquo;{_table_cell(_quote_text(citation.quote))}&rdquo;<br/>"
                                f"<strong>Source:</strong> {link_html}<br/>"
                                f"<strong>Evidence:</strong> <code>{_table_cell(citation.doc_id)}</code>"
                                f" · {_table_cell(_citation_location(citation))}"
                                "</li>"
                            )
                        parts.append("</ul>")
                    parts.append("</li>")
                parts.append("</ul>")
    else:
        parts.append("<p><em>No grounded findings available.</em></p>")

    parts.append("<h2>Verbatim evidence (source links)</h2>")
    evidence = _top_evidence(run.opportunities, run.insights, limit=MAX_EVIDENCE)
    if evidence:
        parts.append("<ul>")
        for citation in evidence:
            link = _source_link(citation.source_url)
            link_html = (
                f"<a href=\"{_table_cell(link)}\">{_table_cell(link)}</a>"
                if link.startswith("http")
                else _table_cell(link)
            )
            parts.append(
                "<li>"
                f"&ldquo;{_table_cell(_quote_text(citation.quote))}&rdquo;<br/>"
                f"<strong>Source:</strong> {link_html}<br/>"
                f"<strong>Evidence:</strong> <code>{_table_cell(citation.doc_id)}</code>"
                f" · {_table_cell(_citation_location(citation))}"
                "</li>"
            )
        parts.append("</ul>")
    else:
        parts.append("<p><em>No grounded evidence available.</em></p>")

    parts.append("<h2>Evidence distribution</h2>")
    distribution = _distribution_rows(run)
    if distribution:
        parts += [
            "<table border='1' cellpadding='6' cellspacing='0'>",
            "<tr><th>Finding</th><th>Platform counts</th><th>Unavailable filters</th></tr>",
        ]
        for finding, sources, unavailable in distribution:
            parts.append(
                "<tr>"
                f"<td>{_table_cell(finding)}</td>"
                f"<td>{_table_cell(sources)}</td>"
                f"<td>{_table_cell(unavailable)}</td>"
                "</tr>"
            )
        parts.append("</table>")
    else:
        parts.append("<p><em>No per-finding distribution available.</em></p>")

    parts.append("<h2>Observability gaps</h2>")
    if run.observability_gaps:
        parts.append("<ul>")
        for gap in run.observability_gaps[:10]:
            parts.append(f"<li>{_table_cell(gap)}</li>")
        parts.append("</ul>")
    else:
        parts.append("<p><em>None reported.</em></p>")

    parts.append("</body></html>")
    return "".join(parts)


def build_report(run: AnalyzeResponse, *, format: ReportFormat = "html") -> ReportResponse:
    """Build a subject/body pair for the n8n Gmail node."""
    body = _html(run) if format == "html" else _markdown(run)
    content_type = "text/html; charset=utf-8" if format == "html" else "text/markdown; charset=utf-8"
    headline_count = len(run.opportunities) or sum(1 for insight in run.insights if insight.status == "answered")
    return ReportResponse(
        run_id=run.run_id,
        format=format,
        subject=_subject(run),
        body=body,
        content_type=content_type,
        headline_count=headline_count,
        evidence_entry_count=len(run.evidence_log),
        evidence_distribution=run.evidence_distribution,
        observability_gaps=list(run.observability_gaps),
    )
