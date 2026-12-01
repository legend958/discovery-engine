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
    return (
        f"Urban Company discovery report — {run.opportunities} customer-side "
        f"opportunities — {date}"
    )


def _quote_text(value: str, limit: int = 220) -> str:
    collapsed = " ".join(value.split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 3] + "..."


def _top_evidence(
    opportunities: Sequence[OpportunitySchema], limit: int = MAX_EVIDENCE
) -> list[CitationSchema]:
    seen: set[str] = set()
    selected: list[CitationSchema] = []
    for opportunity in opportunities:
        for citation in opportunity.citations:
            key = f"{citation.doc_id}|{citation.chunk_id}"
            if key in seen:
                continue
            seen.add(key)
            selected.append(citation)
            if len(selected) >= limit:
                return selected
    return selected


def _distribution_rows(run: AnalyzeResponse) -> list[tuple[str, str, str]]:
    """Summarize per-question evidence counts for the report body."""
    rows: list[tuple[str, str, str]] = []
    by_question = run.evidence_distribution.get("by_question", {})
    for question_id, distribution in by_question.items():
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


def _markdown(run: AnalyzeResponse) -> str:
    answered = sum(1 for insight in run.insights if insight.status == "answered")
    lines = [
        "# Urban Company — repeat-booking discovery report",
        "",
        f"**Run id:** `{run.run_id}`  ",
        f"**Generated:** {run.created_at.isoformat()}  ",
        f"**Analyst mode:** {run.provider_mode}  ",
        f"**Grounded answers:** {answered}/{len(run.insights)}  ",
        f"**Evidence entries:** {len(run.evidence_log)}",
    ]
    if run.evidence_log_error:
        lines += ["", f"**Evidence log warning:** {run.evidence_log_error}"]

    lines += ["", "## Top customer-side opportunities", ""]
    if run.opportunities:
        lines += [
            "| Rank | Opportunity | Target segment | Alignment | Share | Severity | Citations |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for opportunity in run.opportunities[:MAX_OPPORTUNITIES]:
            title = opportunity.title.replace("|", "\\|")
            segment = opportunity.target_segment.replace("|", "\\|") or "—"
            lines.append(
                f"| {opportunity.rank} | {title} | {segment} | "
                f"{opportunity.alignment:.2f} | {opportunity.share:.1%} | "
                f"{opportunity.severity:.2f} | {len(opportunity.citations)} |"
            )
        for opportunity in run.opportunities[:MAX_OPPORTUNITIES]:
            lines += [
                "",
                f"**#{opportunity.rank} {opportunity.title}**",
                f"**Target segment:** {opportunity.target_segment or 'not specified'}  ",
                f"**Why this segment:** {opportunity.segment_justification or 'not specified'}  ",
                f"**Hypothesis:** {opportunity.hypothesis}  ",
                opportunity.rationale,
            ]
    else:
        lines.append("_No opportunity passed the customer-side constraint gate._")

    lines += ["", "## Verbatim evidence", ""]
    evidence = _top_evidence(run.opportunities)
    if evidence:
        for citation in evidence:
            location = " / ".join(
                part
                for part in (
                    citation.source_platform,
                    citation.city or "unspecified",
                    citation.service_category,
                )
                if part
            )
            lines.append(
                f"- `{citation.doc_id}` · {location} · "
                f"\"{_quote_text(citation.quote)}\""
            )
    else:
        lines.append("_No grounded opportunity evidence available._")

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

    if run.rejected_ideas:
        lines += ["", "## Constraint gate rejections", ""]
        for rejected in run.rejected_ideas[:5]:
            lines.append(
                f"- {rejected.idea} — {'; '.join(rejected.reasons)}"
            )
    return "\n".join(lines)


def _table_cell(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _html(run: AnalyzeResponse) -> str:
    answered = sum(1 for insight in run.insights if insight.status == "answered")
    parts = [
        "<!doctype html><html><body>",
        "<h1>Urban Company — repeat-booking discovery report</h1>",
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

    parts.append("<h2>Top customer-side opportunities</h2>")
    if run.opportunities:
        parts += [
            "<table border='1' cellpadding='6' cellspacing='0'>",
            "<tr><th>Rank</th><th>Opportunity</th><th>Target segment</th>"
            "<th>Alignment</th><th>Share</th><th>Severity</th><th>Citations</th></tr>",
        ]
        for opportunity in run.opportunities[:MAX_OPPORTUNITIES]:
            parts.append(
                "<tr>"
                f"<td>{opportunity.rank}</td>"
                f"<td>{_table_cell(opportunity.title)}</td>"
                f"<td>{_table_cell(opportunity.target_segment or '—')}</td>"
                f"<td>{opportunity.alignment:.2f}</td>"
                f"<td>{opportunity.share:.1%}</td>"
                f"<td>{opportunity.severity:.2f}</td>"
                f"<td>{len(opportunity.citations)}</td>"
                "</tr>"
            )
        parts.append("</table>")
        for opportunity in run.opportunities[:MAX_OPPORTUNITIES]:
            parts.append(
                f"<h3>#{opportunity.rank} {_table_cell(opportunity.title)}</h3>"
                f"<p><strong>Target segment:</strong> "
                f"{_table_cell(opportunity.target_segment or 'not specified')}</p>"
                f"<p><strong>Why this segment:</strong> "
                f"{_table_cell(opportunity.segment_justification or 'not specified')}</p>"
                f"<p><strong>Hypothesis:</strong> "
                f"{_table_cell(opportunity.hypothesis)}</p>"
                f"<p>{_table_cell(opportunity.rationale)}</p>"
            )
    else:
        parts.append("<p><em>No opportunity passed the customer-side constraint gate.</em></p>")

    parts.append("<h2>Verbatim evidence</h2>")
    evidence = _top_evidence(run.opportunities)
    if evidence:
        parts.append("<ul>")
        for citation in evidence:
            location = " / ".join(
                part
                for part in (
                    citation.source_platform,
                    citation.city or "unspecified",
                    citation.service_category,
                )
                if part
            )
            parts.append(
                "<li>"
                f"<code>{_table_cell(citation.doc_id)}</code> · "
                f"{_table_cell(location)} · "
                f"&ldquo;{_table_cell(_quote_text(citation.quote))}&rdquo;"
                "</li>"
            )
        parts.append("</ul>")
    else:
        parts.append("<p><em>No grounded opportunity evidence available.</em></p>")

    parts.append("<h2>Evidence distribution</h2>")
    distribution = _distribution_rows(run)
    if distribution:
        parts += [
            "<table border='1' cellpadding='6' cellspacing='0'>",
            "<tr><th>Finding</th><th>Platform counts</th>"
            "<th>Unavailable filters</th></tr>",
        ]
        parts += [
            "<tr>"
            f"<td>{_table_cell(finding)}</td>"
            f"<td>{_table_cell(sources)}</td>"
            f"<td>{_table_cell(unavailable)}</td>"
            "</tr>"
            for finding, sources, unavailable in distribution
        ]
        parts.append("</table>")
    else:
        parts.append("<p><em>No per-finding distribution available.</em></p>")

    parts.append("<h2>Observability gaps</h2>")
    if run.observability_gaps:
        parts.append("<ul>")
        parts += [
            f"<li>{_table_cell(gap)}</li>"
            for gap in run.observability_gaps[:10]
        ]
        parts.append("</ul>")
    else:
        parts.append("<p><em>None reported.</em></p>")

    if run.rejected_ideas:
        parts.append("<h2>Constraint gate rejections</h2><ul>")
        parts += [
            f"<li>{_table_cell(rejected.idea)} — "
            f"{_table_cell('; '.join(rejected.reasons))}</li>"
            for rejected in run.rejected_ideas[:5]
        ]
        parts.append("</ul>")

    parts.append("</body></html>")
    return "\n".join(parts)


def _public_distribution(distribution: dict[str, Any]) -> dict[str, Any]:
    """Expose evidence counts by finding title instead of internal q-ids."""
    public = {
        key: value
        for key, value in distribution.items()
        if key not in {"by_question"}
    }
    by_question = distribution.get("by_question", {})
    if isinstance(by_question, dict):
        public["by_finding"] = {
            finding_title(question_id): value
            for question_id, value in by_question.items()
        }
    return public


def build_report(run: AnalyzeResponse, *, format: ReportFormat = "html") -> ReportResponse:
    """Build a subject/body payload; the caller decides how to deliver it."""
    markdown = format == "markdown"
    return ReportResponse(
        run_id=run.run_id,
        format=format,
        subject=_subject(run),
        body=_markdown(run) if markdown else _html(run),
        content_type=(
            "text/markdown; charset=utf-8" if markdown else "text/html; charset=utf-8"
        ),
        headline_count=sum(1 for insight in run.insights if insight.status == "answered"),
        evidence_entry_count=len(run.evidence_log),
        evidence_distribution=_public_distribution(run.evidence_distribution),
        observability_gaps=list(run.observability_gaps),
    )
