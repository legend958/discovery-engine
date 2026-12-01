"""Small markdown helpers for the Streamlit UI (no pandas dependency)."""

from __future__ import annotations

from typing import Any, Iterable, Sequence


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def markdown_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """Render a GitHub-flavored markdown table from plain values."""
    lines = [
        "| " + " | ".join(_cell(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    has_rows = False
    for row in rows:
        has_rows = True
        lines.append("| " + " | ".join(_cell(value) for value in row) + " |")
    if not has_rows:
        lines.append("| " + " | ".join("" for _ in headers) + " |")
        lines.append("| " + " | ".join("_" for _ in headers) + " |")
    return "\n".join(lines)


def markdown_bullets(values: Sequence[str]) -> str:
    """Render bullet lines, or a placeholder when empty."""
    if not values:
        return "_None_"
    return "\n".join(f"- {value}" for value in values)
