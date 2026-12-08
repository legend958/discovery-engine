"""Smoke test for the Streamlit app (skipped when streamlit is not installed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.analysis.questions import DISCOVERY_FINDING_TITLES


def test_streamlit_app_renders_without_exceptions() -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "src" / "ui" / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=120).run()

    assert not app.exception
    assert any("Discovery Assistant" in title.value for title in app.title)

    parts: list[str] = []
    for elements in (app.title, app.subheader, app.markdown, app.caption, app.info):
        for element in elements:
            parts.append(str(element.value))
    for element in app.button:
        label = getattr(element, "label", None)
        parts.append(str(label if label is not None else element.value))
    for exp in getattr(app, "expander", []):
        label = getattr(exp, "label", None)
        if label:
            parts.append(str(label))
        # include children markdown/caption if present
        for attr in ("markdown", "caption", "info", "subheader"):
            children = getattr(exp, attr, [])
            for child in children:
                value = getattr(child, "value", None)
                if value:
                    parts.append(str(value))
    rendered = "\n".join(parts)

    # Main focus: Top 7 problem clusters first/prominent with required metrics.
    assert "Top 7 problem clusters" in rendered
    assert "Impact" in rendered
    assert "Prevalence" in rendered
    assert "Dealbreaker" in rendered
    assert "Silent" in rendered

    # 8 core discovery questions as quick-click presets.
    assert "8 core discovery questions" in rendered
    for title in DISCOVERY_FINDING_TITLES.values():
        assert title in rendered

    # Custom typed question supported.
    assert "custom question" in rendered.lower()

    # Data cleaning / ingestion details moved to the end (expander/bottom section).
    assert "Data cleaning & ingestion details" in rendered

    # Ordering: clusters before questions, questions before data cleaning details.
    assert rendered.find("Top 7 problem clusters") < rendered.find("8 core discovery questions")
    assert rendered.find("8 core discovery questions") < rendered.find("Data cleaning & ingestion details")

    # No n8n internals exposed.
    assert "n8n" not in rendered.lower()
    assert not any(f"q{number}" in rendered for number in range(1, 9))


def test_finding_titles_are_answer_led() -> None:
    assert set(DISCOVERY_FINDING_TITLES) == {f"q{number}" for number in range(1, 9)}
    assert all("?" not in title for title in DISCOVERY_FINDING_TITLES.values())
