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
    assert any("Discovery Engine" in title.value for title in app.title)

    labels = [tab.label for tab in app.tabs]
    assert labels == [
        "Dashboard",
        "Data explorer",
        "Insights",
        "Evidence log",
        "Retrieval & bias",
        "Reports & email",
    ]
    rendered = "\n".join(
        str(element.value)
        for elements in (
            app.title,
            app.subheader,
            app.markdown,
            app.caption,
            app.info,
            app.metric,
            app.button,
        )
        for element in elements
    )
    assert "Review hygiene" in rendered
    assert "Top 7 problem clusters" in rendered
    assert "Strictly customer-side only" not in rendered
    assert "Opportunities" not in rendered
    assert "n8n" not in rendered.lower()
    assert not any(f"q{number}" in rendered for number in range(1, 9))

    finding_select = next(select for select in app.selectbox if select.label == "Finding")
    assert finding_select.options[0] == "All findings"
    assert all("?" not in option for option in finding_select.options)
    assert all(
        not any(f"q{number}" in option for number in range(1, 9))
        for option in finding_select.options
    )
    assert any(
        DISCOVERY_FINDING_TITLES["q1"] == option for option in finding_select.options
    )
    assert not any(
        text_area.label == "Candidate ideas to screen" for text_area in app.text_area
    )


def test_finding_titles_are_answer_led() -> None:
    assert set(DISCOVERY_FINDING_TITLES) == {f"q{number}" for number in range(1, 9)}
    assert all("?" not in title for title in DISCOVERY_FINDING_TITLES.values())
