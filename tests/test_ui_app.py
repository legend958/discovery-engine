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

    labels = [tab.label for tab in app.tabs]
    assert labels == ["Dashboard", "FAQ assistant"]
    rendered = "\n".join(
        str(element.value)
        for elements in (app.title, app.subheader, app.markdown, app.caption, app.info, app.button)
        for element in elements
    )
    assert "Review hygiene" in rendered
    assert "Top 7 problem clusters" in rendered
    assert "Ask a discovery question" in rendered
    assert "Step 1 of 3" in rendered
    assert "Step 2: Review the answer" in rendered
    assert "Choose a question" in rendered
    assert "Data explorer" not in rendered
    assert "Evidence log" not in rendered
    assert "Retrieval & bias" not in rendered
    assert "Reports & email" not in rendered
    assert "n8n" not in rendered.lower()
    assert not any(f"q{number}" in rendered for number in range(1, 9))

    # suggested question buttons are answer-led and contain no q-numbers
    button_labels = [button.label for button in app.button]
    assert any(DISCOVERY_FINDING_TITLES["q1"] == label for label in button_labels)
    assert all(not any(f"q{number}" in label for number in range(1, 9)) for label in button_labels)


def test_finding_titles_are_answer_led() -> None:
    assert set(DISCOVERY_FINDING_TITLES) == {f"q{number}" for number in range(1, 9)}
    assert all("?" not in title for title in DISCOVERY_FINDING_TITLES.values())
