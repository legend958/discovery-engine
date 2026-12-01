"""Tests for the read-only review dashboard data builder."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path


def _insert_chunk(
    connection: sqlite3.Connection,
    *,
    doc_id: str,
    platform: str,
    text: str,
    city: str = "",
    category: str = "other",
    family: str = "play",
    source_url: str = "",
) -> None:
    payload = json.dumps(
        {
            "text": text,
            "source_url": source_url,
            "source_file": "fixture.csv",
            "author": "reviewer",
        }
    )
    connection.execute(
        "insert into chunks "
        "(chunk_id, doc_id, source_platform, city, service_category, file_family, "
        "has_verbatim_text, payload) values (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            f"{doc_id}:0",
            doc_id,
            platform,
            city,
            category,
            family,
            1 if text else 0,
            payload,
        ),
    )


def test_build_dashboard_data_cleans_and_clusters(tmp_path: Path) -> None:
    from src.ui.dashboard import build_dashboard_data

    db_path = tmp_path / "metadata.sqlite"
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "create table chunks ("
            "chunk_id text primary key, doc_id text, source_platform text, "
            "city text, service_category text, file_family text, "
            "has_verbatim_text integer, payload text)"
        )
        _insert_chunk(
            connection,
            doc_id="a1",
            platform="play_store",
            text="Customer care does not respond and there is no human support.",
        )
        _insert_chunk(
            connection,
            doc_id="a2",
            platform="google_maps",
            text="Customer care does not respond and there is no human support.",
        )
        _insert_chunk(
            connection,
            doc_id="b1",
            platform="youtube",
            text="The price is high and they overcharged me for spare parts.",
            city="Mumbai",
            category="appliance_repair",
            family="youtube",
            source_url="https://www.youtube.com/watch?v=abc",
        )
        _insert_chunk(connection, doc_id="c1", platform="app_store", text="Good")
        _insert_chunk(
            connection,
            doc_id="d1",
            platform="ir_filing",
            text="Revenue grew year over year.",
            family="ir",
        )
        _insert_chunk(connection, doc_id="e1", platform="google_maps", text="")
        _insert_chunk(
            connection,
            doc_id="f1",
            platform="play_store",
            text="Hi Sam, thank you for choosing us. Regards, Team Urban Company",
        )
        _insert_chunk(
            connection,
            doc_id="g1",
            platform="youtube",
            text="https://example.com/referral",
            family="youtube",
        )

    data = build_dashboard_data(db_path)

    assert data.total_documents == 8
    assert data.total_chunks == 8
    assert data.empty_excluded == 1
    assert data.non_review_excluded == 1
    assert data.owner_reply_excluded == 1
    assert data.promo_excluded == 1
    assert data.low_information_held_out == 1
    assert data.duplicates_removed == 1
    assert data.substantive_reviews == 2
    assert data.problem_reviews == 2
    assert {theme.key for theme in data.themes} == {"support_resolution", "pricing_billing"}

    pricing = next(theme for theme in data.themes if theme.key == "pricing_billing")
    assert pricing.example_doc_id == "b1"
    assert pricing.example_city == "Mumbai"
    assert pricing.example_category == "appliance_repair"
    assert pricing.example_source_url == "https://www.youtube.com/watch?v=abc"


def test_build_dashboard_data_without_metadata_returns_empty(tmp_path: Path) -> None:
    from src.ui.dashboard import build_dashboard_data

    data = build_dashboard_data(tmp_path / "missing.sqlite")

    assert data.total_documents == 0
    assert data.substantive_reviews == 0
    assert data.themes == ()
