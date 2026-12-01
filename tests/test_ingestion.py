"""Phase 1 ingestion tests: every CSV is a review, responses are excluded."""

from __future__ import annotations

import pytest

from src.api.cli import main as cli_main
from src.config import Settings, get_settings
from src.ingestion.column_maps import (
    discover_corpus_files,
    extract_raw_review,
    read_csv_rows,
)
from src.ingestion.loaders import load_corpus
from src.ingestion.metadata_tagger import detect_behavioral_signals, tag_review
from src.ingestion.models import RawReview
from src.ingestion.normalizer import (
    clean_text,
    normalize_city,
    normalize_service_category,
    parse_date_or_age,
    sentiment_polarity,
)


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


def _raw_for(filename: str):
    from src.ingestion.column_maps import detect_family

    path = get_settings().corpus_dir / filename
    fieldnames, rows = read_csv_rows(path)
    return extract_raw_review(detect_family(path), path, fieldnames, rows[0], 0)


def test_discover_every_csv_in_docs() -> None:
    settings = get_settings()
    files = discover_corpus_files(settings.corpus_dir, settings.file_families)
    csvs = [path.name for _, path in files if path.suffix.lower() == ".csv"]

    assert len(csvs) == 27
    assert "apps.csv" in csvs
    assert "play.csv" in csvs and "play (5).csv" in csvs
    assert "google.csv" in csvs and "google (4).csv" in csvs
    assert sum(name.startswith("export_") for name in csvs) == 12
    assert "urbancompany.csv" in csvs
    assert "urban_company_reddit_threads.csv" in csvs
    assert "urban_company_youtube_comments.csv" in csvs


def test_unclassified_csv_fails_loudly(tmp_path) -> None:
    (tmp_path / "mystery.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unclassified CSV"):
        discover_corpus_files(tmp_path, get_settings().file_families)


def test_header_mapping_per_family() -> None:
    apps = _raw_for("apps.csv")
    assert apps.author == "Shilpa Das"
    assert apps.text.startswith("I really don")
    assert apps.review_title.startswith("Services to limited areas")

    play = _raw_for("play.csv")
    assert play.author == "Abdul Khan"
    assert play.text == "good"
    assert play.response_text.startswith("Hi Abdul")

    google = _raw_for("google.csv")
    assert google.author == "Kripa Shankar Singh"
    assert google.text.startswith("Worst Experience")
    assert google.response_text == ""

    maps_export = next(
        path.name for _, path in discover_corpus_files(
            get_settings().corpus_dir, get_settings().file_families
        ) if path.name.startswith("export_00df")
    )
    exported = _raw_for(maps_export)
    assert exported.author == "Harpreet Singh"
    assert exported.text.startswith("Raised a request")
    assert exported.source_url.startswith("https://www.google.com/maps/reviews/")

    uc = _raw_for("urbancompany.csv")
    assert uc.category_raw == "AC"
    assert uc.author == "Amrita Chaudhary"
    assert uc.rating_raw == "5.0"
    assert uc.text == "Excellent work"

    reddit = _raw_for("urban_company_reddit_threads.csv")
    assert reddit.city_raw == "r/bangalore"
    assert reddit.source_url.startswith("https://www.reddit.com/")


def test_owner_response_is_not_customer_text() -> None:
    with_response = _raw_for("google (1).csv")
    assert with_response.response_text.startswith("Hi Tamil")
    assert with_response.text == ""

    play = _raw_for("play.csv")
    assert "Hi Abdul" in play.response_text
    assert "Hi Abdul" not in play.text


def test_rating_only_reviews_are_ingested(corpus) -> None:
    rating_only = [chunk for chunk in corpus[0] if not chunk.has_verbatim_text]
    assert rating_only
    assert all(chunk.source_ref for chunk in rating_only)
    assert any(chunk.rating is not None for chunk in rating_only)
    assert any(chunk.source_url for chunk in rating_only)
    assert corpus[1].quote_less_count > 0


def test_all_csvs_are_seen_and_counted(corpus) -> None:
    report = corpus[1]
    csv_files = [name for name in report.files_seen if name.lower().endswith(".csv")]
    assert len(csv_files) == 27
    assert report.files_by_family["ir"] == 1
    assert report.files_by_family["play"] == 6
    assert report.files_by_family["google"] == 5
    assert report.files_by_family["export"] == 12
    assert report.files_by_family["youtube"] == 1
    assert report.errors == []
    assert report.records_indexed > 0
    assert report.coverage_gaps == []


def test_developer_responses_never_enter_chunk_text(corpus) -> None:
    all_text = "\n".join(chunk.text for chunk in corpus[0])
    assert "Hi Abdul, Thank you for the appreciation" not in all_text
    assert "Response from the owner" not in all_text


def test_doc_ids_are_stable(corpus) -> None:
    second, _ = load_corpus()
    assert {chunk.doc_id for chunk in corpus[0]} == {chunk.doc_id for chunk in second}


def test_normalization_helpers() -> None:
    assert clean_text("I really don\ufffdt understand")[0] == "I really don't understand"
    assert "•" in clean_text("Local Guide \ufffd 16 reviews")[0]
    assert parse_date_or_age("2015-11-08 04:22:46")[0] == "2015-11-08"
    assert parse_date_or_age("18/11/2024")[0] == "2024-11-18"
    assert parse_date_or_age("3y ago") == (None, "3y ago")
    assert normalize_city("r/bangalore") == "Bengaluru"
    assert normalize_service_category("AC") == "ac_service_repair"
    assert sentiment_polarity("great excellent service", None) > 0
    assert sentiment_polarity("worst bad terrible", None) < 0


def test_behavioral_signals_and_offline_detail() -> None:
    signals, detail = detect_behavioral_signals(
        "I will never book again, I switched to a local technician"
    )
    assert signals.churn_signal
    assert signals.repeat_user_signal
    assert signals.offline_alternative_mentioned
    assert detail == "local technician"


def test_llm_enricher_only_for_missing_fields() -> None:
    raw = RawReview(
        family="uc",
        source_file="unit.csv",
        row_index=0,
        source_ref="unit:0",
        author="Tester",
        text="Hello there",
        date_raw="18/11/2024",
    )
    calls: list[list[str]] = []

    def enricher(text: str, fields: list[str]) -> dict[str, str]:
        calls.append(fields)
        return {"city": "Mumbai", "service_category": "plumbing"}

    tags = tag_review(raw, Settings(_env_file=None), enricher)
    assert calls == [["city", "service_category"]]
    assert tags["metadata_origin"] == "llm"
    assert tags["city"] == "Mumbai"
    assert tags["service_category"] == "plumbing"
    assert tags["date"] == "2024-11-18"


def test_cli_ingest_reports_corpus(capsys) -> None:
    assert cli_main(["ingest"]) == 0
    output = capsys.readouterr().out
    assert "Files seen:" in output
    assert "Records:" in output
    assert "Quote-less:" in output
