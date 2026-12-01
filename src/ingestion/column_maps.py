"""Corpus discovery and header-based column mapping.

Every CSV in `docs/` is a user-review export. Files are classified by filename
pattern, then fields are extracted by *header signature* — never by assuming a
single CSV schema. Scraped Play/Google files use obfuscated headers, so their
mappings are kept here as explicit constants.

Developer/owner response columns are extracted separately and must never be
used as customer review text.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from src.ingestion.models import RawReview

# Obfuscated Google Play headers (consistent across play*.csv variants)
PLAY_AUTHOR = "X5PpBb"
PLAY_DATE = "bp9Aid"
PLAY_REVIEW = "h3YV2d"
PLAY_RESPONSE = "ras4vb"

# Obfuscated Google Maps headers (consistent across google*.csv variants)
GOOGLE_AUTHOR = "d4r55"
GOOGLE_DATE = "rsqaWe"
GOOGLE_REVIEW = "wiI7pd"
GOOGLE_REVIEW_WITH_RESPONSE = "wiI7pd 2"
GOOGLE_RESPONSE_MARKERS = {"response from the owner"}

NAMED_FILES = {
    "apps.csv": "apps",
    "urbancompany.csv": "uc",
    "urban_company_reddit_threads.csv": "reddit",
    "urban_company_shareholder_letters_and_transcripts.md": "ir",
    "urban_company_youtube_comments.csv": "youtube",
}


def normalize_key(key: str | None) -> str:
    """Strip BOM/whitespace from a CSV header key."""
    return (key or "").replace("\ufeff", "").strip()


def detect_family(path: Path) -> str | None:
    """Return the corpus family for a path, or None if unrecognized."""
    name = path.name.lower()
    if name in NAMED_FILES:
        return NAMED_FILES[name]
    if re.fullmatch(r"play(?: \(\d+\))?\.csv", name):
        return "play"
    if re.fullmatch(r"google(?: \(\d+\))?\.csv", name):
        return "google"
    if re.fullmatch(r"export_.+\.csv", name):
        return "export"
    return None


def discover_corpus_files(
    corpus_dir: Path, configured_families: tuple[str, ...]
) -> list[tuple[str, Path]]:
    """Enumerate corpus files, failing loudly on any unclassified CSV."""
    found: list[tuple[str, Path]] = []
    unknown: list[str] = []
    for path in sorted(corpus_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".csv", ".md"}:
            continue
        family = detect_family(path)
        if family is None:
            if path.suffix.lower() == ".csv":
                unknown.append(path.name)
            continue
        if family in configured_families:
            found.append((family, path))
    if unknown:
        raise ValueError(
            "Unclassified CSV files in corpus (every CSV must be a user-review "
            f"export): {', '.join(sorted(unknown))}"
        )
    return sorted(found, key=lambda item: (item[0], item[1].name))


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV with BOM-safe headers and normalized keys."""
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = [normalize_key(name) for name in (reader.fieldnames or [])]
        reader.fieldnames = fieldnames
        rows: list[dict[str, str]] = []
        for raw_row in reader:
            rows.append(
                {
                    normalize_key(key): ("" if value is None else str(value))
                    for key, value in raw_row.items()
                    if key is not None
                }
            )
    return fieldnames, rows


def _first(row: dict[str, str], *keys: str) -> str:
    for key in keys:
        value = (row.get(key) or "").strip()
        if value:
            return value
    return ""


def _has_owner_response(row: dict[str, str]) -> bool:
    return any(
        "response from the owner" in (value or "").lower() for value in row.values()
    )


def extract_raw_review(
    family: str,
    path: Path,
    fieldnames: list[str],
    row: dict[str, str],
    row_index: int,
) -> RawReview | None:
    """Map one CSV row to a RawReview. Blank rows return None."""
    source_ref = f"{family}:{path.name}:{row_index + 2}"

    if family == "apps":
        raw = RawReview(
            family=family,
            source_file=path.name,
            row_index=row_index,
            source_ref=source_ref,
            author=_first(row, "author"),
            review_title=_first(row, "title") or None,
            text=_first(row, "content"),
            date_raw=_first(row, "date"),
            response_text=_first(row, "content 2"),
        )
    elif family == "play":
        raw = RawReview(
            family=family,
            source_file=path.name,
            row_index=row_index,
            source_ref=source_ref,
            author=_first(row, PLAY_AUTHOR),
            text=_first(row, PLAY_REVIEW),
            date_raw=_first(row, PLAY_DATE),
            response_text=_first(row, PLAY_RESPONSE),
            context={
                "developer": _first(row, "I6j64d"),
                "helpful": _first(row, "AJTPZc"),
            },
        )
    elif family == "google":
        has_response = _has_owner_response(row)
        customer_text = _first(
            row,
            GOOGLE_REVIEW_WITH_RESPONSE if has_response else GOOGLE_REVIEW,
        )
        raw = RawReview(
            family=family,
            source_file=path.name,
            row_index=row_index,
            source_ref=source_ref,
            author=_first(row, GOOGLE_AUTHOR),
            text=customer_text,
            date_raw=_first(row, GOOGLE_DATE),
            response_text=_first(row, GOOGLE_REVIEW) if has_response else "",
            context={"reviewer": _first(row, "RfnDt", "eaLgGf")},
        )
    elif family == "export":
        if "Author" in fieldnames or "Review" in fieldnames:
            # Review-shaped export. Message Translated is intentionally excluded
            # because it is not the customer's verbatim original text.
            raw = RawReview(
                family=family,
                source_file=path.name,
                row_index=row_index,
                source_ref=source_ref,
                author=_first(row, "Author"),
                text=_first(row, "Review", "Message Original"),
                rating_raw=_first(row, "Rating"),
                date_raw=_first(row, "Date"),
                city_raw=_first(row, "City"),
                category_raw=_first(row, "Category"),
                source_url=_first(row, "Review Url", "Profile Url"),
                language=_first(row, "Language") or None,
                context={"reviewer": _first(row, "Author Description")},
            )
        else:
            # Rating-only Maps reviews: rating + review URL, no verbatim text.
            raw = RawReview(
                family=family,
                source_file=path.name,
                row_index=row_index,
                source_ref=source_ref,
                author=_first(row, "Name"),
                rating_raw=_first(row, "Rating"),
                date_raw="",
                city_raw=_first(row, "City"),
                category_raw=_first(row, "Category"),
                source_url=_first(row, "Review Url", "Place Url"),
                language=_first(row, "Language") or None,
            )
    elif family == "uc":
        raw = RawReview(
            family=family,
            source_file=path.name,
            row_index=row_index,
            source_ref=source_ref,
            author=_first(row, "ellipsis"),
            category_raw=_first(row, "mGnqMM0l"),
            rating_raw=_first(row, "H6D2PDRC"),
            text=_first(row, "jd2PbNJD"),
        )
    elif family == "reddit":
        raw = RawReview(
            family=family,
            source_file=path.name,
            row_index=row_index,
            source_ref=source_ref,
            author=_first(row, "author"),
            text=_first(row, "comment_text"),
            city_raw=_first(row, "subreddit"),
            age_raw=_first(row, "age"),
            source_url=_first(row, "url"),
            context={
                "source": _first(row, "source"),
                "subreddit": _first(row, "subreddit"),
                "thread_id": _first(row, "thread_id"),
                "thread_title": _first(row, "thread_title"),
            },
        )
    elif family == "youtube":
        raw = RawReview(
            family=family,
            source_file=path.name,
            row_index=row_index,
            source_ref=source_ref,
            author=_first(row, "author", "Author"),
            text=_first(row, "comment_text", "Comment", "text"),
            rating_raw=_first(row, "rating", "Rating"),
            date_raw=_first(row, "date", "Date"),
            age_raw=_first(row, "age", "Age"),
            source_url=_first(row, "url", "source_url", "Url"),
        )
    else:  # pragma: no cover - discover_corpus_files filters unknown families
        raise ValueError(f"Unsupported corpus family: {family}")

    if not any((raw.text, raw.author, raw.rating_raw, raw.source_url)):
        return None
    return raw
