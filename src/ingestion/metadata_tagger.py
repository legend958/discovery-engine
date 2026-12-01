"""Deterministic metadata tagging with optional LLM fallback.

Deterministic parsing always runs first. LLM enrichment is called only for
fields that remain missing, and the record's `metadata_origin` records that it
was used. No LLM call is made by default in Phase 1.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from src.config import Settings
from src.ingestion.models import BehavioralSignals, RawReview
from src.ingestion.normalizer import (
    clean_text,
    normalize_city,
    normalize_service_category,
    parse_date_or_age,
    parse_rating,
    sentiment_polarity,
)

Enricher = Callable[[str, list[str]], dict[str, str]]

ALLOWED_CITIES = {"Bengaluru", "Mumbai", "Chennai", "Delhi NCR", "Tier-2", "Pan-India"}
ALLOWED_CATEGORIES = {
    "ac_service_repair",
    "deep_cleaning",
    "bathroom_cleaning",
    "plumbing",
    "electrical",
    "carpentry",
    "salon_beauty",
    "appliance_repair",
    "other",
}

SIGNAL_PATTERNS: dict[str, tuple[str, ...]] = {
    "repeat_user_signal": (
        r"\bagain\b",
        r"\brebook",
        r"\brepeat",
        r"\bsecond time\b",
        r"\bregular\b",
        r"\bsubscription\b",
        r"\bmany times\b",
        r"\bused before\b",
        r"\bbooked before\b",
    ),
    "churn_signal": (
        r"never again",
        r"won'?t book",
        r"will not book",
        r"not book again",
        r"stopped using",
        r"switched to",
        r"last time",
        r"don'?t recommend",
        r"do not recommend",
    ),
    "post_service_expectation": (
        r"after (?:the )?service",
        r"\bexpected\b",
        r"follow[- ]?up",
        r"\bwarranty\b",
        r"post[- ]service",
        r"should have (?:called|come|done)",
    ),
    "unmet_need": (
        r"no response",
        r"did not show",
        r"didn'?t show",
        r"not available",
        r"lack of",
        r"\bneed (?:a|better|more)\b",
        r"\bwish\b",
        r"\bissue\b",
        r"\bproblem\b",
    ),
}

OFFLINE_ALTERNATIVES: dict[str, str] = {
    "local technician": "local technician",
    "local electrician": "local technician",
    "local plumber": "local technician",
    r"\bmaid\b": "maid",
    r"neighbou?r": "neighbour",
    r"\bfamily\b": "family",
    r"whats\s?app": "WhatsApp group",
    r"brand service cent(?:re|er)": "brand service centre",
    r"nobroker": "NoBroker",
    r"local vendor": "local technician",
    r"\bfriend\b": "family",
}


def detect_behavioral_signals(text: str) -> tuple[BehavioralSignals, str | None]:
    """Detect behavioral flags deterministically from review text."""
    lowered = text.lower()
    values: dict[str, bool] = {}
    for name, patterns in SIGNAL_PATTERNS.items():
        values[name] = any(re.search(pattern, lowered) for pattern in patterns)

    detail: str | None = None
    for pattern, label in OFFLINE_ALTERNATIVES.items():
        if re.search(pattern, lowered):
            detail = label
            break
    values["offline_alternative_mentioned"] = detail is not None
    return BehavioralSignals(**values), detail


def tag_review(
    raw: RawReview,
    settings: Settings,
    enricher: Enricher | None = None,
) -> dict[str, Any]:
    """Return all chunk metadata (except IDs) for one raw review."""
    text, encoding_repaired = clean_text(raw.text)
    # Developer/owner replies are deliberately cleaned but never returned as text.
    clean_text(raw.response_text)

    date, age = parse_date_or_age(raw.date_raw or raw.age_raw)
    rating = parse_rating(raw.rating_raw)
    city = normalize_city(raw.city_raw, text)
    service_category = normalize_service_category(raw.category_raw, text)
    sentiment = sentiment_polarity(text, rating)
    signals, offline_detail = detect_behavioral_signals(text)
    author, _ = clean_text(raw.author)
    source_url = (raw.source_url or "").strip()

    gaps: list[str] = []
    if not source_url:
        gaps.append("source_url_missing")
    if not author:
        gaps.append("author_missing")
    if not city:
        gaps.append("city_unresolved")
    if not text:
        gaps.append("verbatim_text_missing")

    metadata_origin = "deterministic"
    if enricher is not None and text:
        missing: list[str] = []
        if not city:
            missing.append("city")
        if service_category == "other":
            missing.append("service_category")
        if missing:
            try:
                enriched = enricher(text, missing)
            except Exception:  # noqa: BLE001 - enrichment must not break ingestion
                gaps.append("llm_enrichment_failed")
            else:
                if "city" in missing and enriched.get("city"):
                    candidate = normalize_city(enriched["city"], "")
                    if candidate in ALLOWED_CITIES:
                        city = candidate
                if "service_category" in missing and enriched.get("service_category"):
                    candidate = str(enriched["service_category"]).strip().lower()
                    if candidate in ALLOWED_CATEGORIES:
                        service_category = candidate
                metadata_origin = "llm"

    return {
        "text": text,
        "source_platform": _platform_for_family(raw.family),
        "city": city,
        "service_category": service_category,
        "rating": rating,
        "sentiment_polarity": sentiment,
        "date": date,
        "age": age,
        "behavioral_signals": signals,
        "offline_alternative_detail": offline_detail,
        "source_url": source_url,
        "author": author,
        "metadata_origin": metadata_origin,
        "has_verbatim_text": bool(text),
        "file_family": raw.family,
        "source_file": raw.source_file,
        "source_ref": raw.source_ref,
        "review_title": raw.review_title,
        "encoding_repaired": encoding_repaired,
        "traceability_gaps": gaps,
    }


def _platform_for_family(family: str) -> str:
    mapping = {
        "apps": "app_store",
        "play": "play_store",
        "google": "google_maps",
        "export": "google_maps",
        "uc": "google_maps",
        "reddit": "reddit",
        "youtube": "youtube",
        "ir": "ir_filing",
    }
    try:
        return mapping[family]
    except KeyError as exc:
        raise ValueError(f"Unsupported corpus family: {family}") from exc
