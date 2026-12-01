"""Deterministic text normalization, date/rating parsing and chunking."""

from __future__ import annotations

import re
from datetime import datetime

CITY_ALIASES = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "chennai": "Chennai",
    "madras": "Chennai",
    "delhi": "Delhi NCR",
    "ncr": "Delhi NCR",
    "gurgaon": "Delhi NCR",
    "gurugram": "Delhi NCR",
    "noida": "Delhi NCR",
    "hyderabad": "Tier-2",
    "pune": "Tier-2",
    "kolkata": "Tier-2",
    "ahmedabad": "Tier-2",
    "jaipur": "Tier-2",
    "bhubaneswar": "Tier-2",
    "kochi": "Tier-2",
    "coimbatore": "Tier-2",
    "indore": "Tier-2",
    "lucknow": "Tier-2",
    "pan-india": "Pan-India",
    "pan india": "Pan-India",
    "all india": "Pan-India",
}

CATEGORY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("bathroom_cleaning", ("bathroom cleaning", "bathroom deep clean")),
    (
        "ac_service_repair",
        ("air conditioner", " ac ", "ac service", "ac repair", "cooler", "hvac"),
    ),
    (
        "deep_cleaning",
        ("deep cleaning", "deep clean", "full house clean", "home cleaning", "cleaning", "maid"),
    ),
    ("plumbing", ("plumb", "pipe", "leak", "tap", "bathroom fitting")),
    ("electrical", ("electric", "wiring", "switch", "fan", "light", "socket")),
    ("carpentry", ("carpent", "furniture", "wood work", "wooden")),
    ("salon_beauty", ("salon", "facial", "hair cut", "haircut", "makeup", "beauty", "parlour", "massage")),
    (
        "appliance_repair",
        ("appliance", "fridge", "refrigerator", "washing machine", "microwave", "tv repair"),
    ),
)

POSITIVE_WORDS = {
    "good", "great", "excellent", "best", "happy", "satisfied", "recommend",
    "professional", "punctual", "clean", "nice", "helpful", "perfect", "love",
    "smooth", "quick", "friendly", "worth", "superb", "amazing",
}
NEGATIVE_WORDS = {
    "bad", "worst", "poor", "terrible", "awful", "unhappy", "dissatisfied",
    "complaint", "problem", "issue", "delay", "late", "rude", "unprofessional",
    "damage", "stolen", "theft", "refund", "cancel", "waste", "disappointed",
    "unresponsive", "no response", "not show", "did not show",
}


def repair_mojibake(text: str) -> tuple[str, bool]:
    """Repair the common U+FFFD artifacts found in the scraped review files."""
    if "\ufffd" not in text:
        return text, False
    chars = list(text)
    result: list[str] = []
    for index, char in enumerate(chars):
        if char != "\ufffd":
            result.append(char)
            continue
        previous = chars[index - 1] if index > 0 else ""
        following = chars[index + 1] if index + 1 < len(chars) else ""
        if previous.isalpha() and following.isalpha():
            result.append("'")  # don?t -> don't
        else:
            result.append("•")  # Local Guide ? 16 reviews -> Local Guide • 16 reviews
    return "".join(result), True


def clean_text(text: str) -> tuple[str, bool]:
    """Strip private-use glyphs, repair mojibake and normalize whitespace."""
    repaired, was_repaired = repair_mojibake(text)
    cleaned = "".join(
        char for char in repaired if not 0xE000 <= ord(char) <= 0xF8FF
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, was_repaired


def chunk_text(text: str, chunk_size: int) -> list[str]:
    """Split text on word boundaries; empty text yields one empty chunk."""
    if not text:
        return [""]
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    current: list[str] = []
    current_length = 0
    for word in text.split(" "):
        extra = len(word) + (1 if current else 0)
        if current and current_length + extra > chunk_size:
            chunks.append(" ".join(current))
            current = [word]
            current_length = len(word)
        else:
            current.append(word)
            current_length += extra
    if current:
        chunks.append(" ".join(current))
    return chunks


def parse_date_or_age(raw: str | None) -> tuple[str | None, str | None]:
    """Return (ISO date, relative age). Exactly one is usually populated."""
    value = (raw or "").strip()
    if not value:
        return None, None
    value = re.sub(r"^Edited\s+", "", value, flags=re.IGNORECASE)

    try:
        return datetime.fromisoformat(value).date().isoformat(), None
    except ValueError:
        pass

    for pattern in ("%d/%m/%Y", "%d %B %Y", "%d %b %Y", "%B %d, %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, pattern).date().isoformat(), None
        except ValueError:
            continue

    relative = re.search(
        r"(\d+)\s*(hour|day|week|month|year|minute)s?\s*ago", value, re.IGNORECASE
    )
    if relative:
        unit = relative.group(2).lower()[0]
        return None, f"{relative.group(1)}{unit} ago"
    short_relative = re.fullmatch(r"(\d+)\s*([hwdmy])\s*ago", value, re.IGNORECASE)
    if short_relative:
        return None, f"{short_relative.group(1)}{short_relative.group(2).lower()} ago"
    return None, value


def parse_rating(raw: str | None) -> float | None:
    value = (raw or "").strip()
    if not value:
        return None
    match = re.search(r"\d+(?:\.\d+)?", value)
    if not match:
        return None
    rating = float(match.group(0))
    return rating if 0 <= rating <= 5 else None


def normalize_city(raw: str | None, text: str = "") -> str:
    """Map subreddit/city hints or review text to the controlled vocabulary."""
    for source in (raw or "", text):
        lowered = source.lower()
        for alias, canonical in CITY_ALIASES.items():
            if re.search(rf"\b{re.escape(alias)}\b", lowered):
                return canonical
    return ""


def normalize_service_category(raw: str | None, text: str = "") -> str:
    """Map explicit category hints first, then fall back to keyword rules."""
    hint = (raw or "").lower()
    if hint:
        for category, keywords in CATEGORY_KEYWORDS:
            if any(keyword.strip() in hint for keyword in keywords):
                return category
        if "ac" in hint or hint.startswith("ac"):
            return "ac_service_repair"

    lowered = f" {text.lower()} "
    for category, keywords in CATEGORY_KEYWORDS:
        if any(keyword in lowered for keyword in keywords):
            return category
    return "other"


def sentiment_polarity(text: str, rating: float | None) -> float:
    """Rating-derived when available, otherwise a small deterministic lexicon."""
    if rating is not None:
        return round(max(-1.0, min(1.0, (rating - 3) / 2)), 3)

    tokens = re.findall(r"[a-z']+", text.lower())
    score = sum(1 for token in tokens if token in POSITIVE_WORDS)
    score -= sum(1 for token in tokens if token in NEGATIVE_WORDS)
    for phrase in ("no response", "not show", "did not show"):
        if phrase in text.lower():
            score -= 1
    if not score:
        return 0.0
    return round(max(-1.0, min(1.0, score / 3)), 3)
