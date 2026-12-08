"""Read-only dashboard data for corpus hygiene and recurring problem themes.

This module is deliberately separate from the discovery runner: the dashboard
is available on page load without requiring a run, with an explicit empty state
when the local indexes do not exist yet.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ProblemTheme:
    """One clustered customer problem with a representative verbatim quote."""

    key: str
    title: str
    count: int
    share: float
    platforms: dict[str, int]
    categories: dict[str, int]
    impact_score: float
    prevalence_pct: float
    dealbreaker_pct: float
    silent_churner_count: int
    example_doc_id: str
    example_platform: str
    example_city: str
    example_category: str
    example_source_url: str
    example_quote: str


@dataclass(frozen=True)
class DashboardData:
    """Everything rendered in the Dashboard tab."""

    total_documents: int
    total_chunks: int
    empty_excluded: int
    non_review_excluded: int
    owner_reply_excluded: int
    promo_excluded: int
    low_information_held_out: int
    duplicates_removed: int
    substantive_reviews: int
    problem_reviews: int
    multi_theme_reviews: int
    platforms: dict[str, int]
    themes: tuple[ProblemTheme, ...]


_OWNER_RESPONSE = re.compile(
    r"(response from the owner|regards,?\s+team urban company|help@urbancompany\.com)",
    re.I,
)
_LINK_PROMO = re.compile(
    r"^\s*(https?://\S+|.*amzn\.to/|.*youtu\.be/|.*invite\.urbanclap\.com)",
    re.I,
)
_LOW_INFORMATION = re.compile(
    r"^(good|nice|excellent|very good|great|super|superb|best|ok|okay|awesome|perfect|"
    r"satisfied|recommended|good service|good app|nice service|excellent service|"
    r"very nice|good work|good job|great service|good experience|nice work|good dY`?|"
    r"excellent work|nice app|best service|good services|very good service|"
    r"very nice experience|nice company|great experience|very good app|excellent app|"
    r"nice experience)[.! ]*$",
    re.I,
)

# Ordered so that primary assignment is deterministic when a review mentions
# several problems. Support is first because unresolved service recovery is the
# most consistently explicit signal in the corpus.
_THEME_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "pricing_billing",
        "Pricing, billing & payment transparency",
        re.compile(
            r"over ?charg|extra (?:charge|amount|cost)|hidden (?:charge|cost)|"
            r"cost(?:lier|ly) than|higher than local|rates? (?:are )?higher|"
            r"price (?:is |was )?high|expensive|costly|"
            r"spare parts? (?:cost|price|charg)|rate card|detailed bill|bill summary|"
            r"invoice|advance payment|pay(?:ment)? before|paid before|refund|money back|"
            r"deduct(?:ed)? (?:the )?amount|charge(?:d)? twice|direct payment|"
            r"pay them directly|cash payment|pay by cash",
            re.I,
        ),
    ),
    (
        "support_resolution",
        "Support, communication & resolution failure",
        re.compile(
            r" customer care|customer support|helpline|call center|call centre|"
            r"chat ?bot|bot support|no response|not responding|didn't respond|"
            r"did not respond|unable to (?:reach|contact)|no one (?:answers|picks|respond)|"
            r"phone (?:not|never) answered|complaint(?:s)? (?:not|un)resolve|"
            r"no resolution|not resolved|unresolved|no solution|no follow.?up|nowhere|"
            r"refund (?:pending|not|never|still)|money not returned|"
            r"still waiting for refund|speak to (?:a )?(?:person|human|someone)|"
            r"human support|actual customer care|escalat|ticket",
            re.I,
        ),
    ),
    (
        "service_quality",
        "Service quality & incomplete work",
        re.compile(
            r"not clean(?:ed|ing)? properly|cleaning (?:was |is )?"
            r"(?:bad|poor|pathetic|incomplete)|(?:only|just) (?:front|lower|upper|half)|"
            r"did not clean|didn't clean|not cleaned|incomplete|partial service|"
            r"left without finishing|rush(?:ed|ing)|in a hurry|not enough time|"
            r"poor service|bad service|worst service|pathetic service|unsatisfactory|"
            r"not satisfied|service quality|quality of service|issue(?:s)? reappear|"
            r"same issue|problem (?:still|again|reappears)|need(?:ed)? (?:a )?revisit|"
            r"second booking|book again to|rework|redo|not done (?:properly|correctly)|"
            r"job not done|work not done|service was not good|not up to the mark|"
            r"pre.?diagnos|specialist categor|separate categor|gas (?:is )?full|"
            r"gas refill|revisit is just|new problem on your ac",
            re.I,
        ),
    ),
    (
        "booking_scheduling",
        "Booking reliability & scheduling",
        re.compile(
            r"no professional|professional (?:did not|didn't|not|never) "
            r"(?:arrive|come|show)|(?:didn't|did not|not) arrived|no show|"
            r"booking (?:was |got |been )?(?:cancel|auto.?cancel)|"
            r"cancel(?:led|ed) (?:my|the) booking|cancel(?:s|ing|ed) the booking|"
            r"reschedul|time slot|slot(?:s)? (?:unavailable|not available|full)|"
            r"instant help (?:not|un)available|no instant help|"
            r"insta help (?:not|isn't|is not) available|"
            r"(?:late|delay|waiting|waited|hours?) (?:for|after|before) "
            r"(?:service|professional| technician)|service not available|"
            r"not serviceable|pin ?code|area not|location (?:issue|wrong)|"
            r"booking confirmation|came late|arrived late|missed (?:the )?(?:booking|slot)",
            re.I,
        ),
    ),
    (
        "trust_safety",
        "Trust, safety & professional conduct",
        re.compile(
            r"felt unsafe|women safety|safety|harass|inappropriate|rude|behaviour|"
            r"behavior|bad attitude|unprofessional staff|theft|stolen|steal|jewellery|"
            r"jewelry|money missing|smoking|drunk|intoxicated|"
            r"different (?:person|professional|man|men)|another person|unauthori[sz]ed|"
            r"helper not approved|without (?:my )?permission|"
            r"force(?:d|s|ing)?.*(?:5 star|rating|review)|pester.*rating|"
            r"ask(?:ing|ed)? for.*rating",
            re.I,
        ),
    ),
    (
        "materials_damage",
        "Materials, products & property damage",
        re.compile(
            r"harsh chemical|acid|strong odour|odor|smell|damag(?:e|ed|ing)|broke|"
            r"broken|scratch|leak(?:age|ed|ing)|low quality|"
            r"poor quality (?:product|parts)|chinese product|spare part.*quality|"
            r"product (?:quality|failure|not working|defective)|fake|not genuine|"
            r"allerg|burn(?:ing|ed)|skin (?:issue|rash)|hair damage|wax was pathetic|"
            r"products they use|products used",
            re.I,
        ),
    ),
    (
        "app_coverage",
        "App reliability, coverage & access",
        re.compile(
            r"app (?:not|isn't|is not) (?:working|responding)|app (?:freez|hang|crash|slow)|"
            r"app issues?|app glitch|not opening|account (?:blocked|is blocked)|"
            r"id (?:is )?blocked|blocked my|login|otp|verification code|"
            r"location (?:not|is not) (?:set|updating)|wrong location|"
            r"not (?:extended|available) (?:to|in)|service(?:s)? (?:not|aren't) available in|"
            r"rating (?:immediately|right after|after service)|prompt for the rating",
            re.I,
        ),
    ),
)

_DEALBREAKER = re.compile(
    r"\b(never\s+again|never\s+book|will\s+not\s+(?:book|use|return)|won't\s+(?:book|use|return)|"
    r"uninstall(?:ed|ing)?|deleted?\s+the\s+app|stop(?:ped)?\s+using|do\s+not\s+use|don't\s+use|"
    r"worst|scam|fraud|cheat(?:ed|ing)?|theft|unsafe|harass|refund|money\s+back)\b",
    re.I,
)
_SILENT_CHURN = re.compile(
    r"\b(never\s+again|never\s+book|won't\s+(?:book|use|return)|will\s+not\s+(?:book|use|return)|"
    r"did\s+not\s+(?:book|return|use)\s+again|didn't\s+(?:book|return|use)\s+again|"
    r"stopped\s+using|stop\s+using|uninstall(?:ed)?|deleted?\s+the\s+app|"
    r"switched\s+to|moved\s+to|use\s+(?:a\s+)?local|local\s+(?:vendor|provider|technician)\s+instead)\b",
    re.I,
)


# Manually reviewed exemplars from the read-only corpus analysis. They keep the
# dashboard examples on-topic when generic keyword ranking picks a passing
# mention; the automated fallback still handles any future corpus changes.
_PREFERRED_EXAMPLES: dict[str, tuple[str, ...]] = {
    "support_resolution": ("d0a822613c4f014a9350", "000314dda1cf9c8a4927"),
    "pricing_billing": ("1d39aed5b77917377e8b", "d7549dd1332264400056"),
    "booking_scheduling": ("d0b06959903859052365", "012a1505e77871e2c25d"),
    "service_quality": ("ade626debc1b594118dc", "07448a23aeef52d0e1e5"),
    "trust_safety": ("3c7a44c110c28d3f5883",),
    "materials_damage": ("c95e441d439a5ffc6391",),
    "app_coverage": ("49cc176394e9d734d8d0",),
}

_POSITIVE_CUE = re.compile(
    r"commendable|highly recommend|great experience|excellent service|"
    r"very satisfied|no complaints? at all|thoroughly enjoyed",
    re.I,
)


def _normalize(text: str) -> str:
    return " ".join((text or "").lower().split())


def _short_quote(text: str, limit: int = 360) -> str:
    collapsed = " ".join((text or "").split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 3].rstrip() + "..."


def _empty_data() -> DashboardData:
    """Return an explicit empty state when metadata has not been built yet."""

    return DashboardData(
        total_documents=0,
        total_chunks=0,
        empty_excluded=0,
        non_review_excluded=0,
        owner_reply_excluded=0,
        promo_excluded=0,
        low_information_held_out=0,
        duplicates_removed=0,
        substantive_reviews=0,
        problem_reviews=0,
        multi_theme_reviews=0,
        platforms={},
        themes=(),
    )


def _load_documents(meta_db: Path) -> tuple[dict[str, dict[str, Any]], int]:
    if not meta_db.exists():
        return {}, 0
    conn = sqlite3.connect(str(meta_db))
    try:
        table = conn.execute(
            "select name from sqlite_master where type='table' and name='chunks'"
        ).fetchone()
        if not table:
            return {}, 0
        rows = conn.execute(
            "select doc_id,source_platform,city,service_category,file_family,payload,chunk_id "
            "from chunks order by doc_id,chunk_id"
        ).fetchall()
    finally:
        conn.close()

    documents: dict[str, dict[str, Any]] = {}
    for doc_id, platform, city, category, family, payload_json, chunk_id in rows:
        payload = json.loads(payload_json)
        doc = documents.setdefault(
            doc_id,
            {
                "doc_id": doc_id,
                "platform": platform,
                "city": city or "",
                "category": category or "",
                "family": family,
                "source_file": payload.get("source_file", ""),
                "source_url": payload.get("source_url", ""),
                "author": payload.get("author", ""),
                "rating": payload.get("rating"),
                "parts": [],
            },
        )
        doc["parts"].append((chunk_id, payload.get("text") or ""))

    for doc in documents.values():
        doc["parts"].sort()
        doc["text"] = "\n".join(text for _, text in doc["parts"]).strip()
        doc["norm"] = _normalize(doc["text"])
    return documents, len(rows)


def _is_promo(text: str) -> bool:
    return bool(_LINK_PROMO.search(text)) and len(text) < 220


def _pick_example(items: list[dict[str, Any]], pattern: re.Pattern[str]) -> dict[str, Any]:
    """Pick a compact example with the strongest theme signal."""

    def rank(item: dict[str, Any]) -> tuple[bool, int, int, str]:
        text = item["norm"]
        return (
            bool(_POSITIVE_CUE.search(text)),
            -len(pattern.findall(text)),
            abs(len(text) - 260),
            item["doc_id"],
        )

    return sorted(items, key=rank)[0]


def build_dashboard_data(meta_db: str | Path) -> DashboardData:
    """Build corpus hygiene and top-problem data from indexed metadata."""

    documents, chunk_count = _load_documents(Path(meta_db))
    if not documents:
        return _empty_data()
    counts = Counter(
        empty=0,
        non_review=0,
        owner_reply=0,
        promo=0,
        low_information=0,
    )
    retained: list[dict[str, Any]] = []

    for doc in documents.values():
        text = doc["norm"]
        if not text:
            counts["empty"] += 1
        elif doc["platform"] == "ir_filing":
            counts["non_review"] += 1
        elif _OWNER_RESPONSE.search(text):
            counts["owner_reply"] += 1
        elif _is_promo(text):
            counts["promo"] += 1
        elif _LOW_INFORMATION.match(text):
            counts["low_information"] += 1
        else:
            retained.append(doc)

    by_text: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for doc in retained:
        by_text[doc["norm"]].append(doc)
    deduplicated = [
        sorted(items, key=lambda item: (-len(item["text"]), item["doc_id"]))[0]
        for items in by_text.values()
    ]

    grouped: dict[str, list[dict[str, Any]]] = {
        key: [] for key, _, _ in _THEME_PATTERNS
    }
    multi_theme = 0
    for doc in deduplicated:
        matches = [
            key for key, _, pattern in _THEME_PATTERNS if pattern.search(doc["norm"])
        ]
        if not matches:
            continue
        if len(matches) > 1:
            multi_theme += 1
        grouped[matches[0]].append(doc)

    problem_reviews = sum(len(items) for items in grouped.values())
    all_by_id = {item["doc_id"]: item for item in deduplicated}
    themes: list[ProblemTheme] = []
    for key, title, pattern in _THEME_PATTERNS:
        items = grouped[key]
        if not items:
            continue
        example = next(
            (
                candidate
                for doc_id in _PREFERRED_EXAMPLES.get(key, ())
                if (candidate := all_by_id.get(doc_id)) is not None
                and pattern.search(candidate["norm"])
            ),
            None,
        )
        if example is None:
            example = _pick_example(items, pattern)
        dealbreakers = sum(
            1
            for item in items
            if (isinstance(item.get("rating"), (int, float)) and float(item["rating"]) <= 2.0)
            or bool(_DEALBREAKER.search(item["norm"]))
        )
        silent_churners = sum(1 for item in items if _SILENT_CHURN.search(item["norm"]))
        prevalence = (len(items) / len(deduplicated)) if deduplicated else 0.0
        dealbreaker_pct = (dealbreakers / len(items)) if items else 0.0
        impact_score = round((prevalence * 0.6 + dealbreaker_pct * 0.4) * 100, 1)
        themes.append(
            ProblemTheme(
                key=key,
                title=title,
                count=len(items),
                share=len(items) / problem_reviews if problem_reviews else 0.0,
                platforms=dict(Counter(item["platform"] for item in items).most_common()),
                categories=dict(
                    Counter(item["category"] or "unspecified" for item in items).most_common(6)
                ),
                impact_score=impact_score,
                prevalence_pct=round(prevalence * 100, 1),
                dealbreaker_pct=round(dealbreaker_pct * 100, 1),
                silent_churner_count=silent_churners,
                example_doc_id=example["doc_id"],
                example_platform=example["platform"],
                example_city=example["city"] or "unspecified",
                example_category=example["category"] or "unspecified",
                example_source_url=example.get("source_url", ""),
                example_quote=_short_quote(example["text"]),
            )
        )
    themes.sort(key=lambda theme: (-theme.impact_score, -theme.count))

    return DashboardData(
        total_documents=len(documents),
        total_chunks=chunk_count,
        empty_excluded=counts["empty"],
        non_review_excluded=counts["non_review"],
        owner_reply_excluded=counts["owner_reply"],
        promo_excluded=counts["promo"],
        low_information_held_out=counts["low_information"],
        duplicates_removed=len(retained) - len(deduplicated),
        substantive_reviews=len(deduplicated),
        problem_reviews=problem_reviews,
        multi_theme_reviews=multi_theme,
        platforms=dict(
            Counter(item["platform"] for item in deduplicated).most_common()
        ),
        themes=tuple(themes),
    )
