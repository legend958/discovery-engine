"""Theme quantification: frequency, share and severity (PRD FR-5.2)."""

from __future__ import annotations

import re
from collections import Counter
from typing import Sequence

from src.analysis.gaps import is_customer_chunk
from src.analysis.models import Citation, Theme, ThemeMetrics
from src.ingestion.models import ChunkRecord

NEGATIVE_TEXT_PATTERN = re.compile(
    r"\b(worst|poor|bad|never|issue|problem|disappointing|cheated|failed|failure|"
    r"unreliable|ignored|damage|wrong|rescheduled|cancelled)\b",
    re.IGNORECASE,
)


class Quantifier:
    """Quantify grounded themes against an explicit reviewed-record denominator."""

    def quantify(
        self,
        themes: Sequence[Theme],
        reviewed_chunks: Sequence[ChunkRecord] | None = None,
        denominator: int | None = None,
        denominator_note: str | None = None,
    ) -> list[ThemeMetrics]:
        reviewed = [
            chunk for chunk in (reviewed_chunks or []) if is_customer_chunk(chunk)
        ]
        if denominator is None:
            denominator = len(reviewed)
        denominator = max(0, denominator)

        if denominator_note is None:
            denominator_note = (
                f"denominator={denominator} reviewed customer chunks with verbatim "
                "text in the current corpus; frequency=distinct cited chunk ids"
            )

        city_denominators = Counter(chunk.city or "unspecified" for chunk in reviewed)
        category_denominators = Counter(
            chunk.service_category for chunk in reviewed
        )

        metrics: list[ThemeMetrics] = []
        for theme in themes:
            citations = list(theme.citations)
            frequency = len({citation.chunk_id for citation in citations})
            share = round(frequency / denominator, 4) if denominator else 0.0

            city_counts = Counter(
                citation.city or "unspecified" for citation in citations
            )
            category_counts = Counter(
                citation.service_category for citation in citations
            )
            city_shares = {
                city: round(count / city_denominators[city], 4)
                for city, count in sorted(city_counts.items())
                if city_denominators.get(city)
            }
            category_shares = {
                category: round(count / category_denominators[category], 4)
                for category, count in sorted(category_counts.items())
                if category_denominators.get(category)
            }

            metrics.append(
                ThemeMetrics(
                    theme_id=theme.theme_id,
                    frequency=frequency,
                    denominator=denominator,
                    share=share,
                    city_shares=city_shares,
                    service_category_shares=category_shares,
                    severity=self._severity(theme),
                    denominator_note=denominator_note,
                    citations=citations,
                )
            )
        return metrics

    def _severity(self, theme: Theme) -> float:
        values: list[float] = []
        for claim in theme.claims:
            evidence_values = [self._citation_severity(c) for c in claim.citations]
            base = max(evidence_values) if evidence_values else 0.0
            if base == 0.0:
                base = 0.7 if NEGATIVE_TEXT_PATTERN.search(claim.statement) else 0.2
            # Inferred statements must not inflate severity.
            weight = 0.6 if claim.observation_status == "inferred" else 1.0
            values.append(base * weight)
        if not values:
            return 0.0
        return round(sum(values) / len(values), 3)

    @staticmethod
    def _citation_severity(citation: Citation) -> float:
        rating = citation.rating
        if rating is None:
            base = 0.0
        elif rating <= 1:
            base = 1.0
        elif rating <= 2:
            base = 0.8
        elif rating <= 3:
            base = 0.5
        elif rating <= 4:
            base = 0.2
        else:
            base = 0.1

        if citation.churn_signal:
            base += 0.3
        if citation.unmet_need:
            base += 0.2
        return round(min(base, 1.0), 3)
