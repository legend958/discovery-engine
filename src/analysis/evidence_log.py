"""Evidence ledger with 1:1 insight, theme and score citation linkage."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Sequence

from src.analysis.models import (
    Citation,
    EvidenceEntry,
    Insight,
    Opportunity,
    RejectedIdea,
    Theme,
)


def citation_key(citation: Citation) -> tuple[Any, ...]:
    """Stable identity for a citation, used to enforce 1:1 linkage."""
    return (
        citation.doc_id,
        citation.chunk_id,
        citation.source_platform,
        citation.city,
        citation.service_category,
        citation.source_url,
        citation.author,
        citation.quote,
        citation.rating,
        citation.churn_signal,
        citation.unmet_need,
        citation.post_service_expectation,
        citation.offline_alternative_mentioned,
    )


class EvidenceLedgerError(ValueError):
    """Raised when the evidence ledger is inconsistent."""


class EvidenceLog:
    """Append-only ledger of insight/theme/score → citation entries.

    Entry layers are distinguished by `theme_id`/`score_id`. Each layer must
    match its source objects 1:1, which makes FR-5.4 and SC-4 machine-checkable
    rather than a documentation promise. Rejected ideas are kept for audit.
    """

    def __init__(self) -> None:
        self.entries: list[EvidenceEntry] = []
        self.rejections: list[RejectedIdea] = []

    @staticmethod
    def insight_id(insight: Insight, run_id: str = "default") -> str:
        filters = "|".join(
            f"{key}={insight.segment_filters[key]}"
            for key in sorted(insight.segment_filters)
        )
        suffix = f":{filters}" if filters else ""
        return f"{run_id}:{insight.question_id}{suffix}"

    @staticmethod
    def score_id(opportunity: Opportunity) -> str:
        return f"score:{opportunity.opportunity_id}"

    def _append(self, entry: EvidenceEntry) -> EvidenceEntry:
        key = (
            entry.insight_id,
            entry.claim_id,
            citation_key(entry.citation),
            entry.theme_id,
            entry.score_id,
        )
        if any(
            (
                existing.insight_id,
                existing.claim_id,
                citation_key(existing.citation),
                existing.theme_id,
                existing.score_id,
            )
            == key
            for existing in self.entries
        ):
            raise EvidenceLedgerError(
                f"duplicate evidence entry for {entry.claim_id} / "
                f"{entry.citation.doc_id}"
            )
        self.entries.append(entry)
        return entry

    def log_insight(self, insight: Insight, run_id: str = "default") -> list[EvidenceEntry]:
        """Append one base entry per claim citation and return the new entries."""
        insight_id = self.insight_id(insight, run_id)
        created: list[EvidenceEntry] = []
        for claim_index, claim in enumerate(insight.claims, start=1):
            claim_id = f"{insight_id}:c{claim_index}"
            for citation in claim.citations:
                created.append(
                    self._append(
                        EvidenceEntry(
                            insight_id=insight_id,
                            claim_id=claim_id,
                            citation=citation,
                        )
                    )
                )
        return created

    def log_insights(
        self, insights: Iterable[Insight], run_id: str = "default"
    ) -> list[EvidenceEntry]:
        created: list[EvidenceEntry] = []
        for insight in insights:
            created.extend(self.log_insight(insight, run_id))
        return created

    @staticmethod
    def _source_ids(
        citation: Citation, insights: Sequence[Insight], run_id: str
    ) -> tuple[str, str]:
        """Find the insight/claim that originally grounded a citation."""
        key = citation_key(citation)
        for insight in insights:
            insight_id = EvidenceLog.insight_id(insight, run_id)
            for claim_index, claim in enumerate(insight.claims, start=1):
                if any(citation_key(item) == key for item in claim.citations):
                    return insight_id, f"{insight_id}:c{claim_index}"
        raise EvidenceLedgerError(
            f"citation {citation.doc_id}/{citation.chunk_id} has no source insight claim"
        )

    def log_themes(
        self, themes: Iterable[Theme], insights: Sequence[Insight], run_id: str = "default"
    ) -> list[EvidenceEntry]:
        """Append one theme entry per cited verbatim quote."""
        created: list[EvidenceEntry] = []
        for theme in themes:
            for citation in theme.citations:
                insight_id, claim_id = self._source_ids(citation, insights, run_id)
                created.append(
                    self._append(
                        EvidenceEntry(
                            insight_id=insight_id,
                            claim_id=claim_id,
                            citation=citation,
                            theme_id=theme.theme_id,
                        )
                    )
                )
        return created

    def log_scores(
        self,
        opportunities: Iterable[Opportunity],
        insights: Sequence[Insight],
        run_id: str = "default",
    ) -> list[EvidenceEntry]:
        """Append one score entry per opportunity citation."""
        created: list[EvidenceEntry] = []
        for opportunity in opportunities:
            score_id = self.score_id(opportunity)
            for citation in opportunity.citations:
                insight_id, claim_id = self._source_ids(citation, insights, run_id)
                created.append(
                    self._append(
                        EvidenceEntry(
                            insight_id=insight_id,
                            claim_id=claim_id,
                            citation=citation,
                            theme_id=opportunity.theme_id,
                            score_id=score_id,
                        )
                    )
                )
        return created

    def log_rejections(self, rejections: Iterable[RejectedIdea]) -> list[RejectedIdea]:
        """Record rejected ideas with their reasons; never silently drop them."""
        created: list[RejectedIdea] = []
        for rejection in rejections:
            if any(item.idea_id == rejection.idea_id for item in self.rejections):
                raise EvidenceLedgerError(
                    f"duplicate rejected idea '{rejection.idea_id}'"
                )
            self.rejections.append(rejection)
            created.append(rejection)
        return created

    def entries_for(self, insight_id: str) -> list[EvidenceEntry]:
        return [entry for entry in self.entries if entry.insight_id == insight_id]

    def validate(
        self,
        insights: Sequence[Insight],
        themes: Sequence[Theme] = (),
        opportunities: Sequence[Opportunity] = (),
        rejections: Sequence[RejectedIdea] = (),
        run_id: str = "default",
    ) -> None:
        """Raise if any evidence layer is not 1:1 consistent."""
        issues: list[str] = []
        insight_list = list(insights)
        expected_ids = {self.insight_id(insight, run_id) for insight in insight_list}

        for insight in insight_list:
            insight_id = self.insight_id(insight, run_id)
            flat_keys = [citation_key(citation) for citation in insight.citations]
            claim_keys = [
                citation_key(citation)
                for claim in insight.claims
                for citation in claim.citations
            ]
            if len(set(flat_keys)) != len(flat_keys):
                issues.append(f"{insight_id}: duplicate citation in insight.citations")
            if len(set(claim_keys)) != len(claim_keys):
                issues.append(f"{insight_id}: citation reused across claims")
            if set(flat_keys) != set(claim_keys):
                issues.append(
                    f"{insight_id}: insight.citations do not match claim citations 1:1"
                )

        source_pairs = set()
        for insight in insight_list:
            insight_id = self.insight_id(insight, run_id)
            for claim_index, claim in enumerate(insight.claims, start=1):
                source_pairs.add((insight_id, f"{insight_id}:c{claim_index}"))

        base_entries = [
            entry
            for entry in self.entries
            if entry.theme_id is None and entry.score_id is None
        ]
        if {entry.insight_id for entry in base_entries} - expected_ids:
            issues.append("orphan base ledger entries")
        if any(
            (entry.insight_id, entry.claim_id) not in source_pairs
            for entry in base_entries
        ):
            issues.append("base entries reference unknown insight/claim ids")

        base_counts = Counter(
            (entry.insight_id, entry.claim_id, citation_key(entry.citation))
            for entry in base_entries
        )
        if any(count != 1 for count in base_counts.values()):
            issues.append("duplicate base entries detected in evidence ledger")
        for insight_id in expected_ids:
            expected_count = sum(
                len(insight.citations)
                for insight in insight_list
                if self.insight_id(insight, run_id) == insight_id
            )
            actual_count = sum(
                1 for entry in base_entries if entry.insight_id == insight_id
            )
            if expected_count != actual_count:
                issues.append(
                    f"{insight_id}: expected {expected_count} base evidence entries, "
                    f"found {actual_count}"
                )

        theme_entries = [
            entry
            for entry in self.entries
            if entry.theme_id is not None and entry.score_id is None
        ]
        expected_themes = Counter(
            (theme.theme_id, citation_key(citation))
            for theme in themes
            for citation in theme.citations
        )
        actual_themes = Counter(
            (entry.theme_id, citation_key(entry.citation)) for entry in theme_entries
        )
        if expected_themes != actual_themes:
            issues.append("theme evidence entries do not match theme citations 1:1")
        if any(
            (entry.insight_id, entry.claim_id) not in source_pairs
            for entry in theme_entries
        ):
            issues.append("theme entries reference unknown insight/claim ids")

        score_entries = [
            entry for entry in self.entries if entry.score_id is not None
        ]
        expected_scores = Counter(
            (self.score_id(opportunity), citation_key(citation))
            for opportunity in opportunities
            for citation in opportunity.citations
        )
        actual_scores = Counter(
            (entry.score_id, citation_key(entry.citation)) for entry in score_entries
        )
        if expected_scores != actual_scores:
            issues.append("score evidence entries do not match opportunity citations 1:1")
        if any(entry.theme_id is None for entry in score_entries):
            issues.append("score entries are missing theme_id")

        expected_rejection_ids = {item.idea_id for item in rejections}
        actual_rejection_ids = {item.idea_id for item in self.rejections}
        if expected_rejection_ids != actual_rejection_ids:
            issues.append(
                "rejected ideas in ledger do not match the ranking result"
            )
        if any(not item.reasons for item in self.rejections):
            issues.append("rejected ideas must record a reason")

        if issues:
            raise EvidenceLedgerError("; ".join(issues))

    def to_rows(self) -> list[dict[str, Any]]:
        """Flatten citation entries for CSV export in a later phase."""
        return [
            {
                "insight_id": entry.insight_id,
                "claim_id": entry.claim_id,
                "theme_id": entry.theme_id or "",
                "score_id": entry.score_id or "",
                "doc_id": entry.citation.doc_id,
                "chunk_id": entry.citation.chunk_id,
                "source_platform": entry.citation.source_platform,
                "city": entry.citation.city,
                "service_category": entry.citation.service_category,
                "source_url": entry.citation.source_url,
                "author": entry.citation.author,
                "quote": entry.citation.quote,
            }
            for entry in self.entries
        ]

    def rejection_rows(self) -> list[dict[str, Any]]:
        """Flatten auditable rejections for CSV export in a later phase."""
        return [
            {
                "idea_id": item.idea_id,
                "idea": item.idea,
                "theme_id": item.theme_id or "",
                "reasons": "; ".join(item.reasons),
            }
            for item in self.rejections
        ]
