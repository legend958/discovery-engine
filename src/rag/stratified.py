"""Source-stratified sampling that prevents extreme reviews from dominating."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from src.config import Settings, get_settings
from src.ingestion.models import ChunkRecord
from src.rag.hybrid import Candidate, HybridRetriever, build_hybrid_retriever

STRATA: dict[str, tuple[str, ...]] = {
    "app_map_reviews": ("play_store", "app_store", "google_maps"),
    "community": ("reddit", "youtube"),
    "macro": ("ir_filing",),
}


def stratum_for_platform(platform: str) -> str:
    for name, platforms in STRATA.items():
        if platform in platforms:
            return name
    return "other"


@dataclass
class RetrievalResult:
    chunks: list[ChunkRecord]
    scores: dict[str, float]
    strata_counts: dict[str, int]
    platform_distribution: dict[str, int]
    platform_shares: dict[str, float]
    evidence_distribution: dict[str, Any]
    gaps: list[str]
    raw_top_k: list[str]
    raw_platform_distribution: dict[str, int]


class StratifiedRetriever:
    """Retrieve per source stratum, then fill remaining slots by fused rank."""

    def __init__(
        self,
        hybrid: HybridRetriever,
        settings: Settings | None = None,
        min_quota: int | None = None,
    ) -> None:
        self.hybrid = hybrid
        self.settings = settings or get_settings()
        self.min_quota = (
            self.settings.stratum_min_quota if min_quota is None else min_quota
        )

    def retrieve(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> RetrievalResult:
        limit = top_k or self.settings.top_k
        quota = max(0, self.min_quota)
        pool_limit = max(limit * 3, limit + quota * 3, 10)
        pool = self.hybrid.retrieve(query, filters, pool_limit)
        raw = pool[:limit]

        cache: dict[str, ChunkRecord | None] = {}

        def get_chunk(chunk_id: str) -> ChunkRecord | None:
            if chunk_id not in cache:
                cache[chunk_id] = self.hybrid.metadata.get(chunk_id)
            return cache[chunk_id]

        stratum_of: dict[str, str] = {}
        candidates_by_stratum: dict[str, list[Candidate]] = {}
        gaps: list[str] = []

        for name, platforms in STRATA.items():
            hits = self.hybrid.retrieve(
                query,
                filters,
                top_k=max(limit, quota * 2, 10),
                platform=platforms,
            )
            candidates_by_stratum[name] = hits
            if not hits:
                gaps.append(f"stratum '{name}' has no candidates under the current filters")
            elif len(hits) < quota:
                gaps.append(
                    f"stratum '{name}' had {len(hits)} candidates, below quota {quota}; "
                    f"{quota - len(hits)} slots were redistributed by fused relevance"
                )
            for hit in hits:
                chunk = get_chunk(hit.chunk_id)
                if chunk is not None:
                    stratum_of[hit.chunk_id] = stratum_for_platform(chunk.source_platform)

        active_strata = [name for name, hits in candidates_by_stratum.items() if hits]
        effective_quota = (
            min(quota, max(1, limit // len(active_strata))) if active_strata else 0
        )

        quota_selected: dict[str, Candidate] = {}
        for name, hits in candidates_by_stratum.items():
            taken = 0
            for hit in hits:
                if taken >= effective_quota:
                    break
                if hit.chunk_id not in quota_selected:
                    quota_selected[hit.chunk_id] = hit
                    taken += 1

        fill_selected: list[Candidate] = []
        for hit in pool:
            if len(quota_selected) + len(fill_selected) >= limit:
                break
            if hit.chunk_id in quota_selected:
                continue
            fill_selected.append(hit)
            chunk = get_chunk(hit.chunk_id)
            if chunk is not None:
                stratum_of.setdefault(
                    hit.chunk_id, stratum_for_platform(chunk.source_platform)
                )

        # Quota items come first so a global score sort cannot drop the
        # deliberately reserved evidence; remaining slots follow fused rank.
        ordered = sorted(quota_selected.values(), key=lambda item: item.score, reverse=True)
        ordered.extend(fill_selected[: max(0, limit - len(ordered))])
        chunks = [chunk for item in ordered if (chunk := get_chunk(item.chunk_id)) is not None]

        raw_chunks = [
            chunk for item in raw if (chunk := get_chunk(item.chunk_id)) is not None
        ]
        raw_distribution = Counter(chunk.source_platform for chunk in raw_chunks)

        if "youtube" not in {
            chunk.source_platform for chunk in chunks + raw_chunks
        }:
            gaps.append(
                "no youtube evidence in the retrieved or raw top-k results; "
                "community evidence is limited to reddit for this query/filter "
                "(observability gap)"
            )

        platform_counts = Counter(chunk.source_platform for chunk in chunks)
        strata_counts = Counter(
            stratum_of.get(item.chunk_id, "other") for item in ordered
        )
        shares = {
            platform: round(count / len(chunks), 4) if chunks else 0.0
            for platform, count in platform_counts.items()
        }

        return RetrievalResult(
            chunks=chunks,
            scores={item.chunk_id: item.score for item in ordered},
            strata_counts=dict(strata_counts),
            platform_distribution=dict(platform_counts),
            platform_shares=shares,
            evidence_distribution={
                "counts": dict(platform_counts),
                "shares": shares,
                "strata": dict(strata_counts),
                "gaps": gaps,
            },
            gaps=gaps,
            raw_top_k=[item.chunk_id for item in raw],
            raw_platform_distribution=dict(raw_distribution),
        )


def build_stratified_retriever(
    settings: Settings | None = None,
) -> StratifiedRetriever:
    config = settings or get_settings()
    return StratifiedRetriever(build_hybrid_retriever(config), config)
