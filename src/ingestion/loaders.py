"""Corpus loading pipeline: discover -> extract -> tag -> chunk.

Phase 1 only builds normalized `ChunkRecord`s and an `IngestionReport`.
Phase 2 will add persistence/indexing via `src/ingestion/indexer.py`.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

from src.config import Settings, get_settings
from src.ingestion.column_maps import (
    discover_corpus_files,
    extract_raw_review,
    read_csv_rows,
)
from src.ingestion.metadata_tagger import Enricher, tag_review
from src.ingestion.models import (
    ChunkRecord,
    IngestionError,
    IngestionReport,
    RawReview,
)
from src.ingestion.normalizer import chunk_text


def make_doc_id(family: str, source_file: str, row_index: int, author: str, text: str) -> str:
    """Stable ID derived from source position and content prefix."""
    payload = f"{family}|{source_file}|{row_index}|{author}|{text[:120]}"
    return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()[:20]


def _records_from_raw(
    raw: RawReview,
    settings: Settings,
    enricher: Enricher | None,
    precomputed_chunks: list[str] | None = None,
) -> tuple[list[ChunkRecord], dict[str, object]]:
    tags = tag_review(raw, settings, enricher)
    text = str(tags.pop("text"))
    chunks = precomputed_chunks if precomputed_chunks is not None else chunk_text(text, settings.chunk_size)
    doc_id = make_doc_id(
        raw.family, raw.source_file, raw.row_index, str(tags.get("author", "")), text
    )
    records = [
        ChunkRecord(
            doc_id=doc_id,
            chunk_id=f"{doc_id}:{index}",
            text=chunk,
            **tags,
        )
        for index, chunk in enumerate(chunks)
    ]
    return records, {
        "has_verbatim_text": bool(tags.get("has_verbatim_text")),
        "metadata_origin": tags.get("metadata_origin", "deterministic"),
    }


def _load_markdown(
    path: Path,
    settings: Settings,
    enricher: Enricher | None,
) -> tuple[list[ChunkRecord], dict[str, object]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return [], {"has_verbatim_text": False, "metadata_origin": "deterministic"}

    from src.ingestion.normalizer import clean_text

    cleaned, _ = clean_text(text)
    chunks = chunk_text(cleaned, settings.chunk_size)
    records: list[ChunkRecord] = []
    for index, chunk in enumerate(chunks):
        raw = RawReview(
            family="ir",
            source_file=path.name,
            row_index=index,
            source_ref=f"ir:{path.name}:{index}",
            author="Urban Company",
            text=chunk,
            city_raw="Pan-India",
            category_raw="other",
        )
        batch, _ = _records_from_raw(raw, settings, enricher, precomputed_chunks=[chunk])
        records.extend(batch)
    return records, {"has_verbatim_text": True, "metadata_origin": "deterministic"}


def load_corpus(
    settings: Settings | None = None,
    enricher: Enricher | None = None,
) -> tuple[list[ChunkRecord], IngestionReport]:
    """Load every configured corpus file into normalized chunks."""
    config = settings or get_settings()
    files = discover_corpus_files(config.corpus_dir, config.file_families)

    report = IngestionReport(
        files_seen=[path.name for _, path in files],
        files_by_family=dict(Counter(family for family, _ in files)),
    )
    if not any(family == "youtube" for family, _ in files):
        report.coverage_gaps.append(
            "urban_company_youtube_comments.csv is referenced by the problem "
            "statement but is absent from the corpus"
        )

    chunks: list[ChunkRecord] = []
    platform_counts: Counter[str] = Counter()
    enrichment_counts: Counter[str] = Counter()

    for family, path in files:
        try:
            if family == "ir":
                batch, info = _load_markdown(path, config, enricher)
                for record in batch:
                    chunks.append(record)
                    platform_counts[record.source_platform] += 1
                report.records_indexed += len(batch)
                enrichment_counts[str(info["metadata_origin"])] += len(batch)
                continue

            fieldnames, rows = read_csv_rows(path)
            for row_index, row in enumerate(rows):
                raw = extract_raw_review(family, path, fieldnames, row, row_index)
                if raw is None:
                    report.records_skipped += 1
                    continue
                batch, info = _records_from_raw(raw, config, enricher)
                if not info["has_verbatim_text"]:
                    report.quote_less_count += 1
                for record in batch:
                    chunks.append(record)
                    platform_counts[record.source_platform] += 1
                report.records_indexed += 1
                enrichment_counts[str(info["metadata_origin"])] += 1
        except Exception as exc:  # noqa: BLE001 - keep ingesting other files
            report.errors.append(
                IngestionError(source_file=path.name, message=f"{type(exc).__name__}: {exc}")
            )

    report.chunks_indexed = len(chunks)
    report.chunks_by_platform = dict(platform_counts)
    report.enrichment_counts = dict(enrichment_counts)
    return chunks, report
