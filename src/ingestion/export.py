"""Plain-text export of normalized chunks and their stored embeddings.

The chunking/indexing step is complete once ``python -m src.api.cli ingest``
has run; its artifacts live in Chroma/SQLite/BM25 under ``.store/``. This module
makes those artifacts directly inspectable as text files under ``data/``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from src.config import PROJECT_ROOT, Settings, get_settings
from src.ingestion.models import ChunkRecord
from src.rag.chroma_store import ChromaStore
from src.rag.sqlite_meta import SQLiteMetaStore

EMBEDDING_SOURCE = "local_hash_unigram_bigram"
VECTOR_VALUES_PER_LINE = 16


@dataclass(frozen=True)
class TextExportReport:
    """Summary of the text export."""

    chunks_file: str
    embeddings_file: str
    chunks_written: int
    embeddings_written: int
    embedding_dim: int
    missing_embeddings: list[str]


def _format_vector(vector: Sequence[float]) -> str:
    """Wrap long vectors so the text file is readable in a normal editor."""
    return "\n".join(
        "    " + " ".join(
            f"{value:.6f}"
            for value in vector[start : start + VECTOR_VALUES_PER_LINE]
        )
        for start in range(0, len(vector), VECTOR_VALUES_PER_LINE)
    )


def _chunk_block(chunk: ChunkRecord, vector: Sequence[float] | None) -> str:
    fields = [
        ("chunk_id", chunk.chunk_id),
        ("doc_id", chunk.doc_id),
        ("source_platform", chunk.source_platform),
        ("city", chunk.city or "(missing in source)"),
        ("service_category", chunk.service_category),
        ("source_url", chunk.source_url or "(missing in source)"),
        ("source_file", chunk.source_file or "(unknown)"),
        ("source_ref", chunk.source_ref or "(unknown)"),
        ("rating", "" if chunk.rating is None else str(chunk.rating)),
        ("has_verbatim_text", str(chunk.has_verbatim_text)),
        (
            "behavioral_signals",
            json.dumps(chunk.behavioral_signals.model_dump(), sort_keys=True),
        ),
    ]
    lines = ["=" * 78]
    lines.extend(f"{name}: {value}" for name, value in fields)
    lines.extend(
        [
            "embedding_source: " + EMBEDDING_SOURCE,
            "embedding_dim: " + (str(len(vector)) if vector else "0"),
            "text:",
            chunk.text,
        ]
    )
    if vector is None:
        lines.append("embedding: MISSING")
    else:
        lines.extend(["embedding:", _format_vector(vector)])
    lines.append("")
    return "\n".join(lines)


def export_chunks_to_text(
    *,
    settings: Settings | None = None,
    output_dir: str | Path | None = None,
    limit: int | None = None,
) -> TextExportReport:
    """Write all indexed chunks and vectors to ``data/*.txt``.

    ``limit`` is useful for a quick sample (for example ``limit=5``); by default
    every chunk in the SQLite metadata store is exported.
    """
    config = settings or get_settings()
    target = Path(output_dir) if output_dir is not None else PROJECT_ROOT / "data"
    target.mkdir(parents=True, exist_ok=True)

    metadata = SQLiteMetaStore(config.meta_db)
    chunks_by_id = {
        chunk_id: chunk
        for chunk_id in metadata.all_ids()
        if (chunk := metadata.get(chunk_id)) is not None
    }
    embeddings_by_id = ChromaStore(config.vector_dir).get_all()

    chunk_ids = sorted(chunks_by_id)
    if limit is not None:
        chunk_ids = chunk_ids[: max(0, limit)]

    chunks_file = target / "chunks.txt"
    embeddings_file = target / "embeddings.txt"
    missing: list[str] = []
    embedding_dim = 0
    written_embeddings = 0

    with chunks_file.open("w", encoding="utf-8", newline="\n") as chunks_out, \
            embeddings_file.open("w", encoding="utf-8", newline="\n") as vectors_out:
        chunks_out.write(
            "# Normalized chunks from the indexed corpus.\n"
            "# One block per chunk; text is the verbatim stored chunk text.\n"
            "# Embeddings are " + EMBEDDING_SOURCE + " vectors from ChromaDB.\n\n"
        )
        vectors_out.write(
            "# Stored embeddings, one chunk per line.\n"
            "# Format: chunk_id <TAB> embedding_dim <TAB> space-separated floats\n"
        )

        for chunk_id in chunk_ids:
            chunk = chunks_by_id[chunk_id]
            vector = embeddings_by_id.get(chunk_id)
            chunks_out.write(_chunk_block(chunk, vector))

            if vector is None:
                missing.append(chunk_id)
                continue
            if embedding_dim == 0:
                embedding_dim = len(vector)
            written_embeddings += 1
            vectors_out.write(
                f"{chunk_id}\t{len(vector)}\t"
                + " ".join(f"{value:.6f}" for value in vector)
                + "\n"
            )

    return TextExportReport(
        chunks_file=str(chunks_file),
        embeddings_file=str(embeddings_file),
        chunks_written=len(chunk_ids),
        embeddings_written=written_embeddings,
        embedding_dim=embedding_dim,
        missing_embeddings=missing,
    )
