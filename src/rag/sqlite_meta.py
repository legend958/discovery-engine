"""SQLite-backed metadata store holding full chunk payloads."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Iterable

from src.ingestion.models import ChunkRecord
from src.rag.store import FILTERABLE_FIELDS, MetadataStore, normalize_filters

BEHAVIORAL_SIGNALS = {
    "repeat_user_signal",
    "churn_signal",
    "offline_alternative_mentioned",
    "post_service_expectation",
    "unmet_need",
}

_UPSERT_SQL = """
INSERT INTO chunks (
    chunk_id, doc_id, source_platform, city, service_category,
    file_family, has_verbatim_text, payload
) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(chunk_id) DO UPDATE SET
    doc_id = excluded.doc_id,
    source_platform = excluded.source_platform,
    city = excluded.city,
    service_category = excluded.service_category,
    file_family = excluded.file_family,
    has_verbatim_text = excluded.has_verbatim_text,
    payload = excluded.payload
"""


class SQLiteMetaStore(MetadataStore):
    def __init__(self, db_path: Path | str) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    source_platform TEXT NOT NULL,
                    city TEXT NOT NULL,
                    service_category TEXT NOT NULL,
                    file_family TEXT NOT NULL,
                    has_verbatim_text INTEGER NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            for column in (
                "doc_id",
                "source_platform",
                "city",
                "service_category",
                "file_family",
            ):
                connection.execute(
                    f"CREATE INDEX IF NOT EXISTS idx_chunks_{column} ON chunks ({column})"
                )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def upsert(self, chunks: Iterable[ChunkRecord]) -> int:
        rows = [
            (
                chunk.chunk_id,
                chunk.doc_id,
                chunk.source_platform,
                chunk.city,
                chunk.service_category,
                chunk.file_family,
                int(chunk.has_verbatim_text),
                chunk.model_dump_json(),
            )
            for chunk in chunks
        ]
        with self._connect() as connection:
            connection.executemany(_UPSERT_SQL, rows)
        return len(rows)

    def get(self, chunk_id: str) -> ChunkRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT payload FROM chunks WHERE chunk_id = ?", (chunk_id,)
            ).fetchone()
        return ChunkRecord.model_validate_json(row[0]) if row else None

    def filter_ids(self, filters: dict[str, Any] | None) -> set[str]:
        normalized = normalize_filters(filters)
        clauses: list[str] = []
        params: list[Any] = []
        for key in FILTERABLE_FIELDS:
            values = normalized.get(key)
            if not values:
                continue
            placeholders = ", ".join("?" for _ in values)
            clauses.append(f"{key} IN ({placeholders})")
            params.extend(values)
        if "has_verbatim_text" in normalized:
            clauses.append("has_verbatim_text = ?")
            params.append(int(normalized["has_verbatim_text"]))
        signal = normalized.get("behavioral_signal")
        if signal in BEHAVIORAL_SIGNALS:
            clauses.append(f"json_extract(payload, '$.behavioral_signals.{signal}') = 1")

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT chunk_id FROM chunks {where}", params
            ).fetchall()
        return {row[0] for row in rows}

    def count(self) -> int:
        with self._connect() as connection:
            return int(connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def all_ids(self) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute("SELECT chunk_id FROM chunks").fetchall()
        return [row[0] for row in rows]

    def clear(self) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM chunks")
