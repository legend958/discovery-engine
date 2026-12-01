"""Tests for plain-text chunk and embedding export."""

from __future__ import annotations

from typing import Any

from src.api.cli import main as cli_main
from src.config import Settings
from src.ingestion.export import TextExportReport, export_chunks_to_text
from src.ingestion.models import ChunkRecord

TEXT = "After the booking was complete the team sent a confirmation."


def _chunk() -> ChunkRecord:
    return ChunkRecord(
        doc_id="export-doc-1",
        chunk_id="export-doc-1:0",
        text=TEXT,
        source_platform="play_store",
        city="Bengaluru",
        service_category="plumbing",
        source_url="https://example.com/review/1",
        source_file="play.csv",
        source_ref="row-2",
        rating=5.0,
        author="Tester",
    )


def _settings(tmp_path: Any) -> Settings:
    return Settings(
        _env_file=None,
        corpus_dir=tmp_path / "docs",
        vector_dir=tmp_path / "chroma",
        meta_db=tmp_path / "metadata.sqlite",
        bm25_index=tmp_path / "bm25.pkl",
        embedding_dim=4,
    )


def test_export_writes_chunks_and_embeddings_as_text(tmp_path: Any, monkeypatch: Any) -> None:
    chunk = _chunk()
    vector = [0.1, -0.2, 0.3, -0.4]

    class FakeMetaStore:
        def all_ids(self) -> list[str]:
            return [chunk.chunk_id]

        def get(self, chunk_id: str) -> ChunkRecord | None:
            return chunk if chunk_id == chunk.chunk_id else None

    class FakeChromaStore:
        def get_all(self) -> dict[str, list[float]]:
            return {chunk.chunk_id: vector}

    monkeypatch.setattr(
        "src.ingestion.export.SQLiteMetaStore", lambda _: FakeMetaStore()
    )
    monkeypatch.setattr(
        "src.ingestion.export.ChromaStore", lambda _: FakeChromaStore()
    )

    report = export_chunks_to_text(
        settings=_settings(tmp_path), output_dir=tmp_path / "data"
    )

    assert report.chunks_written == 1
    assert report.embeddings_written == 1
    assert report.embedding_dim == 4
    assert report.missing_embeddings == []

    chunks_text = (tmp_path / "data" / "chunks.txt").read_text(encoding="utf-8")
    assert "doc_id: export-doc-1" in chunks_text
    assert "source_platform: play_store" in chunks_text
    assert "city: Bengaluru" in chunks_text
    assert f"text:\n{TEXT}" in chunks_text
    assert "embedding_source: local_hash_unigram_bigram" in chunks_text
    assert "0.100000 -0.200000 0.300000 -0.400000" in chunks_text

    vector_lines = (tmp_path / "data" / "embeddings.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    assert vector_lines[0].startswith("# Stored embeddings")
    assert vector_lines[1].startswith("# Format:")
    assert vector_lines[-1] == "export-doc-1:0\t4\t0.100000 -0.200000 0.300000 -0.400000"


def test_export_reports_missing_embeddings(tmp_path: Any, monkeypatch: Any) -> None:
    chunk = _chunk()

    class FakeMetaStore:
        def all_ids(self) -> list[str]:
            return [chunk.chunk_id]

        def get(self, chunk_id: str) -> ChunkRecord | None:
            return chunk if chunk_id == chunk.chunk_id else None

    class FakeChromaStore:
        def get_all(self) -> dict[str, list[float]]:
            return {}

    monkeypatch.setattr(
        "src.ingestion.export.SQLiteMetaStore", lambda _: FakeMetaStore()
    )
    monkeypatch.setattr(
        "src.ingestion.export.ChromaStore", lambda _: FakeChromaStore()
    )

    report = export_chunks_to_text(
        settings=_settings(tmp_path), output_dir=tmp_path / "data"
    )
    assert report.chunks_written == 1
    assert report.embeddings_written == 0
    assert report.missing_embeddings == [chunk.chunk_id]
    assert "embedding: MISSING" in (
        tmp_path / "data" / "chunks.txt"
    ).read_text(encoding="utf-8")


def test_cli_export_chunks_command(tmp_path: Any, monkeypatch: Any, capsys: Any) -> None:
    settings = _settings(tmp_path)
    report = TextExportReport(
        chunks_file=str(tmp_path / "data" / "chunks.txt"),
        embeddings_file=str(tmp_path / "data" / "embeddings.txt"),
        chunks_written=2,
        embeddings_written=2,
        embedding_dim=384,
        missing_embeddings=[],
    )

    monkeypatch.setattr("src.api.cli.get_settings", lambda: settings)
    monkeypatch.setattr(
        "src.api.cli.export_chunks_to_text", lambda **_: report
    )

    assert cli_main(["export-chunks", "--limit", "2"]) == 0
    output = capsys.readouterr().out
    assert "chunks.txt (2)" in output
    assert "embeddings.txt (2, dim=384)" in output
