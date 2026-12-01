"""Phase 0 smoke tests: configuration, paths, corpus discovery, providers."""

from __future__ import annotations

import pytest

from src.config import PROJECT_ROOT, Settings, get_settings
from src.rag.providers import (
    get_embeddings,
    get_llm,
    resolve_embedding_provider,
    resolve_llm_provider,
)

EXPECTED_CORPUS_FILES = (
    "apps.csv",
    "play.csv",
    "google.csv",
    "urbancompany.csv",
    "urban_company_reddit_threads.csv",
    "urban_company_shareholder_letters_and_transcripts.md",
    "problemstatement.txt",
)


def test_corpus_dir_defaults_to_docs_under_project_root() -> None:
    settings = Settings(_env_file=None)
    assert settings.corpus_dir == PROJECT_ROOT / "docs"
    assert settings.corpus_dir.parent == PROJECT_ROOT


def test_relative_store_paths_resolve_from_project_root() -> None:
    settings = Settings(_env_file=None)
    assert settings.vector_dir == PROJECT_ROOT / ".store" / "chroma"
    assert settings.meta_db == PROJECT_ROOT / ".store" / "metadata.sqlite"
    assert settings.bm25_index == PROJECT_ROOT / ".store" / "bm25.pkl"


def test_expected_corpus_files_are_discoverable() -> None:
    corpus = get_settings().corpus_dir
    missing = [name for name in EXPECTED_CORPUS_FILES if not (corpus / name).exists()]
    assert not missing, f"Missing corpus files: {missing}"


def test_file_families_are_parsed() -> None:
    settings = Settings(_env_file=None, corpus_file_families="apps, play,export ,")
    assert settings.file_families == ("apps", "play", "export")


def test_provider_specs_resolve_from_settings() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="openai",
        embedding_provider="ollama",
        llm_model="test-llm",
        embedding_model="test-embed",
        openai_api_key="unit-test-key",
    )
    llm = resolve_llm_provider(settings)
    embeddings = resolve_embedding_provider(settings)

    assert (llm.name, llm.model, llm.api_key) == ("openai", "test-llm", "unit-test-key")
    assert (embeddings.name, embeddings.model) == ("ollama", "test-embed")
    assert embeddings.base_url == settings.ollama_base_url


def test_provider_specs_require_models() -> None:
    settings = Settings(_env_file=None)
    with pytest.raises(ValueError, match="LLM_MODEL"):
        resolve_llm_provider(settings)
    with pytest.raises(ValueError, match="EMBEDDING_MODEL"):
        resolve_embedding_provider(settings)


def test_client_factories_resolve_groq_and_leave_embeddings_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.rag.groq import GroqChatClient

    settings = Settings(
        _env_file=None,
        llm_provider="groq",
        llm_model="test-model",
        groq_api_key="unit-test-key",
    )
    monkeypatch.setattr("src.rag.providers.get_settings", lambda: settings)

    assert isinstance(get_llm(), GroqChatClient)
    with pytest.raises(NotImplementedError):
        get_embeddings()
