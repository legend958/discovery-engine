"""Provider factory.

Resolves the configured LLM/embedding provider into a typed spec and constructs
supported clients. Groq chat completions are wired; embeddings remain local and
deterministic, and no credentials are logged or exported.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.config import ProviderName, Settings, get_settings


@dataclass(frozen=True)
class ProviderSpec:
    """Everything needed to construct a provider client later."""

    name: ProviderName
    model: str
    api_key: str | None = None
    base_url: str | None = None


def _credentials(settings: Settings, provider: ProviderName) -> tuple[str | None, str | None]:
    if provider == "openai":
        return settings.openai_api_key, None
    if provider == "gemini":
        return settings.gemini_api_key, None
    if provider == "groq":
        return settings.groq_api_key, settings.groq_base_url
    return None, settings.ollama_base_url


def resolve_llm_provider(settings: Settings | None = None) -> ProviderSpec:
    """Resolve the LLM provider selected by .env."""
    config = settings or get_settings()
    if not config.llm_model:
        raise ValueError("LLM_MODEL must be set in .env before running analysis")
    api_key, base_url = _credentials(config, config.llm_provider)
    return ProviderSpec(
        name=config.llm_provider,
        model=config.llm_model,
        api_key=api_key,
        base_url=base_url,
    )


def resolve_embedding_provider(settings: Settings | None = None) -> ProviderSpec:
    """Resolve the embedding provider selected by .env."""
    config = settings or get_settings()
    if not config.embedding_model:
        raise ValueError("EMBEDDING_MODEL must be set in .env before indexing")
    api_key, base_url = _credentials(config, config.embedding_provider)
    return ProviderSpec(
        name=config.embedding_provider,
        model=config.embedding_model,
        api_key=api_key,
        base_url=base_url,
    )


def get_llm() -> object:
    """Construct the configured LLM client; Groq is currently supported."""
    config = get_settings()
    if config.llm_provider != "groq":
        raise NotImplementedError(
            f"LLM client for provider '{config.llm_provider}' is not wired yet"
        )
    spec = resolve_llm_provider(config)
    if not spec.api_key:
        raise ValueError("GROQ_API_KEY must be set when LLM_PROVIDER=groq")
    from src.rag.groq import GroqChatClient

    return GroqChatClient(
        api_key=spec.api_key,
        model=spec.model,
        base_url=spec.base_url,
    )


def get_embeddings() -> object:
    """Placeholder: embedding client construction is implemented with Phase 2 indexing."""
    raise NotImplementedError("Embedding client wiring is implemented in a later phase")
