"""Tests for Groq provider resolution, client and grounded analyst."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

import pytest

from src.analysis.analyst import OfflineAnalyst, build_analyst
from src.analysis.groq_analyst import GroqAnalyst, build_groq_analyst
from src.analysis.questions import QUESTION_SPECS
from src.config import Settings
from src.ingestion.models import ChunkRecord
from src.rag.groq import GroqChatClient
from src.rag.providers import resolve_llm_provider

TEXT = "After the booking was complete the team sent a confirmation."


def _chunk(
    doc_id: str,
    text: str = TEXT,
    *,
    platform: str = "play_store",
) -> ChunkRecord:
    return ChunkRecord(
        doc_id=doc_id,
        chunk_id=f"{doc_id}:0",
        text=text,
        source_platform=platform,  # type: ignore[arg-type]
        city="Bengaluru",
        service_category="plumbing",
        source_url=f"https://example.com/{doc_id}",
        author="Tester",
    )


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "llm_provider": "groq",
        "llm_model": "test-model",
        "groq_api_key": "test-key",
        "groq_base_url": "https://groq.test/v1",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_resolve_llm_provider_returns_groq_credentials() -> None:
    spec = resolve_llm_provider(_settings())

    assert spec.name == "groq"
    assert spec.model == "test-model"
    assert spec.api_key == "test-key"
    assert spec.base_url == "https://groq.test/v1"


def test_chat_client_posts_expected_payload_and_parses_response() -> None:
    seen: dict[str, Any] = {}

    def transport(url: str, headers: Mapping[str, str], body: bytes) -> bytes:
        seen["url"] = url
        seen["headers"] = dict(headers)
        seen["payload"] = json.loads(body)
        return json.dumps(
            {"choices": [{"message": {"content": "grounded answer"}}]}
        ).encode("utf-8")

    client = GroqChatClient(
        api_key="test-key",
        model="test-model",
        base_url="https://groq.test/v1",
        transport=transport,
    )

    assert client.chat(system="SYSTEM", user="USER", json_response=True) == (
        "grounded answer"
    )
    assert seen["url"] == "https://groq.test/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer test-key"
    assert seen["headers"]["User-Agent"] == "discovery-engine/0.1.0"
    assert seen["payload"]["model"] == "test-model"
    assert seen["payload"]["response_format"] == {"type": "json_object"}
    assert seen["payload"]["messages"] == [
        {"role": "system", "content": "SYSTEM"},
        {"role": "user", "content": "USER"},
    ]


def test_groq_analyst_accepts_only_verbatim_customer_claims() -> None:
    customer = _chunk("c1")
    filing = _chunk("m1", "Macro trend text.", platform="ir_filing")

    class FakeClient:
        def chat(self, **_: Any) -> str:
            return json.dumps(
                {
                    "answer": "One grounded finding.",
                    "claims": [
                        {
                            "statement": "The team confirmed the booking.",
                            "chunk_id": customer.chunk_id,
                            "quote": customer.text,
                            "observation_status": "observed",
                        },
                        {
                            "statement": "A fabricated claim.",
                            "chunk_id": customer.chunk_id,
                            "quote": "words not in the evidence",
                        },
                        {
                            "statement": "A macro claim.",
                            "chunk_id": filing.chunk_id,
                            "quote": filing.text,
                        },
                    ],
                }
            )

    analyst = GroqAnalyst(client=FakeClient())  # type: ignore[arg-type]
    draft = analyst.analyze(
        spec=QUESTION_SPECS["q1"],
        evidence=[customer, filing],
        scores={},
        gaps=[],
        filters={},
        prompt="",
    )

    assert analyst.last_error is None
    assert len(draft.claims) == 1
    assert draft.claims[0].chunk_ids == [customer.chunk_id]
    assert draft.claims[0].quote == customer.text


def test_groq_analyst_falls_back_when_provider_fails() -> None:
    customer = _chunk("c1")

    class FailingClient:
        def chat(self, **_: Any) -> str:
            raise RuntimeError("network down")

    analyst = GroqAnalyst(client=FailingClient())  # type: ignore[arg-type]
    draft = analyst.analyze(
        spec=QUESTION_SPECS["q1"],
        evidence=[customer],
        scores={},
        gaps=[],
        filters={},
        prompt="",
    )

    assert "offline fallback" in draft.answer
    assert "network down" in (analyst.last_error or "")
    assert draft.claims
    assert all(claim.chunk_ids == [customer.chunk_id] for claim in draft.claims)


def test_build_analyst_selects_provider_and_offline_override() -> None:
    settings = _settings()

    assert isinstance(build_analyst(settings, force_offline=True), OfflineAnalyst)
    assert isinstance(build_analyst(settings), GroqAnalyst)

    assert resolve_llm_provider(_settings(groq_api_key=None)).api_key is None
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        build_groq_analyst(_settings(groq_api_key=None))
