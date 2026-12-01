"""Minimal Groq chat-completions client.

Groq exposes an OpenAI-compatible REST API. This client uses only the standard
library so no provider SDK dependency is required, and it never logs the
Authorization header or API key.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Callable, Mapping

DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
USER_AGENT = "discovery-engine/0.1.0"

Transport = Callable[[str, Mapping[str, str], bytes], bytes]


class GroqAPIError(RuntimeError):
    """Raised when Groq cannot be reached or returns an unusable response."""


class GroqChatClient:
    """Small chat client implementing the subset used by the analyst."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str | None = None,
        timeout: float = 30.0,
        transport: Transport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("GROQ_API_KEY is required for the Groq provider")
        if not model:
            raise ValueError("LLM_MODEL is required for the Groq provider")
        self.api_key = api_key
        self.model = model
        self.base_url = (base_url or DEFAULT_GROQ_BASE_URL).rstrip("/")
        self.timeout = timeout
        self._transport: Transport = transport or self._http_post

    def chat(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 800,
        json_response: bool = False,
    ) -> str:
        """Send one chat completion and return the assistant text."""
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_response:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }
        raw = self._transport(
            f"{self.base_url}/chat/completions",
            headers,
            json.dumps(payload).encode("utf-8"),
        )
        data = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            detail = "missing choices"
            if isinstance(data, dict) and data.get("error"):
                detail = str(data["error"])
            raise GroqAPIError(f"unexpected Groq response: {detail}") from exc
        if not isinstance(content, str):
            raise GroqAPIError("Groq response content is not text")
        return content

    def _http_post(
        self, url: str, headers: Mapping[str, str], body: bytes
    ) -> bytes:
        request = urllib.request.Request(
            url, data=body, headers=dict(headers), method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise GroqAPIError(f"Groq HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise GroqAPIError(f"Groq connection failed: {exc.reason}") from exc
