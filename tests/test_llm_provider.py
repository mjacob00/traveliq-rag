"""Mocked tests for the OpenAI Responses API adapter."""

from __future__ import annotations

from typing import Any

import pytest
import requests

from src.llm_provider import LLMProviderError, OpenAIConfig, OpenAIResponsesClient


class FakeResponse:
	def __init__(self, payload: Any, error: Exception | None = None) -> None:
		self.payload = payload
		self.error = error

	def raise_for_status(self) -> None:
		if self.error:
			raise self.error

	def json(self) -> Any:
		return self.payload


def test_responses_api_parses_output_text_and_uses_private_request(monkeypatch: pytest.MonkeyPatch) -> None:
	calls: list[dict[str, Any]] = []

	def post(url: str, **kwargs: Any) -> FakeResponse:
		calls.append({"url": url, **kwargs})
		return FakeResponse({"output": [
			{"type": "reasoning", "summary": []},
			{"type": "message", "role": "assistant", "content": [
				{"type": "output_text", "text": "Grounded answer [1]."},
			]},
		]})

	monkeypatch.setattr("src.llm_provider.requests.post", post)
	client = OpenAIResponsesClient(OpenAIConfig("test-secret", "https://api.example/v1", "gpt-6-luna"))

	assert client.generate("prompt") == "Grounded answer [1]."
	assert calls[0]["url"] == "https://api.example/v1/responses"
	assert calls[0]["headers"]["Authorization"] == "Bearer test-secret"
	assert calls[0]["json"]["store"] is False
	assert calls[0]["json"]["model"] == "gpt-6-luna"
	assert calls[0]["timeout"] == 60


def test_responses_api_errors_are_sanitized(monkeypatch: pytest.MonkeyPatch) -> None:
	def post(*args: Any, **kwargs: Any) -> FakeResponse:
		return FakeResponse({}, requests.HTTPError("failed with test-secret"))

	monkeypatch.setattr("src.llm_provider.requests.post", post)
	client = OpenAIResponsesClient(OpenAIConfig("test-secret", "https://api.example/v1", "gpt-6-luna"))

	with pytest.raises(LLMProviderError, match="request failed") as captured:
		client.generate("prompt")
	assert "test-secret" not in str(captured.value)


def test_responses_api_rejects_malformed_and_empty_output(monkeypatch: pytest.MonkeyPatch) -> None:
	client = OpenAIResponsesClient(OpenAIConfig("key", "https://api.example/v1", "gpt-6-luna"))
	monkeypatch.setattr("src.llm_provider.requests.post", lambda *a, **k: FakeResponse({"output": []}))
	with pytest.raises(LLMProviderError, match="no output_text"):
		client.generate("prompt")

	monkeypatch.setattr("src.llm_provider.requests.post", lambda *a, **k: FakeResponse({"output": None}))
	with pytest.raises(LLMProviderError, match="invalid response shape"):
		client.generate("prompt")


def test_env_file_requires_configuration_without_echoing_values(tmp_path: Any) -> None:
	env_file = tmp_path / ".env"
	env_file.write_text("OPENAI_API_KEY=\nOPENAI_BASE_URL=https://api.example/v1\nOPENAI_MODEL=gpt-6-luna\n")
	with pytest.raises(LLMProviderError, match="OPENAI_API_KEY") as captured:
		OpenAIResponsesClient.from_env_file(env_file)
	assert "test-secret" not in str(captured.value)
