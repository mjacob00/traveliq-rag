"""Minimal OpenAI Responses API adapter for TravelIQ answer generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import requests
from dotenv import dotenv_values


class LLMProviderError(RuntimeError):
	"""Raised when configuration or the Responses API request is invalid."""


@dataclass(frozen=True, slots=True)
class OpenAIConfig:
	"""Credentials and endpoint settings loaded from a local dotenv file."""

	api_key: str = field(repr=False)
	base_url: str
	model: str

	def __post_init__(self) -> None:
		if not self.api_key.strip():
			raise ValueError("OPENAI_API_KEY must be configured")
		if not self.base_url.strip():
			raise ValueError("OPENAI_BASE_URL must be configured")
		if not self.model.strip():
			raise ValueError("OPENAI_MODEL must be configured")


class OpenAIResponsesClient:
	"""Small synchronous client that extracts assistant ``output_text`` blocks."""

	def __init__(self, config: OpenAIConfig) -> None:
		self.config = config

	@classmethod
	def from_env_file(cls, path: Path = Path(".env")) -> OpenAIResponsesClient:
		"""Load required OpenAI settings without logging or displaying secrets."""
		values = dotenv_values(path)
		required = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL")
		missing = [name for name in required if not (values.get(name) or "").strip()]
		if missing:
			raise LLMProviderError(
				"Missing required .env setting(s): " + ", ".join(missing)
			)
		return cls(OpenAIConfig(
			api_key=str(values["OPENAI_API_KEY"]),
			base_url=str(values["OPENAI_BASE_URL"]).rstrip("/"),
			model=str(values["OPENAI_MODEL"]),
		))

	def generate(self, prompt: str) -> str:
		"""Call the Responses API and return assistant output text only."""
		if not isinstance(prompt, str) or not prompt.strip():
			raise ValueError("prompt must not be empty or whitespace-only")
		try:
			response = requests.post(
				f"{self.config.base_url}/responses",
				headers={
					"Authorization": f"Bearer {self.config.api_key}",
					"Content-Type": "application/json",
				},
				json={
					"model": self.config.model,
					"input": prompt,
					"store": False,
				},
				timeout=60,
			)
			response.raise_for_status()
			payload: Any = response.json()
		except requests.RequestException:
			# Do not include request/response details that could contain credentials.
			raise LLMProviderError("OpenAI Responses API request failed") from None
		except (ValueError, TypeError):
			raise LLMProviderError("OpenAI Responses API returned invalid JSON") from None

		try:
			output = payload["output"]
			if not isinstance(output, list):
				raise TypeError
			text_parts = [
					block["text"]
					for message in output
					if isinstance(message, Mapping) and message.get("type") == "message"
					for block in message.get("content", [])
					if isinstance(block, Mapping)
					and block.get("type") == "output_text"
					and isinstance(block.get("text"), str)
				]
			text = "\n".join(part for part in text_parts if part.strip()).strip()
		except (KeyError, TypeError):
			raise LLMProviderError("OpenAI Responses API returned an invalid response shape") from None
		if not text:
			raise LLMProviderError("OpenAI Responses API returned no output_text")
		return text
