"""Offline Streamlit UI tests; no credentials, model downloads, or API calls."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from src.llm_provider import LLMProviderError, OpenAIResponsesClient
from src.reranker import RerankerConfig


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_chat_suggestions_history_sources_and_model_reuse(monkeypatch) -> None:
	queries = []
	embedding_constructor = Mock(return_value=object())
	reranker_constructor = Mock(return_value=object())
	embeddings_seen = []
	rerankers_seen = []
	monkeypatch.setattr("src.embeddings.SentenceTransformerEmbeddingProvider", embedding_constructor)
	monkeypatch.setattr("src.reranker.SentenceTransformerCrossEncoderReranker", reranker_constructor)
	monkeypatch.setattr(
		OpenAIResponsesClient, "from_env_file", lambda: SimpleNamespace(generate=lambda prompt: "**Answer** [1]")
	)

	def retrieve(query, *, embedding_factory, reranker_factory):
		queries.append(query)
		embeddings_seen.append(embedding_factory("model", "revision", "auto"))
		rerankers_seen.append(reranker_factory(RerankerConfig()))
		return [SimpleNamespace(text="Evidence", metadata={"title": "NPS source", "source_url": "https://nps.gov/yell"})]

	monkeypatch.setattr("src.rag._retrieve_and_rerank", retrieve)
	app = AppTest.from_file(str(APP_PATH)).run()
	assert not app.exception
	assert len(app.button) == 5
	app.button(key="suggestion_0").click().run()
	assert not app.exception
	assert queries == ["Where can I take my dog in Yellowstone?"]
	assert len(app.chat_message) == 2
	assert any("**Answer** [1]" in element.value for element in app.markdown)
	assert any("Retrieval:" in element.value and "Generation:" in element.value and "Total:" in element.value for element in app.caption)
	assert app.get("link_button")[0].url == "https://nps.gov/yell"

	app.chat_input[0].set_value("Another question?").run()
	assert not app.exception
	assert queries == ["Where can I take my dog in Yellowstone?", "Another question?"]
	assert len(app.chat_message) == 4
	assert embeddings_seen[0] is embeddings_seen[1]
	assert rerankers_seen[0] is rerankers_seen[1]
	assert embedding_constructor.call_count == reranker_constructor.call_count == 1
	app.button[0].click().run()
	assert not app.exception
	assert len(app.chat_message) == 0


def test_errors_never_display_exception_details(monkeypatch) -> None:
	def fail():
		raise LLMProviderError("sensitive value")

	monkeypatch.setattr(OpenAIResponsesClient, "from_env_file", fail)
	app = AppTest.from_file(str(APP_PATH)).run()
	app.chat_input[0].set_value("Question?").run()
	assert not app.exception
	assert len(app.error) == 1
	assert "sensitive value" not in app.error[0].value
	app.run()
	assert len(app.error) == 1
	assert "sensitive value" not in app.error[0].value


@pytest.mark.parametrize("url", ["javascript:alert(1)", "http://[invalid"])
def test_invalid_source_links_are_not_clickable(monkeypatch, url) -> None:
	monkeypatch.setattr(
		OpenAIResponsesClient, "from_env_file", lambda: SimpleNamespace(generate=lambda prompt: "Answer [1]")
	)
	monkeypatch.setattr(
		"src.rag._retrieve_and_rerank",
		lambda query, **kwargs: [SimpleNamespace(text="Evidence", metadata={"title": "Source", "source_url": url})],
	)
	app = AppTest.from_file(str(APP_PATH)).run()
	app.chat_input[0].set_value("Question?").run()
	assert not app.exception
	assert not app.get("link_button")
	assert any("link unavailable" in item.value for item in app.caption)