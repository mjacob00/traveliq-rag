"""Streamlit chat interface for TravelIQ's existing RAG pipeline."""

from __future__ import annotations

from urllib.parse import urlparse

import streamlit as st

from src.embeddings import SentenceTransformerEmbeddingProvider
from src.llm_provider import LLMProviderError, OpenAIResponsesClient
from src.rag import RAGResponse, _retrieve_and_rerank, run_rag
from src.reranker import RerankerConfig, SentenceTransformerCrossEncoderReranker


SUGGESTED_QUESTIONS = (
	"Where can I take my dog in Yellowstone?",
	"How far should I stay away from bison and bears?",
	"What should I know before visiting Old Faithful?",
	"How can a wheelchair user experience Yellowstone?",
)


@st.cache_resource(scope="session", show_spinner=False)
def get_embedding_model(name: str, revision: str, device: str) -> SentenceTransformerEmbeddingProvider:
	"""Reuse the lazily loaded embedding model for this session and identity."""
	return SentenceTransformerEmbeddingProvider(name, revision=revision, device=device)


@st.cache_resource(scope="session", show_spinner=False)
def get_reranker(config: RerankerConfig) -> SentenceTransformerCrossEncoderReranker:
	"""Reuse the lazily loaded reranker for this session and configuration."""
	return SentenceTransformerCrossEncoderReranker(config)


def display_response(response: RAGResponse) -> None:
	"""Display an answer, its validated sources, and pipeline timings."""
	st.markdown(response.answer)
	if response.cited_sources:
		st.markdown("**Sources**")
		for source in response.cited_sources:
			try:
				url = urlparse(source.url)
				valid_url = url.scheme in ("http", "https") and bool(url.netloc)
			except ValueError:
				valid_url = False
			if valid_url:
				st.link_button(f"[{source.identifier}] {source.title}", source.url)
			else:
				st.caption(f"[{source.identifier}] {source.title} (link unavailable)")
	st.caption(
		f"Retrieval: {response.retrieval_ms:.0f} ms  ·  "
		f"Generation: {response.generation_ms:.0f} ms  ·  "
		f"Total: {response.total_ms:.0f} ms"
	)


def main() -> None:
	"""Render the chat and process each submitted question independently."""
	st.set_page_config(page_title="TravelIQ", page_icon="🏔️")
	st.title("🏔️ TravelIQ")
	st.subheader("Your Intelligent Yellowstone Travel Assistant.")
	st.caption(
		"Answers are based on a snapshot of official NPS documentation. "
		"Verify current conditions with the National Park Service before your visit."
	)

	if "messages" not in st.session_state:
		st.session_state.messages = []
	if st.button("Clear chat", icon="🗑️"):
		st.session_state.messages = []

	st.markdown("**Not sure where to start?**")
	columns = st.columns(2)
	suggested = None
	for index, question in enumerate(SUGGESTED_QUESTIONS):
		if columns[index % 2].button(question, key=f"suggestion_{index}", width="stretch"):
			suggested = question

	for message in st.session_state.messages:
		with st.chat_message(message["role"]):
			if message["role"] == "user":
				st.markdown(message["content"])
			elif "response" in message:
				display_response(message["response"])
			else:
				st.error(message["error"])

	question = st.chat_input("Ask about Yellowstone...") or suggested
	if not question or not question.strip():
		return

	st.session_state.messages.append({"role": "user", "content": question})
	with st.chat_message("user"):
		st.markdown(question)
	with st.chat_message("assistant"):
		try:
			with st.spinner("Searching Yellowstone sources and preparing your answer..."):
				generator = OpenAIResponsesClient.from_env_file()
				response = run_rag(
					question,
					lambda query: _retrieve_and_rerank(
						query, embedding_factory=get_embedding_model, reranker_factory=get_reranker
					),
					generator,
				)
		except LLMProviderError:
			error = "The answer service is unavailable or not configured. Please check your setup and try again."
			st.error(error)
			st.session_state.messages.append({"role": "assistant", "error": error})
		except Exception:
			error = "Sorry, TravelIQ couldn't answer that question. Please check the local index and try again."
			st.error(error)
			st.session_state.messages.append({"role": "assistant", "error": error})
		else:
			display_response(response)
			st.session_state.messages.append({"role": "assistant", "response": response})


if __name__ == "__main__":
	main()