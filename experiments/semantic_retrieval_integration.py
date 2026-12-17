"""Exercise the production embedding and vector-store interfaces read-only.

Run from the repository root with ``python -m experiments.semantic_retrieval_integration``.
"""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from src.embeddings import (
	EmbeddingIdentity,
	EmbeddingProvider,
	SentenceTransformerEmbeddingProvider,
)
from src.vector_store import (
	ChromaVectorStore,
	IncompatibleIndexError,
	VectorStore,
	load_index_artifacts,
)

TOP_K = 5
QUESTIONS = (
	"Where can I take my dog in Yellowstone?",
	"Can I visit Yellowstone during winter?",
	"What should I do if I encounter a bison?",
	"Is Old Faithful wheelchair accessible?",
	"What is the best restaurant in Paris?",
)


def require_incompatible_identity(
	store: VectorStore,
	query_embedding: np.ndarray,
	identity: EmbeddingIdentity,
) -> None:
	"""Verify the store rejects an identity with a different immutable revision."""

	incompatible = replace(identity, model_revision=f"{identity.model_revision}-mismatch")
	try:
		store.similarity_search(
			query_embedding,
			top_k=1,
			where=None,
			model_name=incompatible.model_name,
			model_revision=incompatible.model_revision,
		)
	except IncompatibleIndexError:
		print("Incompatible identity check: PASS (revision mismatch rejected)")
	else:
		raise AssertionError("VectorStore accepted an incompatible model revision")


def main() -> int:
	"""Run five semantic searches without indexing or mutating collections."""

	artifacts = load_index_artifacts("recursive")
	store: VectorStore = ChromaVectorStore(strategy="recursive")
	initial_stats = store.collection_stats()
	if initial_stats["model_name"] != artifacts.model_name:
		raise IncompatibleIndexError("Active recursive collection model differs from artifacts")
	if initial_stats["model_revision"] != artifacts.model_revision:
		raise IncompatibleIndexError("Active recursive collection revision differs from artifacts")

	provider: EmbeddingProvider = SentenceTransformerEmbeddingProvider(
		artifacts.model_name,
		revision=artifacts.model_revision,
		device="auto",
	)
	identity = provider.identity
	if identity.model_name != artifacts.model_name:
		raise IncompatibleIndexError("Loaded provider model differs from validated artifacts")
	if identity.model_revision != artifacts.model_revision:
		raise IncompatibleIndexError("Loaded provider revision differs from validated artifacts")
	if identity.dimension != int(artifacts.vectors.shape[1]):
		raise IncompatibleIndexError("Loaded provider dimension differs from validated artifacts")

	print(f"Active collection: {initial_stats['collection_name']}")
	print(f"Persisted records: {initial_stats['count']}")
	print(
		"Embedding identity: "
		f"{identity.model_name}@{identity.model_revision} ({identity.dimension} dimensions)"
	)

	first_query_embedding: np.ndarray | None = None
	for question_index, question in enumerate(QUESTIONS):
		print("\n" + "=" * 78)
		print(f"QUESTION: {question}")

		started = time.perf_counter()
		query_embedding = provider.embed_query(question)
		embedding_ms = (time.perf_counter() - started) * 1000
		if question_index == 0:
			first_query_embedding = query_embedding

		started = time.perf_counter()
		results = store.similarity_search(
			query_embedding,
			top_k=TOP_K,
			where=None,
			model_name=identity.model_name,
			model_revision=identity.model_revision,
		)
		search_ms = (time.perf_counter() - started) * 1000

		print(f"Embedding latency: {embedding_ms:.2f} ms")
		print(f"Database search latency: {search_ms:.2f} ms")
		for rank, result in enumerate(results, start=1):
			metadata = result.metadata
			print(f"\nRank {rank}")
			print(f"Chunk ID: {result.chunk_id}")
			print(f"Document ID: {metadata.get('document_id', '')}")
			print(f"Source URL: {metadata.get('source_url', '')}")
			print(f"Section path: {metadata.get('section_path', '')}")
			if "section_paths" in metadata:
				print(f"Section paths: {metadata['section_paths']}")
			print(f"Cosine similarity: {result.cosine_similarity:.4f}")
			print(f"Passage: {result.document[:350]}")

	assert first_query_embedding is not None
	require_incompatible_identity(store, first_query_embedding, identity)

	final_stats = store.collection_stats()
	active_state_before = (
		initial_stats["collection_name"],
		initial_stats["index_fingerprint"],
		initial_stats["count"],
	)
	active_state_after = (
		final_stats["collection_name"],
		final_stats["index_fingerprint"],
		final_stats["count"],
	)
	if active_state_after != active_state_before:
		raise AssertionError("Active collection identity or record count changed during search")
	print("\nCollection safety: PASS (no index/create/rebuild call; active collection unchanged)")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
