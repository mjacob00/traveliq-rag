"""Compare semantic and BM25 retrieval with experimental chunk-ID RRF.

Run from the repository root with ``python -m experiments.hybrid_retrieval_demo``.
This read-only experiment validates the recursive source artifacts and active
Chroma collection before searching. It never indexes or rebuilds a collection.
"""

from __future__ import annotations

import contextlib
import hashlib
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any

from experiments.rrf_demo import reciprocal_rank_fusion
from src.bm25_retriever import BM25Retriever
from src.embeddings import (
	EmbeddingIdentity,
	SentenceTransformerEmbeddingProvider,
)
from src.retriever import RetrievalRequest, SemanticRetriever
from src.vector_store import (
	DEFAULT_CHUNKS_DIR,
	DEFAULT_DB_PATH,
	DEFAULT_EMBEDDINGS_DIR,
	ChromaVectorStore,
	IncompatibleIndexError,
	RetrievalResult as SemanticResult,
	VectorStore,
	load_index_artifacts,
)

STRATEGY = "recursive"
TOKENIZER_STRATEGY = "stopwords"
SEMANTIC_TOP_K = 10
LEXICAL_TOP_K = 10
FUSED_TOP_K = 10
RRF_CONSTANT = 60
RETRIEVAL_WEIGHTS = {"semantic": 1.0, "bm25": 1.0}
QUESTIONS = (
	"Where can I take my dog in Yellowstone?",
	"Dogs leash",
	"What should I do if a bison approaches me?",
	"Is Old Faithful wheelchair accessible?",
	"What should I know about visiting Yellowstone in winter?",
	"36CFR Section 1.5",
	"What are the best restaurants in Paris?",
	"zzzxqv987654",
)
PROVENANCE_FIELDS = ("document_id", "source_url", "content_hash")


def _digest(path: Path) -> str:
	"""Return the SHA-256 digest of one validated artifact or registry file."""
	return hashlib.sha256(path.read_bytes()).hexdigest()


def _collection_state(store: VectorStore) -> tuple[Any, ...]:
	"""Capture stable active-collection identity values without changing it."""
	stats = store.collection_stats()
	return (
		stats.get("collection_name"),
		stats.get("index_fingerprint"),
		stats.get("count"),
		stats.get("model_name"),
		stats.get("model_revision"),
	)


def _result_text(result: SemanticResult | Any) -> str:
	return result.document if isinstance(result, SemanticResult) else result.text


def _result_metadata(result: SemanticResult | Any) -> Mapping[str, Any]:
	return result.metadata


def _validate_results_against_corpus(
	semantic_results: Sequence[SemanticResult],
	lexical_results: Sequence[Any],
	chunks_by_id: Mapping[str, Mapping[str, Any]],
) -> None:
	"""Require every retrieved ID to match its source text and provenance."""
	seen: dict[str, tuple[str, tuple[Any, ...]]] = {}
	for result in (*semantic_results, *lexical_results):
		chunk_id = result.chunk_id
		source = chunks_by_id.get(chunk_id)
		if source is None:
			raise IncompatibleIndexError(
				f"Retriever returned chunk ID absent from validated source: {chunk_id}"
			)
		text = _result_text(result)
		metadata = _result_metadata(result)
		provenance = tuple(metadata.get(field) for field in PROVENANCE_FIELDS)
		expected_provenance = tuple(source.get(field) for field in PROVENANCE_FIELDS)
		if text != source.get("text"):
			raise IncompatibleIndexError(f"Chunk {chunk_id} text differs from validated source")
		if provenance != expected_provenance:
			raise IncompatibleIndexError(
				f"Chunk {chunk_id} provenance differs from validated source: "
				f"{provenance!r} != {expected_provenance!r}"
			)
		if hashlib.sha256(text.encode("utf-8")).hexdigest() != source.get("content_hash"):
			raise IncompatibleIndexError(f"Chunk {chunk_id} text fails its source content hash")
		current = (text, provenance)
		previous = seen.get(chunk_id)
		if previous is not None and previous != current:
			raise IncompatibleIndexError(
				f"Duplicate chunk ID {chunk_id} has incompatible text or provenance"
			)
		seen[chunk_id] = current


def _unique_results(results: Sequence[Any], retriever_name: str) -> list[Any]:
	"""Reject duplicate IDs in one ranked list instead of distorting RRF ranks."""
	seen: set[str] = set()
	unique: list[Any] = []
	for result in results:
		if result.chunk_id in seen:
			raise IncompatibleIndexError(
				f"{retriever_name} returned duplicate chunk ID {result.chunk_id}"
			)
		seen.add(result.chunk_id)
		unique.append(result)
	return unique


def _print_ranking_header(
	semantic_results: Sequence[SemanticResult], lexical_results: Sequence[Any]
) -> None:
	print("\nSemantic ranking")
	if not semantic_results:
		print("  No semantic candidates returned.")
	for rank, result in enumerate(semantic_results, start=1):
		print(
			f"  {rank:>2}. id={result.chunk_id} | "
			f"title={result.metadata.get('title', '')} | "
			f"cosine_similarity={result.cosine_similarity}"
		)

	print("BM25 ranking")
	if not lexical_results:
		print("  No lexical candidates returned.")
	for rank, result in enumerate(lexical_results, start=1):
		print(
			f"  {rank:>2}. id={result.chunk_id} | "
			f"title={result.metadata.get('title', '')} | "
			f"bm25_score={result.bm25_score:.6f}"
		)


def _print_fused(
	fused: Sequence[Mapping[str, Any]],
	semantic_by_id: Mapping[str, SemanticResult],
	lexical_by_id: Mapping[str, Any],
) -> None:
	print("Fused ranking (RRF)")
	if not fused:
		print("  No fused candidates.")
	for rank, item in enumerate(fused, start=1):
		chunk_id = str(item["document"])
		semantic = semantic_by_id.get(chunk_id)
		lexical = lexical_by_id.get(chunk_id)
		metadata = _result_metadata(semantic if semantic is not None else lexical)
		contributions = item["contributions"]
		semantic_contribution = contributions.get("semantic", {})
		lexical_contribution = contributions.get("bm25", {})
		semantic_rank = semantic_contribution.get("rank", "—")
		lexical_rank = lexical_contribution.get("rank", "—")
		semantic_score = semantic.cosine_similarity if semantic is not None else "—"
		lexical_score = lexical.bm25_score if lexical is not None else "—"
		text = _result_text(semantic if semantic is not None else lexical)
		preview = " ".join(text.split())[:250]
		print(
			f"\n  {rank:>2}. id={chunk_id} | "
			f"rrf_score={item['rrf_score']:.8f} | "
			f"semantic_rank={semantic_rank} cosine_similarity={semantic_score} | "
			f"bm25_rank={lexical_rank} bm25_score={lexical_score}"
		)
		print(f"      title: {metadata.get('title', '')}")
		print(f"      document_id: {metadata.get('document_id', '')}")
		print(f"      source_url: {metadata.get('source_url', '')}")
		print(f"      content_hash: {metadata.get('content_hash', '')}")
		print(f"      passage preview (250 chars): {preview}")


def main() -> int:
	"""Validate production inputs, warm up, then report eight hybrid searches."""
	startup_started = time.perf_counter()
	strategy = STRATEGY
	chunks_path = Path(DEFAULT_CHUNKS_DIR) / f"{strategy}.jsonl"
	registry_path = Path(DEFAULT_DB_PATH) / "traveliq_active_collections.json"
	if not registry_path.is_file():
		raise FileNotFoundError(
			f"No active vector-store registry at {registry_path}; refusing to create or index one"
		)
	registry_digest = _digest(registry_path)

	# Full validation includes chunk, vector, manifest, and embedding-report integrity.
	validation_started = time.perf_counter()
	artifacts = load_index_artifacts(strategy)
	if not chunks_path.is_file():
		raise FileNotFoundError(f"Validated source chunk artifact is missing: {chunks_path}")
	chunk_artifact_digest = _digest(chunks_path)
	chunks_by_id = {chunk["chunk_id"]: chunk for chunk in artifacts.chunks}
	if len(chunks_by_id) != len(artifacts.chunks):
		raise IncompatibleIndexError("Validated source corpus contains duplicate chunk IDs")
	if any(chunk.get("chunking_strategy") != strategy for chunk in artifacts.chunks):
		raise IncompatibleIndexError("Source corpus contains a different chunking strategy")

	store: VectorStore = ChromaVectorStore(strategy=strategy)
	initial_stats = store.collection_stats()
	if initial_stats.get("model_name") != artifacts.model_name:
		raise IncompatibleIndexError("Active collection model differs from validated artifacts")
	if initial_stats.get("model_revision") != artifacts.model_revision:
		raise IncompatibleIndexError("Active collection revision differs from validated artifacts")
	collection_validation = store.validate_collection(artifacts)
	if not collection_validation.get("passed"):
		raise IncompatibleIndexError(
			"Active collection failed validation: "
			+ "; ".join(collection_validation.get("errors", []))
		)
	if initial_stats.get("count") != len(artifacts.chunks):
		raise IncompatibleIndexError("Active collection count differs from source chunk corpus")
	validation_ms = (time.perf_counter() - validation_started) * 1000
	artifact_paths = (
		chunks_path,
		Path(DEFAULT_EMBEDDINGS_DIR) / f"{strategy}.npy",
		Path(DEFAULT_EMBEDDINGS_DIR) / f"{strategy}.manifest.jsonl",
		Path(DEFAULT_EMBEDDINGS_DIR) / "embedding_report.json",
	)
	artifact_digests = {path: _digest(path) for path in artifact_paths}

	identity = EmbeddingIdentity(
		model_name=artifacts.model_name,
		model_revision=artifacts.model_revision,
		dimension=int(artifacts.vectors.shape[1]),
	)
	provider = SentenceTransformerEmbeddingProvider(
		artifacts.model_name,
		revision=artifacts.model_revision,
		device="auto",
	)
	semantic_retriever = SemanticRetriever(
		provider,
		store,
		strategy=strategy,
		max_top_k=SEMANTIC_TOP_K,
		expected_identity=identity,
	)
	bm25_started = time.perf_counter()
	lexical_retriever = BM25Retriever(
		artifacts.chunks,
		strategy=strategy,
		tokenizer_strategy=TOKENIZER_STRATEGY,
		max_top_k=LEXICAL_TOP_K,
	)
	bm25_initialization_ms = (time.perf_counter() - bm25_started) * 1000
	if lexical_retriever.strategy != semantic_retriever.strategy:
		raise IncompatibleIndexError("Semantic and lexical retrievers use different strategies")

	# Accessing provider.identity loads the model and resolves its actual immutable
	# revision. This cold-start latency is reported separately from query timings.
	identity_started = time.perf_counter()
	loaded_identity = provider.identity
	model_initialization_ms = (time.perf_counter() - identity_started) * 1000
	if loaded_identity != identity:
		raise IncompatibleIndexError(
			"Loaded embedding identity differs from the active collection artifacts"
		)

	print(f"Strategy: {strategy}")
	print(f"Active collection: {initial_stats['collection_name']}")
	print(f"Validated corpus chunks: {len(artifacts.chunks)}")
	print(f"Pinned embedding identity: {identity.model_name}@{identity.model_revision} ({identity.dimension} dimensions)")
	print(f"BM25 tokenizer: {lexical_retriever.tokenizer_strategy}")
	print(f"RRF: constant={RRF_CONSTANT}, semantic weight={RETRIEVAL_WEIGHTS['semantic']}, BM25 weight={RETRIEVAL_WEIGHTS['bm25']}")
	pre_query_setup_ms = (time.perf_counter() - startup_started) * 1000
	print(f"Initialization (separate from query latency): source/artifact/collection validation {validation_ms:.2f} ms; BM25 constructor {bm25_initialization_ms:.2f} ms; semantic model load/identity resolution {model_initialization_ms:.2f} ms (provider-reported load {provider.model_load_seconds * 1000:.2f} ms); total pre-query setup {pre_query_setup_ms:.2f} ms")
	print("Warm-up: explicitly running and discarding the first semantic and BM25 retrieval for the first query before timed queries.")

	warmup_query = QUESTIONS[0]
	# Model and storage libraries may emit setup messages; keep our report readable.
	with contextlib.redirect_stdout(sys.stderr):
		semantic_retriever.retrieve(
			RetrievalRequest(warmup_query, top_k=SEMANTIC_TOP_K)
		)
		lexical_retriever.retrieve(warmup_query, top_k=LEXICAL_TOP_K)

	query_latency_ms: list[float] = []
	semantic_latency_ms: list[float] = []
	lexical_latency_ms: list[float] = []
	fusion_latency_ms: list[float] = []
	for query in QUESTIONS:
		query_started = time.perf_counter()
		semantic_response = semantic_retriever.retrieve(
			RetrievalRequest(query, top_k=SEMANTIC_TOP_K)
		)
		lexical_response = lexical_retriever.retrieve(query, top_k=LEXICAL_TOP_K)
		semantic_results = _unique_results(semantic_response.results, "SemanticRetriever")
		lexical_results = _unique_results(lexical_response.results, "BM25Retriever")
		_validate_results_against_corpus(semantic_results, lexical_results, chunks_by_id)

		semantic_by_id = {result.chunk_id: result for result in semantic_results}
		lexical_by_id = {result.chunk_id: result for result in lexical_results}
		semantic_ids = [result.chunk_id for result in semantic_results]
		lexical_ids = [result.chunk_id for result in lexical_results]
		overlap_count = len(set(semantic_ids) & set(lexical_ids))
		unique_candidate_count = len(set(semantic_ids) | set(lexical_ids))

		fusion_started = time.perf_counter()
		fused_all = reciprocal_rank_fusion(
			{"semantic": semantic_ids, "bm25": lexical_ids},
			k=RRF_CONSTANT,
			weights=RETRIEVAL_WEIGHTS,
		)
		fused = fused_all[:FUSED_TOP_K]
		fusion_ms = (time.perf_counter() - fusion_started) * 1000
		total_ms = (time.perf_counter() - query_started) * 1000
		semantic_ms = semantic_response.telemetry.total_ms
		lexical_ms = lexical_response.telemetry.total_ms
		semantic_latency_ms.append(semantic_ms)
		lexical_latency_ms.append(lexical_ms)
		fusion_latency_ms.append(fusion_ms)
		query_latency_ms.append(total_ms)

		print("\n" + "=" * 100)
		print(f"QUERY: {query}")
		_print_ranking_header(semantic_results, lexical_results)
		print("Candidate counts")
		print(f"  Semantic returned candidates: {len(semantic_results)} / requested {SEMANTIC_TOP_K}")
		print(f"  BM25 returned candidates: {len(lexical_results)} / requested {LEXICAL_TOP_K}")
		print(f"  BM25 lexical-overlap candidates before top-K: {lexical_response.telemetry.candidate_count}")
		print(f"  Overlapping candidate IDs: {overlap_count}")
		print(f"  Unique candidate IDs: {unique_candidate_count}")
		_print_fused(fused, semantic_by_id, lexical_by_id)
		print("Latency")
		print(f"  Semantic retrieval: {semantic_ms:.3f} ms")
		print(f"  BM25 retrieval: {lexical_ms:.3f} ms")
		print(f"  Fusion: {fusion_ms:.3f} ms")
		print(f"  Total query: {total_ms:.3f} ms")

	final_state = _collection_state(store)
	initial_state = (
		initial_stats.get("collection_name"),
		initial_stats.get("index_fingerprint"),
		initial_stats.get("count"),
		initial_stats.get("model_name"),
		initial_stats.get("model_revision"),
	)
	if final_state != initial_state:
		raise AssertionError("Active Chroma collection state changed during hybrid retrieval")
	if _digest(chunks_path) != chunk_artifact_digest:
		raise AssertionError("Source chunk artifact changed during hybrid retrieval")
	if _digest(registry_path) != registry_digest:
		raise AssertionError("Active collection registry changed during hybrid retrieval")
	for artifact_path, expected_digest in artifact_digests.items():
		if _digest(artifact_path) != expected_digest:
			raise AssertionError(f"Validated source/embedding artifact changed: {artifact_path}")
	final_validation = store.validate_collection(artifacts)
	if not final_validation.get("passed"):
		raise AssertionError(
			"Active collection failed final integrity validation: "
			+ "; ".join(final_validation.get("errors", []))
		)

	print("\n" + "=" * 100)
	print("Median per-query latency across all test queries")
	print(f"  Semantic retrieval: {median(semantic_latency_ms):.3f} ms")
	print(f"  BM25 retrieval: {median(lexical_latency_ms):.3f} ms")
	print(f"  Fusion: {median(fusion_latency_ms):.3f} ms")
	print(f"  Total query: {median(query_latency_ms):.3f} ms")
	print("Collection safety: PASS (active collection revalidated; registry and chunk/embedding artifacts unchanged)")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
