"""Evaluate a cross-encoder on the validated TravelIQ recursive corpus.

Run from the repository root with ``python -m experiments.reranker_corpus_demo``.
This experiment reuses production hybrid retrieval, does not alter/index corpus
artifacts, and does not treat reranker scores as confidence or relevance labels.
Over-limit question/passage pairs are explicitly reported and scored after
truncating passage tokens only; questions are never truncated, and original
passages remain unchanged in displayed evidence and citations.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import torch
from sentence_transformers import CrossEncoder

from src.bm25_retriever import BM25Retriever
from src.embeddings import (
	DEFAULT_MODEL_NAME,
	EmbeddingIdentity,
	SentenceTransformerEmbeddingProvider,
)
from src.hybrid_retriever import (
	HybridConfig,
	HybridRetrievalRequest,
	HybridRetriever,
)
from src.retriever import SemanticRetriever
from src.vector_store import (
	DEFAULT_CHUNKS_DIR,
	DEFAULT_DB_PATH,
	DEFAULT_EMBEDDINGS_DIR,
	ChromaVectorStore,
	IncompatibleIndexError,
	VectorStore,
	load_index_artifacts,
)

STRATEGY = "recursive"
CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
TOKENIZER_STRATEGY = "stopwords"
SEMANTIC_CANDIDATES = 10
LEXICAL_CANDIDATES = 10
RRF_K = 60
CHANNEL_WEIGHT = 1.0
FUSED_CANDIDATES = SEMANTIC_CANDIDATES + LEXICAL_CANDIDATES
DISPLAY_TOP_K = 4
MAX_PAIR_TOKENS = 512
BATCH_SIZE = 8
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
	"""Return a SHA-256 digest for an unchanged-input check."""
	return hashlib.sha256(path.read_bytes()).hexdigest()


def _sync(device: str) -> None:
	"""Wait for asynchronous MPS work before stopping a timer."""
	if device == "mps":
		torch.mps.synchronize()


def _collection_state(store: VectorStore) -> tuple[Any, ...]:
	"""Capture stable active collection identity without changing it."""
	stats = store.collection_stats()
	return tuple(
		stats.get(key)
		for key in ("collection_name", "index_fingerprint", "count", "model_name", "model_revision")
	)


def _resolved_cross_encoder_revision(model: Any) -> str | None:
	"""Read an immutable revision from model/tokenizer metadata when exposed."""
	for candidate in (
		getattr(getattr(model, "model", None), "config", None),
		getattr(model, "config", None),
		getattr(model.tokenizer, "init_kwargs", None),
	):
		if isinstance(candidate, Mapping):
			value = candidate.get("_commit_hash")
		else:
			value = getattr(candidate, "_commit_hash", None)
		if isinstance(value, str) and value:
			return value
	return None


def _effective_pair_limit(model: Any) -> int:
	"""Use the model/tokenizer supported limit, capped at the experiment ceiling."""
	limits = [MAX_PAIR_TOKENS]
	model_limit = getattr(model, "max_seq_length", None)
	if model_limit is None:
		model_limit = getattr(model, "max_length", None)
	if isinstance(model_limit, int) and not isinstance(model_limit, bool) and model_limit > 0:
		limits.append(model_limit)
	config_limit = getattr(getattr(getattr(model, "model", None), "config", None), "max_position_embeddings", None)
	if isinstance(config_limit, int) and not isinstance(config_limit, bool) and 0 < config_limit < 1_000_000:
		limits.append(config_limit)
	tokenizer_limit = getattr(model.tokenizer, "model_max_length", None)
	if isinstance(tokenizer_limit, int) and not isinstance(tokenizer_limit, bool) and 0 < tokenizer_limit < 1_000_000:
		limits.append(tokenizer_limit)
	return min(limits)


def _pair_length(tokenizer: Any, question: str, passage: str) -> int:
	"""Measure a complete pair with special tokens and no implicit truncation."""
	encoded = tokenizer(
		question,
		passage,
		add_special_tokens=True,
		truncation=False,
	)
	ids = encoded["input_ids"]
	if ids and isinstance(ids[0], list):
		ids = ids[0]
	return len(ids)


def _tokenize_for_scoring(
	model: Any,
	question: str,
	passage: str,
	limit: int,
) -> tuple[str, int, int, bool]:
	"""Return passage to score, original pair length, scored length, truncation.

	Passage-only policy: keep the complete query, reserve the pair's special
	tokens, and retain the leading passage token IDs that fit. The original source
	passage is never modified. If the query plus pair markers cannot fit, fail
	explicitly rather than truncating the question.
	"""
	tokenizer = model.tokenizer
	original_length = _pair_length(tokenizer, question, passage)
	if original_length <= limit:
		return passage, original_length, original_length, False

	question_ids = tokenizer(question, add_special_tokens=False, truncation=False)["input_ids"]
	passage_ids = tokenizer(passage, add_special_tokens=False, truncation=False)["input_ids"]
	if question_ids and isinstance(question_ids[0], list):
		question_ids = question_ids[0]
	if passage_ids and isinstance(passage_ids[0], list):
		passage_ids = passage_ids[0]
	pair_special_tokens = int(tokenizer.num_special_tokens_to_add(pair=True))
	passage_budget = limit - len(question_ids) - pair_special_tokens
	if passage_budget < 0:
		raise ValueError(
			f"Question alone requires {len(question_ids) + pair_special_tokens} tokens, "
			f"exceeding the model pair limit of {limit}; questions are never truncated"
		)

	truncated_ids = passage_ids[:passage_budget]
	scoring_passage = tokenizer.decode(
		truncated_ids,
		skip_special_tokens=True,
		clean_up_tokenization_spaces=False,
	)
	scored_length = _pair_length(tokenizer, question, scoring_passage)
	if scored_length > limit:
		# Tokenizer pair formatting may not equal the nominal special-token count;
		# remove one passage token at a time until the complete pair is in bounds.
		while truncated_ids and scored_length > limit:
			truncated_ids = truncated_ids[:-1]
			scoring_passage = tokenizer.decode(
				truncated_ids,
				skip_special_tokens=True,
				clean_up_tokenization_spaces=False,
			)
			scored_length = _pair_length(tokenizer, question, scoring_passage)
	if scored_length > limit:
		raise ValueError(f"Unable to fit pair within model limit {limit} without truncating the question")
	return scoring_passage, original_length, scored_length, True


def _validated_scores(model: Any, pairs: Sequence[tuple[str, str]], device: str) -> np.ndarray:
	"""Score pairs, synchronizing accelerator work and validating outputs."""
	if not pairs:
		return np.empty((0,), dtype=np.float64)
	_sync(device)
	scores = np.asarray(
		model.predict(
			list(pairs),
			batch_size=BATCH_SIZE,
			show_progress_bar=False,
		),
		dtype=np.float64,
	).reshape(-1)
	_sync(device)
	if scores.shape != (len(pairs),):
		raise ValueError(f"Cross-encoder returned {scores.size} scores for {len(pairs)} pairs")
	if not np.isfinite(scores).all():
		raise ValueError("Cross-encoder returned a non-finite score")
	return scores


def _rerank(
	model: Any,
	question: str,
	candidates: Sequence[Any],
	scoring_passages: Mapping[str, str],
	device: str,
) -> tuple[list[tuple[int, Any, float]], float]:
	"""Return score-descending order with original fused rank as tie-break."""
	pairs = [(question, scoring_passages[item.chunk_id]) for _, item in enumerate(candidates)]
	started = time.perf_counter()
	scores = _validated_scores(model, pairs, device)
	elapsed_ms = (time.perf_counter() - started) * 1000
	ranked = sorted(
		((index + 1, item, float(scores[index])) for index, item in enumerate(candidates)),
		key=lambda entry: (-entry[2], entry[0]),
	)
	if len({item.chunk_id for _, item, _ in ranked}) != len(ranked):
		raise ValueError("Reranker candidate list contains duplicate chunk IDs")
	return ranked, elapsed_ms


def _print_ranking(
	label: str,
	ranked: Sequence[tuple[int, Any, float]],
	original_ranks: Mapping[str, int],
	limit: int = DISPLAY_TOP_K,
) -> None:
	"""Print top results while retaining original fused evidence and metadata."""
	print(f"\n{label} — top {min(limit, len(ranked))}")
	if not ranked:
		print("  No candidates.")
	for new_rank, (fused_rank, result, score) in enumerate(ranked[:limit], 1):
		metadata = result.metadata
		preview = " ".join(result.text.split())[:260]
		print(
			f"\n  {new_rank}. original fused rank={original_ranks[result.chunk_id]} "
			f"| cross-encoder score={score:.6f} | chunk_id={result.chunk_id}"
		)
		print(f"     title: {metadata.get('title', '')}")
		print(f"     source_url: {metadata.get('source_url', '')}")
		print(f"     document_id: {metadata.get('document_id', '')}")
		print(f"     semantic rank: {result.semantic_rank} | lexical rank: {result.lexical_rank}")
		print(f"     RRF score: {result.rrf_score:.8f}")
		print(f"     passage preview: {preview}")


def _pet_and_wildlife_observations(
	question: str,
	fused: Sequence[Any],
	ranked_a: Sequence[tuple[int, Any, float]],
	ranked_b: Sequence[tuple[int, Any, float]],
) -> None:
	"""Report targeted observed rank changes without treating them as judgments."""
	if question == QUESTIONS[0]:
		pet = next((item for item in fused if item.metadata.get("document_id") == "yellowstone-pets" and "pets are only allowed" in item.text.lower()), None)
		service = next((item for item in fused if item.metadata.get("document_id") != "yellowstone-pets" and "service animal" in item.text.lower()), None)
		print("\nPet/service-animal observation (rank movement only; not a relevance metric)")
		for label, target in (("Primary Pet Regulations passage", pet), ("Service-animal guidance candidate", service)):
			if target is None:
				print(f"  {label}: not present in the retrieved unique candidate union")
				continue
			fused_rank = next(i for i, item in enumerate(fused, 1) if item.chunk_id == target.chunk_id)
			a_rank = next((i for i, (_, result, _) in enumerate(ranked_a, 1) if result.chunk_id == target.chunk_id), None)
			b_rank = next((i for i, (_, result, _) in enumerate(ranked_b, 1) if result.chunk_id == target.chunk_id), None)
			print(f"  {label}: fused={fused_rank}, A={a_rank}, B={b_rank}, chunk_id={target.chunk_id}")
		if pet is not None and service is not None:
			pet_rank = next((i for i, (_, item, _) in enumerate(ranked_b, 1) if item.chunk_id == pet.chunk_id), None)
			service_rank = next((i for i, (_, item, _) in enumerate(ranked_b, 1) if item.chunk_id == service.chunk_id), None)
			print(f"  B places Pet Regulations above service-animal guidance: {pet_rank is not None and service_rank is not None and pet_rank < service_rank}")
	elif question == QUESTIONS[2]:
		print("\nBison/wildlife observation (rank movement only; not a relevance metric)")
		for label, ranked in (("A", ranked_a), ("B", ranked_b)):
			bison_rank = next((i for i, (_, item, _) in enumerate(ranked, 1) if "bison" in item.text.lower()), None)
			other_rank = next((i for i, (_, item, _) in enumerate(ranked, 1) if "wildlife" in item.text.lower() and "bison" not in item.text.lower()), None)
			print(f"  {label}: first bison-specific passage rank={bison_rank}; first other wildlife guidance rank={other_rank}")


def main() -> int:
	"""Run both candidate-set configurations and verify index/artifact integrity."""
	startup_started = time.perf_counter()
	strategy = STRATEGY
	chunks_path = Path(DEFAULT_CHUNKS_DIR) / f"{strategy}.jsonl"
	registry_path = Path(DEFAULT_DB_PATH) / "traveliq_active_collections.json"
	if not registry_path.is_file():
		raise FileNotFoundError(f"No active registry at {registry_path}; refusing to create or index one")
	registry_digest = _digest(registry_path)

	validation_started = time.perf_counter()
	artifacts = load_index_artifacts(strategy)
	if not chunks_path.is_file():
		raise FileNotFoundError(f"Validated source chunks are missing: {chunks_path}")
	chunks_by_id = {chunk["chunk_id"]: chunk for chunk in artifacts.chunks}
	if len(chunks_by_id) != len(artifacts.chunks):
		raise IncompatibleIndexError("Validated source corpus contains duplicate chunk IDs")
	if any(chunk.get("chunking_strategy") != strategy for chunk in artifacts.chunks):
		raise IncompatibleIndexError("Source corpus contains a different chunking strategy")

	store: VectorStore = ChromaVectorStore(strategy=strategy)
	initial_stats = store.collection_stats()
	if initial_stats.get("model_name") != artifacts.model_name or initial_stats.get("model_revision") != artifacts.model_revision:
		raise IncompatibleIndexError("Active collection identity differs from validated artifacts")
	if initial_stats.get("count") != len(artifacts.chunks):
		raise IncompatibleIndexError("Active collection count differs from source chunk corpus")
	initial_validation = store.validate_collection(artifacts)
	if not initial_validation.get("passed"):
		raise IncompatibleIndexError("Active collection failed validation: " + "; ".join(initial_validation.get("errors", [])))
	initial_collection_state = _collection_state(store)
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
	if identity.model_name != DEFAULT_MODEL_NAME:
		raise IncompatibleIndexError(f"Expected indexed BGE model {DEFAULT_MODEL_NAME!r}, found {identity.model_name!r}")

	# Create the two production retrievers once and bind the provider to the
	# exact immutable embedding revision that produced the active collection.
	provider = SentenceTransformerEmbeddingProvider(
		identity.model_name,
		revision=identity.model_revision,
		device="auto",
	)
	semantic = SemanticRetriever(
		provider,
		store,
		strategy=strategy,
		max_top_k=SEMANTIC_CANDIDATES,
		expected_identity=identity,
	)
	bm25_started = time.perf_counter()
	lexical = BM25Retriever(
		artifacts.chunks,
		strategy=strategy,
		tokenizer_strategy=TOKENIZER_STRATEGY,
		max_top_k=LEXICAL_CANDIDATES,
	)
	bm25_initialization_ms = (time.perf_counter() - bm25_started) * 1000
	if semantic.strategy != lexical.strategy:
		raise IncompatibleIndexError("Semantic and lexical retrievers use different strategies")

	# Resolve/load the BGE once and reject any identity drift before querying.
	bge_load_started = time.perf_counter()
	loaded_identity = provider.identity
	bge_model_initialization_ms = (time.perf_counter() - bge_load_started) * 1000
	if loaded_identity != identity:
		raise IncompatibleIndexError("Loaded BGE identity differs from active collection artifacts")

	device = "mps" if torch.backends.mps.is_available() else "cpu"
	cross_encoder_started = time.perf_counter()
	cross_encoder = CrossEncoder(
		CROSS_ENCODER_NAME,
		device=device,
		max_length=MAX_PAIR_TOKENS,
		trust_remote_code=False,
	)
	_sync(device)
	cross_encoder_initialization_ms = (time.perf_counter() - cross_encoder_started) * 1000
	cross_encoder_revision = _resolved_cross_encoder_revision(cross_encoder)
	pair_limit = _effective_pair_limit(cross_encoder)
	if not isinstance(pair_limit, int) or pair_limit < 1:
		raise RuntimeError(f"Cross-encoder reported invalid maximum pair length: {pair_limit}")

	config = HybridConfig(
		semantic_candidates=SEMANTIC_CANDIDATES,
		lexical_candidates=LEXICAL_CANDIDATES,
		rrf_k=RRF_K,
		semantic_weight=CHANNEL_WEIGHT,
		lexical_weight=CHANNEL_WEIGHT,
	)
	hybrid = HybridRetriever(semantic, lexical, config=config, source_chunks=chunks_by_id)
	initialization_ms = (time.perf_counter() - startup_started) * 1000
	print(f"Strategy: {strategy}; active collection: {initial_stats.get('collection_name')}")
	print(f"Validated chunks: {len(artifacts.chunks)}")
	print(f"BGE identity: {identity.model_name}@{identity.model_revision} ({identity.dimension} dimensions); device={provider.device}")
	print(f"BM25 tokenizer: {lexical.tokenizer_strategy}")
	print(f"Cross-encoder: {CROSS_ENCODER_NAME}; resolved revision: {cross_encoder_revision or 'unavailable from loaded model metadata'}; device={device}")
	print(f"Cross-encoder complete-pair limit: {pair_limit} (model/tokenizer limit capped at {MAX_PAIR_TOKENS})")
	print(f"Configuration: semantic={SEMANTIC_CANDIDATES}, lexical={LEXICAL_CANDIDATES}, RRF k={RRF_K}, equal weights; A=first 10, B=full union (up to {FUSED_CANDIDATES})")
	print(
		"Initialization ms: "
		f"artifact/collection validation={validation_ms:.2f}, "
		f"BM25 construction={bm25_initialization_ms:.2f}, "
		f"BGE load/identity={bge_model_initialization_ms:.2f}, "
		f"cross-encoder load={cross_encoder_initialization_ms:.2f}, "
		f"overall setup={initialization_ms:.2f}"
	)

	# Warm both long-lived models and retrieval paths before any reported query
	# latency. The warm-up result is discarded and not reused for measurement.
	warm_response = hybrid.retrieve(HybridRetrievalRequest(QUESTIONS[0], top_k=FUSED_CANDIDATES))
	if not warm_response.results:
		raise RuntimeError("Warm-up hybrid retrieval unexpectedly returned no candidates")
	warm_pair = [(QUESTIONS[0], warm_response.results[0].text)]
	warm_passage, _, _, _ = _tokenize_for_scoring(cross_encoder, *warm_pair[0], pair_limit)
	_validated_scores(cross_encoder, [(QUESTIONS[0], warm_passage)], device)
	print("Warm-up: embedding/hybrid and cross-encoder inference completed before measurements.")

	hybrid_latencies: list[float] = []
	tokenization_latencies: list[float] = []
	rerank_a_latencies: list[float] = []
	rerank_b_latencies: list[float] = []
	total_a_latencies: list[float] = []
	total_b_latencies: list[float] = []
	total_pairs = 0
	over_limit_pairs = 0
	truncated_pairs = 0
	truncated_passage_tokens = 0
	maximum_pair_tokens = 0

	for question in QUESTIONS:
		print("\n" + "=" * 110)
		print(f"QUESTION: {question}")
		query_total_started = time.perf_counter()
		hybrid_started = time.perf_counter()
		response = hybrid.retrieve(HybridRetrievalRequest(question, top_k=FUSED_CANDIDATES))
		hybrid_ms = (time.perf_counter() - hybrid_started) * 1000
		fused = response.results
		ids = [item.chunk_id for item in fused]
		if len(ids) != len(set(ids)):
			raise AssertionError("Hybrid result union contains duplicate chunk IDs")
		if len(fused) != response.telemetry.unique_candidate_count:
			raise AssertionError(
				"Hybrid result count does not equal its unique candidate union: "
				f"{len(fused)} != {response.telemetry.unique_candidate_count}"
			)
		if response.telemetry.semantic_candidate_count > SEMANTIC_CANDIDATES:
			raise AssertionError("Semantic candidates exceed configured budget")
		if response.telemetry.lexical_candidate_count > len(chunks_by_id):
			raise AssertionError("Lexical candidate count exceeds source corpus size")
		original_ranks = {item.chunk_id: rank for rank, item in enumerate(fused, 1)}

		tokenization_started = time.perf_counter()
		scoring_passages: dict[str, str] = {}
		query_lengths: dict[str, tuple[int, int, bool, int]] = {}
		for item in fused:
			scoring_passage, original_length, scored_length, truncated = _tokenize_for_scoring(
				cross_encoder, question, item.text, pair_limit
			)
			scoring_passages[item.chunk_id] = scoring_passage
			passage_tokens = len(cross_encoder.tokenizer(item.text, add_special_tokens=False, truncation=False)["input_ids"])
			scored_passage_tokens = len(cross_encoder.tokenizer(scoring_passage, add_special_tokens=False, truncation=False)["input_ids"])
			query_lengths[item.chunk_id] = (original_length, scored_length, truncated, max(0, passage_tokens - scored_passage_tokens))
		tokenization_ms = (time.perf_counter() - tokenization_started) * 1000
		total_pairs += len(fused)
		for item in fused:
			original_length, scored_length, truncated, removed = query_lengths[item.chunk_id]
			maximum_pair_tokens = max(maximum_pair_tokens, original_length)
			if original_length > pair_limit:
				over_limit_pairs += 1
			if truncated:
				truncated_pairs += 1
				truncated_passage_tokens += removed
				print(
					f"  OVER-LIMIT pair: chunk={item.chunk_id} "
					f"original={original_length}, scored={scored_length}, "
					f"limit={pair_limit}; passage-only truncation removed {removed} tokens for scoring; original evidence retained"
				)

		config_a = fused[:SEMANTIC_CANDIDATES]
		config_b = fused
		ranked_a, rerank_a_ms = _rerank(cross_encoder, question, config_a, scoring_passages, device)
		ranked_b, rerank_b_ms = _rerank(cross_encoder, question, config_b, scoring_passages, device)
		# Confirm score/rank cardinality and deterministic unique IDs in both views.
		if len(ranked_a) != len(config_a) or len(ranked_b) != len(config_b):
			raise AssertionError("Reranked candidate count changed unexpectedly")
		if len({item.chunk_id for _, item, _ in ranked_a}) != len(ranked_a) or len({item.chunk_id for _, item, _ in ranked_b}) != len(ranked_b):
			raise AssertionError("Reranked results contain duplicate chunk IDs")
		# Compare like-for-like query costs: shared retrieval and pair preparation
		# plus only the corresponding configuration's reranker call.
		total_a_ms = hybrid_ms + tokenization_ms + rerank_a_ms
		total_b_ms = hybrid_ms + tokenization_ms + rerank_b_ms
		hybrid_latencies.append(hybrid_ms)
		tokenization_latencies.append(tokenization_ms)
		rerank_a_latencies.append(rerank_a_ms)
		rerank_b_latencies.append(rerank_b_ms)
		total_a_latencies.append(total_a_ms)
		total_b_latencies.append(total_b_ms)

		print(
			f"Candidate counts: semantic={response.telemetry.semantic_candidate_count}/10, "
			f"lexical={min(response.telemetry.lexical_candidate_count, LEXICAL_CANDIDATES)}/10 returned "
			f"({response.telemetry.lexical_candidate_count} lexical-overlap matches before top-K), "
			f"unique fused union={len(fused)}, overlap={response.telemetry.overlap_count}"
		)
		print(f"Latency ms: hybrid retrieval={hybrid_ms:.3f}; pair tokenization/length checks={tokenization_ms:.3f}; A rerank={rerank_a_ms:.3f}; B rerank={rerank_b_ms:.3f}; total A (shared stages + A)={total_a_ms:.3f}; total B (shared stages + B)={total_b_ms:.3f}")
		_print_ranking("A — rerank first 10 fused candidates", ranked_a, original_ranks)
		_print_ranking("B — rerank entire unique candidate union", ranked_b, original_ranks)
		outside_a = [item for _, item, _ in ranked_b[:DISPLAY_TOP_K] if original_ranks[item.chunk_id] > SEMANTIC_CANDIDATES]
		print(
			f"Full-union recovery: {len(outside_a)} of B's top {DISPLAY_TOP_K} were outside A's first-10 candidate set."
		)
		if outside_a:
			print("  Recovered candidate IDs: " + ", ".join(item.chunk_id for item in outside_a))
		_pet_and_wildlife_observations(question, fused, ranked_a, ranked_b)
		if question in {QUESTIONS[6], QUESTIONS[7]}:
			print("Out-of-domain/empty-query note: raw cross-encoder scores are shown as ranking values only; no confidence threshold or abstention rule is applied.")

	# Active collection and source inputs must remain unchanged after all queries.
	if _collection_state(store) != initial_collection_state:
		raise AssertionError("Active collection state changed during corpus reranking")
	if _digest(registry_path) != registry_digest:
		raise AssertionError("Active collection registry changed during corpus reranking")
	for path, digest in artifact_digests.items():
		if _digest(path) != digest:
			raise AssertionError(f"Validated source/embedding artifact changed: {path}")
	final_validation = store.validate_collection(artifacts)
	if not final_validation.get("passed"):
		raise AssertionError("Active collection failed final validation: " + "; ".join(final_validation.get("errors", [])))

	print("\n" + "=" * 110)
	print("Median measured latency across queries (milliseconds; models warmed first)")
	print(f"  Hybrid retrieval: {median(hybrid_latencies):.3f}")
	print(f"  Pair tokenization/length checks: {median(tokenization_latencies):.3f}")
	print(f"  Configuration A cross-encoder inference: {median(rerank_a_latencies):.3f}")
	print(f"  Configuration B cross-encoder inference: {median(rerank_b_latencies):.3f}")
	print(f"  Configuration A end-to-end query: {median(total_a_latencies):.3f}")
	print(f"  Configuration B end-to-end query: {median(total_b_latencies):.3f}")
	print("Candidate truncation statistics")
	print(f"  Unique candidates across all queries: {total_pairs}")
	print(f"  Original pair lengths above effective limit ({pair_limit}): {over_limit_pairs}")
	print(f"  Pairs passage-truncated for scoring: {truncated_pairs}")
	print(f"  Passage tokens removed for scoring: {truncated_passage_tokens}")
	print(f"  Maximum untruncated pair length observed: {maximum_pair_tokens}")
	print("Scores: finite validation PASS; candidate count/unique-ID validation PASS")
	print("Collection safety: PASS (active collection revalidated; registry and chunk/embedding artifacts unchanged)")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
