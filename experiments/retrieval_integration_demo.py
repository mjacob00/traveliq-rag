"""Run pinned, read-only end-to-end retrieval integration on the real corpus.

Run from the repository root with::

    python -m experiments.retrieval_integration_demo --output /tmp/traveliq-retrieval-integration.json

The harness composes production semantic, BM25, hybrid, and cross-encoder
components. It validates every active vector collection and all source artifacts
before and after execution. It does not rebuild indexes, assign relevance, or
interpret raw cross-encoder logits as confidence.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import statistics
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.bm25_retriever import BM25Retriever
from src.embeddings import DEFAULT_MODEL_NAME, EmbeddingIdentity, SentenceTransformerEmbeddingProvider
from src.hybrid_retriever import HybridConfig, HybridRetrievalRequest, HybridRetriever
from src.reranker import (
    DEFAULT_MODEL_NAME as DEFAULT_CROSS_ENCODER_NAME,
    RerankerConfig,
    RerankerRequest,
    SentenceTransformerCrossEncoderReranker,
)
from src.retriever import RetrievalRequest, SemanticRetriever
from src.vector_store import (
    DEFAULT_CHUNKS_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_EMBEDDINGS_DIR,
    STRATEGIES,
    ChromaVectorStore,
    IndexArtifacts,
    IncompatibleIndexError,
    VectorStore,
    load_index_artifacts,
)

STRATEGY = "recursive"
EMBEDDING_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
CROSS_ENCODER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
SEMANTIC_CANDIDATES = 10
LEXICAL_CANDIDATES = 10
RRF_K = 60
CHANNEL_WEIGHT = 1.0
FULL_UNION_LIMIT = SEMANTIC_CANDIDATES + LEXICAL_CANDIDATES
TOP_K = 4
REPETITIONS = 3
TOKEN_POLICY = "strict"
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
VERSION_PACKAGES = (
    "chromadb", "huggingface-hub", "numpy", "rank-bm25", "sentence-transformers", "torch"
)


class CapturingSemanticRetriever:
    """Keep the production semantic response for stage-level timing capture."""

    def __init__(self, retriever: SemanticRetriever) -> None:
        self.retriever = retriever
        self.strategy = retriever.strategy
        self.max_top_k = retriever.max_top_k
        self.last_response: Any | None = None

    def retrieve(self, request: RetrievalRequest) -> Any:
        self.last_response = self.retriever.retrieve(request)
        return self.last_response


class CapturingBM25Retriever:
    """Keep the production BM25 response for stage-level timing capture."""

    def __init__(self, retriever: BM25Retriever) -> None:
        self.retriever = retriever
        self.strategy = retriever.strategy
        self.max_top_k = retriever.max_top_k
        self.last_response: Any | None = None

    def retrieve(self, query: str, *, top_k: int, where: Mapping[str, Any] | None = None) -> Any:
        self.last_response = self.retriever.retrieve(query, top_k=top_k, where=where)
        return self.last_response


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _input_paths() -> tuple[Path, ...]:
    paths = [DEFAULT_DB_PATH / "traveliq_active_collections.json"]
    paths.extend(DEFAULT_CHUNKS_DIR / f"{strategy}.jsonl" for strategy in STRATEGIES)
    paths.extend(DEFAULT_EMBEDDINGS_DIR / f"{strategy}.npy" for strategy in STRATEGIES)
    paths.extend(DEFAULT_EMBEDDINGS_DIR / f"{strategy}.manifest.jsonl" for strategy in STRATEGIES)
    paths.append(DEFAULT_EMBEDDINGS_DIR / "embedding_report.json")
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing validated input artifacts: " + ", ".join(map(str, missing)))
    return tuple(paths)


def _collection_snapshot() -> tuple[dict[str, Any], dict[str, IndexArtifacts], dict[str, ChromaVectorStore]]:
    states: dict[str, Any] = {}
    artifacts_by_strategy: dict[str, IndexArtifacts] = {}
    stores: dict[str, ChromaVectorStore] = {}
    for strategy in STRATEGIES:
        artifacts = load_index_artifacts(strategy)
        store = ChromaVectorStore(strategy=strategy)
        stats = store.collection_stats()
        validation = store.validate_collection(artifacts)
        expected = {
            "model_name": artifacts.model_name,
            "model_revision": artifacts.model_revision,
            "count": len(artifacts.chunks),
        }
        if any(stats.get(key) != value for key, value in expected.items()):
            raise IncompatibleIndexError(f"{strategy} active collection identity/count differs from its artifacts")
        if not validation.get("passed"):
            raise IncompatibleIndexError(
                f"{strategy} collection validation failed: " + "; ".join(validation.get("errors", []))
            )
        states[strategy] = {
            "collection_name": stats.get("collection_name"),
            "index_fingerprint": stats.get("index_fingerprint"),
            "count": stats.get("count"),
            "model_name": stats.get("model_name"),
            "model_revision": stats.get("model_revision"),
            "source_chunk_sha256": artifacts.source_chunk_sha256,
            "vector_file_sha256": artifacts.vector_file_sha256,
            "manifest_file_sha256": artifacts.manifest_file_sha256,
            "validation_records_checked": validation.get("records_checked"),
        }
        artifacts_by_strategy[strategy] = artifacts
        stores[strategy] = store
    return states, artifacts_by_strategy, stores


def _mps_sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def _summary(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "median_ms": float(np.median(array)),
        "p95_ms": float(np.percentile(array, 95, method="linear")),
        "min_ms": float(np.min(array)),
        "max_ms": float(np.max(array)),
    }


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in VERSION_PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _assert_evidence(results: Sequence[Any], source_chunks: Mapping[str, Mapping[str, Any]]) -> None:
    for result in results:
        source = source_chunks.get(result.chunk_id)
        if source is None:
            raise AssertionError(f"Result references unknown source chunk {result.chunk_id}")
        if result.text != source["text"]:
            raise AssertionError(f"Passage text changed for {result.chunk_id}")
        for field in PROVENANCE_FIELDS:
            if result.metadata.get(field) != source.get(field):
                raise AssertionError(f"Citation/provenance field {field} changed for {result.chunk_id}")
        if hashlib.sha256(result.text.encode("utf-8")).hexdigest() != result.metadata["content_hash"]:
            raise AssertionError(f"Content hash mismatch after reranking for {result.chunk_id}")


def _rank_rows(results: Sequence[Any]) -> list[dict[str, Any]]:
    return [
        {
            "rank": rank,
            "chunk_id": item.chunk_id,
            "title": item.metadata.get("title", ""),
            "document_id": item.metadata.get("document_id", ""),
            "source_url": item.metadata.get("source_url", ""),
            "original_fused_rank": item.original_fused_rank,
            "semantic_rank": item.semantic_rank,
            "lexical_rank": item.lexical_rank,
            "cosine_similarity": item.cosine_similarity,
            "bm25_score": item.bm25_score,
            "rrf_score": item.rrf_score,
            "cross_encoder_score": item.cross_encoder_score,
            "passage_preview": " ".join(item.text.split())[:220],
        }
        for rank, item in enumerate(results, start=1)
    ]


def _validate_hybrid(response: Any, requested_top_k: int) -> None:
    ids = [item.chunk_id for item in response.results]
    if len(ids) != len(set(ids)):
        raise AssertionError("Hybrid retrieval returned duplicate chunk IDs")
    if len(ids) != response.telemetry.unique_candidate_count:
        raise AssertionError("Full union count differs from unique candidate telemetry")
    if response.telemetry.semantic_candidate_count > SEMANTIC_CANDIDATES:
        raise AssertionError("Semantic channel exceeded its configured budget")
    if response.telemetry.returned_count != len(response.results):
        raise AssertionError("Hybrid returned_count telemetry mismatch")
    if len(response.results) > requested_top_k:
        raise AssertionError("Hybrid response exceeded its result limit")


def _run() -> dict[str, Any]:
    input_paths = _input_paths()
    input_digests_before = {str(path): _digest(path) for path in input_paths}
    registry_path = DEFAULT_DB_PATH / "traveliq_active_collections.json"
    registry_digest_before = input_digests_before[str(registry_path)]
    validation_started = time.perf_counter()
    collection_states_before, all_artifacts, all_stores = _collection_snapshot()
    artifact_and_collection_validation_ms = (time.perf_counter() - validation_started) * 1000

    artifacts = all_artifacts[STRATEGY]
    if artifacts.model_name != DEFAULT_MODEL_NAME or artifacts.model_revision != EMBEDDING_REVISION:
        raise IncompatibleIndexError(
            f"Recursive index embedding identity is {artifacts.model_name}@{artifacts.model_revision}; "
            f"expected {DEFAULT_MODEL_NAME}@{EMBEDDING_REVISION}"
        )
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in artifacts.chunks}
    if len(chunks_by_id) != len(artifacts.chunks):
        raise IncompatibleIndexError("Recursive source artifacts contain duplicate chunk IDs")

    embedding_model_loads = 0

    def load_embedding_model(model_name: str, **kwargs: Any) -> Any:
        nonlocal embedding_model_loads
        from sentence_transformers import SentenceTransformer

        embedding_model_loads += 1
        return SentenceTransformer(model_name, **kwargs)

    provider = SentenceTransformerEmbeddingProvider(
        artifacts.model_name,
        revision=EMBEDDING_REVISION,
        device="auto",
        model_loader=load_embedding_model,
    )
    embedding_identity = provider.identity
    expected_embedding_identity = EmbeddingIdentity(
        artifacts.model_name, artifacts.model_revision, int(artifacts.vectors.shape[1])
    )
    if embedding_identity != expected_embedding_identity:
        raise IncompatibleIndexError("Loaded embedding identity does not match the validated recursive index")
    semantic_implementation = SemanticRetriever(
        provider,
        all_stores[STRATEGY],
        strategy=STRATEGY,
        max_top_k=SEMANTIC_CANDIDATES,
        expected_identity=expected_embedding_identity,
    )
    semantic = CapturingSemanticRetriever(semantic_implementation)

    bm25_started = time.perf_counter()
    lexical_implementation = BM25Retriever(
        artifacts.chunks,
        strategy=STRATEGY,
        tokenizer_strategy="stopwords",
        max_top_k=LEXICAL_CANDIDATES,
    )
    bm25_initialization_ms = (time.perf_counter() - bm25_started) * 1000
    lexical = CapturingBM25Retriever(lexical_implementation)
    hybrid = HybridRetriever(
        semantic,
        lexical,
        config=HybridConfig(
            semantic_candidates=SEMANTIC_CANDIDATES,
            lexical_candidates=LEXICAL_CANDIDATES,
            rrf_k=RRF_K,
            semantic_weight=CHANNEL_WEIGHT,
            lexical_weight=CHANNEL_WEIGHT,
        ),
        max_top_k=FULL_UNION_LIMIT,
        source_chunks=chunks_by_id,
    )

    cross_encoder_model_loads = 0

    def load_cross_encoder(model_name: str, **kwargs: Any) -> Any:
        nonlocal cross_encoder_model_loads
        from sentence_transformers import CrossEncoder

        cross_encoder_model_loads += 1
        return CrossEncoder(model_name, **kwargs)

    reranker = SentenceTransformerCrossEncoderReranker(
        RerankerConfig(
            model_name=DEFAULT_CROSS_ENCODER_NAME,
            model_revision=CROSS_ENCODER_REVISION,
            device="auto",
            batch_size=8,
            max_candidates=FULL_UNION_LIMIT,
            top_k=TOP_K,
            max_pair_tokens=512,
            truncation_policy=TOKEN_POLICY,
        ),
        model_loader=load_cross_encoder,
    )
    # Identity access above loaded BGE exactly once; record provider's own load
    # duration rather than charging the first measured query.
    embedding_initialization_ms = provider.model_load_seconds * 1000
    cross_identity = reranker.identity
    cross_initialization_ms = reranker.initialization_ms
    if cross_identity.model_name != DEFAULT_CROSS_ENCODER_NAME:
        raise IncompatibleIndexError("Loaded cross-encoder name differs from the requested pinned model")
    if cross_identity.model_revision != CROSS_ENCODER_REVISION or not cross_identity.pinned:
        raise IncompatibleIndexError("Loaded cross-encoder revision is not the requested immutable commit")

    # Warm each distinct retrieval/model path once; discard warm-up outputs.
    warm = hybrid.retrieve(HybridRetrievalRequest(QUESTIONS[0], top_k=FULL_UNION_LIMIT))
    _validate_hybrid(warm, FULL_UNION_LIMIT)
    if warm.results:
        reranker.rerank(RerankerRequest(QUESTIONS[0], warm.results, top_k=TOP_K, strategy=STRATEGY))
        reranker.rerank(RerankerRequest(QUESTIONS[0], warm.results[:SEMANTIC_CANDIDATES], top_k=TOP_K, strategy=STRATEGY))
    _mps_sync(provider.device)
    _mps_sync(reranker.device)

    samples: list[dict[str, Any]] = []
    latencies: dict[str, list[float]] = {
        key: [] for key in (
            "semantic_embedding", "semantic_search", "bm25_tokenization", "bm25_search",
            "fusion", "rerank_full_tokenization", "rerank_full_inference",
            "rerank_first10_tokenization", "rerank_first10_inference",
            "pipeline_full_union", "pipeline_first10",
        )
    }
    stable_rankings: dict[str, list[str]] = {}
    for repetition in range(1, REPETITIONS + 1):
        for question_index, question in enumerate(QUESTIONS, start=1):
            _mps_sync(provider.device)
            query_started = time.perf_counter()
            response = hybrid.retrieve(HybridRetrievalRequest(question, top_k=FULL_UNION_LIMIT))
            retrieval_done = time.perf_counter()
            _validate_hybrid(response, FULL_UNION_LIMIT)
            fused = response.results
            if len(fused) != response.telemetry.unique_candidate_count:
                raise AssertionError("Fusion did not retain the full unique channel union")
            first_ten = fused[:SEMANTIC_CANDIDATES]
            if not fused:
                raise AssertionError(f"The corpus produced no candidates for benchmark question: {question}")

            full_reranked = reranker.rerank(
                RerankerRequest(question, fused, top_k=TOP_K, strategy=STRATEGY)
            )
            first10_reranked = reranker.rerank(
                RerankerRequest(question, first_ten, top_k=TOP_K, strategy=STRATEGY)
            )
            _mps_sync(reranker.device)
            complete_pipeline_ms = (time.perf_counter() - query_started) * 1000
            retrieval_ms = (retrieval_done - query_started) * 1000
            # Both comparisons use the same timed retrieval result. The pipeline
            # estimates are measured retrieval wall time plus that rerank call's
            # own measured tokenization/inference work.
            full_pipeline_ms = retrieval_ms + full_reranked.telemetry.total_ms
            first10_pipeline_ms = retrieval_ms + first10_reranked.telemetry.total_ms
            _assert_evidence(full_reranked.results, chunks_by_id)
            _assert_evidence(first10_reranked.results, chunks_by_id)
            if len(full_reranked.results) > TOP_K or len(first10_reranked.results) > TOP_K:
                raise AssertionError("Cross-encoder returned more than the configured top-k")
            if full_reranked.telemetry.scored_count != len(fused):
                raise AssertionError("Full-union reranker did not score every unique candidate")
            if first10_reranked.telemetry.scored_count != len(first_ten):
                raise AssertionError("First-10 reranker scored an unexpected candidate count")
            if full_reranked.telemetry.truncated_pair_count or first10_reranked.telemetry.truncated_pair_count:
                raise AssertionError("Strict token policy unexpectedly truncated a candidate pair")

            semantic_response = semantic.last_response
            lexical_response = lexical.last_response
            assert semantic_response is not None and lexical_response is not None
            latencies["semantic_embedding"].append(semantic_response.telemetry.embedding_ms)
            latencies["semantic_search"].append(semantic_response.telemetry.search_ms)
            latencies["bm25_tokenization"].append(lexical_response.telemetry.tokenization_ms)
            latencies["bm25_search"].append(lexical_response.telemetry.search_ms)
            latencies["fusion"].append(response.telemetry.fusion_ms)
            latencies["rerank_full_tokenization"].append(full_reranked.telemetry.tokenization_ms)
            latencies["rerank_full_inference"].append(full_reranked.telemetry.inference_ms)
            latencies["rerank_first10_tokenization"].append(first10_reranked.telemetry.tokenization_ms)
            latencies["rerank_first10_inference"].append(first10_reranked.telemetry.inference_ms)
            latencies["pipeline_full_union"].append(full_pipeline_ms)
            latencies["pipeline_first10"].append(first10_pipeline_ms)

            ids = [item.chunk_id for item in full_reranked.results]
            if repetition == 1:
                stable_rankings[question] = ids
            elif stable_rankings[question] != ids:
                raise AssertionError(f"Repeated identical question changed reranked ordering: {question}")
            original_lengths = full_reranked.telemetry.original_pair_lengths
            scoring_lengths = full_reranked.telemetry.scoring_pair_lengths
            sample = {
                "repetition": repetition,
                "question_index": question_index,
                "question": question,
                "semantic_candidates": response.telemetry.semantic_candidate_count,
                "lexical_candidates_returned": len(lexical_response.results),
                "lexical_matches_before_top_k": lexical_response.telemetry.candidate_count,
                "unique_union": response.telemetry.unique_candidate_count,
                "overlap": response.telemetry.overlap_count,
                "first10_candidates_scored": first10_reranked.telemetry.scored_count,
                "full_union_candidates_scored": full_reranked.telemetry.scored_count,
                "maximum_pair_tokens": max(original_lengths, default=0),
                "median_pair_tokens": float(statistics.median(original_lengths)) if original_lengths else 0.0,
                "maximum_scoring_pair_tokens": max(scoring_lengths, default=0),
                "truncated_pairs": full_reranked.telemetry.truncated_pair_count,
                "candidate_token_lengths": [
                    {
                        "chunk_id": detail.chunk_id,
                        "original_pair_length": detail.original_pair_length,
                        "scoring_pair_length": detail.scoring_pair_length,
                        "truncated": detail.truncated,
                    }
                    for detail in full_reranked.telemetry.pair_details
                ],
                "first10_candidate_token_lengths": [
                    {
                        "chunk_id": detail.chunk_id,
                        "original_pair_length": detail.original_pair_length,
                        "scoring_pair_length": detail.scoring_pair_length,
                        "truncated": detail.truncated,
                    }
                    for detail in first10_reranked.telemetry.pair_details
                ],
                "latency_ms": {
                    "semantic_embedding": semantic_response.telemetry.embedding_ms,
                    "semantic_search": semantic_response.telemetry.search_ms,
                    "bm25_tokenization": lexical_response.telemetry.tokenization_ms,
                    "bm25_search": lexical_response.telemetry.search_ms,
                    "fusion": response.telemetry.fusion_ms,
                    "rerank_full_tokenization": full_reranked.telemetry.tokenization_ms,
                    "rerank_full_inference": full_reranked.telemetry.inference_ms,
                    "rerank_first10_tokenization": first10_reranked.telemetry.tokenization_ms,
                    "rerank_first10_inference": first10_reranked.telemetry.inference_ms,
                    "pipeline_full_union": full_pipeline_ms,
                    "pipeline_first10": first10_pipeline_ms,
                    "complete_measured_call_including_both_comparisons": complete_pipeline_ms,
                },
                "full_union_top4": _rank_rows(full_reranked.results),
                "first10_top4": _rank_rows(first10_reranked.results),
                "top4_order_changed": [item.chunk_id for item in full_reranked.results]
                != [item.chunk_id for item in first10_reranked.results],
                "full_union_recovered_outside_first10": [
                    item.chunk_id for item in full_reranked.results
                    if item.original_fused_rank > SEMANTIC_CANDIDATES
                ],
            }
            samples.append(sample)

    # Required metadata-filter probes use the same initialized components.
    filtered_request = HybridRetrievalRequest(
        "Dogs leash", top_k=FULL_UNION_LIMIT, where={"document_id": "yellowstone-pets"}
    )
    filtered_response = hybrid.retrieve(filtered_request)
    _validate_hybrid(filtered_response, FULL_UNION_LIMIT)
    if any(item.metadata.get("document_id") != "yellowstone-pets" for item in filtered_response.results):
        raise AssertionError("document_id filter leaked results from another document")
    filtered_reranked = reranker.rerank(
        RerankerRequest("Dogs leash", filtered_response.results, top_k=TOP_K, strategy=STRATEGY)
    ) if filtered_response.results else None
    if filtered_reranked:
        _assert_evidence(filtered_reranked.results, chunks_by_id)

    no_match_response = hybrid.retrieve(
        HybridRetrievalRequest("Dogs leash", top_k=FULL_UNION_LIMIT, where={"document_id": "no-such-document"})
    )
    if no_match_response.results:
        raise AssertionError("A no-match metadata filter unexpectedly returned candidates")
    invalid_request_error: str | None = None
    try:
        HybridRetrievalRequest("  ", top_k=TOP_K)
    except ValueError as exc:
        invalid_request_error = f"{type(exc).__name__}: {exc}"
    if invalid_request_error is None:
        raise AssertionError("Invalid empty query request was not rejected")

    collection_states_after, _, _ = _collection_snapshot()
    input_digests_after = {str(path): _digest(path) for path in input_paths}
    if collection_states_after != collection_states_before:
        raise AssertionError("One or more active vector collection identities changed during the experiment")
    if input_digests_after != input_digests_before:
        changed = [path for path in input_digests_before if input_digests_before[path] != input_digests_after[path]]
        raise AssertionError("Active registry/chunk/embedding artifacts changed: " + ", ".join(changed))
    for strategy, store in all_stores.items():
        validation = store.validate_collection(all_artifacts[strategy])
        if not validation.get("passed"):
            raise AssertionError(f"Post-run {strategy} collection validation failed: {validation.get('errors')}")
    if embedding_model_loads != 1 or cross_encoder_model_loads != 1:
        raise AssertionError(
            "Expected exactly one initialization per model; observed "
            f"embedding={embedding_model_loads}, cross-encoder={cross_encoder_model_loads}"
        )

    latency_summary = {name: _summary(values) for name, values in latencies.items()}
    return {
        "experiment": "TravelIQ Phase 3.6.7 corpus retrieval integration",
        "status": "passed",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "configuration": {
            "strategy": STRATEGY,
            "embedding_model": DEFAULT_MODEL_NAME,
            "embedding_revision": EMBEDDING_REVISION,
            "cross_encoder_model": DEFAULT_CROSS_ENCODER_NAME,
            "cross_encoder_revision": CROSS_ENCODER_REVISION,
            "embedding_device": provider.device,
            "cross_encoder_device": cross_identity.device,
            "semantic_candidates": SEMANTIC_CANDIDATES,
            "lexical_candidates": LEXICAL_CANDIDATES,
            "bm25_tokenizer": lexical_implementation.tokenizer_strategy,
            "rrf_k": RRF_K,
            "semantic_weight": CHANNEL_WEIGHT,
            "lexical_weight": CHANNEL_WEIGHT,
            "candidate_policy": "full unique semantic/BM25 union; compared with first 10 fused results",
            "final_top_k": TOP_K,
            "token_policy": TOKEN_POLICY,
            "repetitions_per_question": REPETITIONS,
            "measured_query_executions": len(samples),
            "percentile_method": "NumPy percentile(method='linear'), equivalent to linear interpolation between adjacent order statistics",
        },
        "initialization": {
            "artifact_and_four_collection_validation_ms": artifact_and_collection_validation_ms,
            "embedding_model_initialization_ms": embedding_initialization_ms,
            "bm25_index_initialization_ms": bm25_initialization_ms,
            "cross_encoder_initialization_ms": cross_initialization_ms,
            "embedding_model_initializations": embedding_model_loads,
            "cross_encoder_model_initializations": cross_encoder_model_loads,
            "warmup": "one semantic/hybrid plus full-union and first-10 cross-encoder pass before 24 measured executions",
        },
        "corpus_integrity": {
            "chunk_count": len(artifacts.chunks),
            "chunking_strategy": STRATEGY,
            "index_fingerprint": artifacts.index_fingerprint,
            "source_chunk_sha256": artifacts.source_chunk_sha256,
            "embedding_vector_sha256": artifacts.vector_file_sha256,
            "embedding_manifest_sha256": artifacts.manifest_file_sha256,
            "embedding_report_sha256": artifacts.embedding_report_sha256,
            "four_collection_states_before": collection_states_before,
            "four_collection_states_after": collection_states_after,
            "registry_unchanged": input_digests_before[str(registry_path)] == input_digests_after[str(registry_path)],
            "all_chunk_and_embedding_inputs_unchanged": input_digests_before == input_digests_after,
            "post_run_all_collection_validations_passed": True,
        },
        "dependency_versions": _package_versions(),
        "model_identities": {
            "embedding": {
                "model_name": embedding_identity.model_name,
                "revision": embedding_identity.model_revision,
                "dimension": embedding_identity.dimension,
                "device": provider.device,
            },
            "cross_encoder": {
                "model_name": cross_identity.model_name,
                "revision": cross_identity.model_revision,
                "pinned": cross_identity.pinned,
                "execution_mode": cross_identity.execution_mode,
                "device": cross_identity.device,
            },
        },
        "latency_summary_ms": latency_summary,
        "candidate_and_token_summary": {
            "semantic_candidates_requested_per_query": SEMANTIC_CANDIDATES,
            "bm25_candidates_requested_per_query": LEXICAL_CANDIDATES,
            "unique_union_counts": [sample["unique_union"] for sample in samples],
            "first10_scored_counts": [sample["first10_candidates_scored"] for sample in samples],
            "full_union_scored_counts": [sample["full_union_candidates_scored"] for sample in samples],
            "maximum_pair_tokens_over_all_runs": max(sample["maximum_pair_tokens"] for sample in samples),
            "maximum_scoring_pair_tokens_over_all_runs": max(sample["maximum_scoring_pair_tokens"] for sample in samples),
            "pair_truncations": sum(sample["truncated_pairs"] for sample in samples),
        },
        "filtered_probe": {
            "query": "Dogs leash",
            "where": {"document_id": "yellowstone-pets"},
            "unique_candidates": len(filtered_response.results),
            "reranked_top4": _rank_rows(filtered_reranked.results) if filtered_reranked else [],
            "filter_preserved": all(item.metadata.get("document_id") == "yellowstone-pets" for item in filtered_response.results),
        },
        "no_match_filter_probe": {
            "where": {"document_id": "no-such-document"},
            "semantic_candidates": no_match_response.telemetry.semantic_candidate_count,
            "lexical_candidates": no_match_response.telemetry.lexical_candidate_count,
            "returned": len(no_match_response.results),
        },
        "invalid_request_probe": {"rejected": invalid_request_error is not None, "error": invalid_request_error},
        "samples": samples,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional JSON output path; use /tmp to keep the repository unchanged")
    args = parser.parse_args(argv)
    report = _run()
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
        print(f"Experiment report: {args.output}")
    print(
        json.dumps(
            {
                "status": report["status"],
                "measured_executions": report["configuration"]["measured_query_executions"],
                "device": report["model_identities"]["cross_encoder"]["device"],
                "initialization_ms": report["initialization"],
                "latency_summary_ms": report["latency_summary_ms"],
                "candidate_and_token_summary": report["candidate_and_token_summary"],
                "filtered_probe": report["filtered_probe"],
                "no_match_filter_probe": report["no_match_filter_probe"],
                "invalid_request_probe": report["invalid_request_probe"],
                "top4_rankings": [
                    {
                        "question": sample["question"],
                        "repetition": sample["repetition"],
                        "full_union": sample["full_union_top4"],
                        "first10": sample["first10_top4"],
                        "top4_order_changed": sample["top4_order_changed"],
                    }
                    for sample in report["samples"]
                    if sample["repetition"] == 1
                ],
                "corpus_integrity": report["corpus_integrity"],
                "model_identities": report["model_identities"],
                "dependency_versions": report["dependency_versions"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
