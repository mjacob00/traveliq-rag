"""Provider-neutral semantic retrieval orchestration and command-line entry point."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Sequence

import numpy as np

from src.embeddings import (
	EmbeddingIdentity,
	EmbeddingProvider,
	SentenceTransformerEmbeddingProvider,
)
from src.vector_store import (
	STRATEGIES,
	ChromaVectorStore,
	IncompatibleIndexError,
	RetrievalResult,
	VectorStore,
	VectorStoreError,
	load_index_artifacts,
)

DEFAULT_TOP_K = 5
DEFAULT_MAX_TOP_K = 50
DEFAULT_DB_PATH = Path("data/vector_store/index")


def _freeze(value: Any) -> Any:
	"""Recursively freeze common JSON-compatible metadata-filter values."""

	if isinstance(value, Mapping):
		return MappingProxyType({key: _freeze(item) for key, item in value.items()})
	if isinstance(value, list):
		return tuple(_freeze(item) for item in value)
	if isinstance(value, tuple):
		return tuple(_freeze(item) for item in value)
	return value


def _thaw(value: Any) -> Any:
	"""Restore frozen filter structures to dictionaries and JSON-style lists."""

	if isinstance(value, Mapping):
		return {key: _thaw(item) for key, item in value.items()}
	if isinstance(value, tuple):
		return [_thaw(item) for item in value]
	return value


@dataclass(frozen=True, slots=True)
class RetrievalRequest:
	"""Immutable query and search options for a semantic retrieval request."""

	query: str
	top_k: int = DEFAULT_TOP_K
	where: Mapping[str, Any] | None = None

	def __post_init__(self) -> None:
		if not isinstance(self.query, str) or not self.query.strip():
			raise ValueError("query must not be empty or whitespace-only")
		if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
			raise ValueError("top_k must be a positive integer")
		if self.where is not None:
			if not isinstance(self.where, Mapping):
				raise ValueError("where must be a metadata-filter mapping or None")
			object.__setattr__(self, "where", _freeze(self.where))


@dataclass(frozen=True, slots=True)
class RetrievalTelemetry:
	"""Monotonic-clock timings and requested/returned result counts."""

	embedding_ms: float
	search_ms: float
	total_ms: float
	requested_top_k: int
	returned_count: int


@dataclass(frozen=True, slots=True)
class RetrievalResponse:
	"""Original query, retrieval identity, ranked passages, and timing data."""

	query: str
	strategy: str
	embedding_identity: EmbeddingIdentity
	results: tuple[RetrievalResult, ...]
	telemetry: RetrievalTelemetry


class RetrievalError(RuntimeError):
	"""Raised when retrieval inputs, embedding identity, or search fails."""


class SemanticRetriever:
	"""Compose injected embedding and vector-store protocols for semantic search."""

	def __init__(
		self,
		embedding_provider: EmbeddingProvider,
		vector_store: VectorStore,
		*,
		strategy: str = "recursive",
		max_top_k: int = DEFAULT_MAX_TOP_K,
		expected_identity: EmbeddingIdentity | None = None,
	) -> None:
		if strategy not in STRATEGIES:
			raise ValueError(f"Unknown chunking strategy: {strategy}")
		if isinstance(max_top_k, bool) or not isinstance(max_top_k, int) or max_top_k < 1:
			raise ValueError("max_top_k must be a positive integer")
		self.embedding_provider = embedding_provider
		self.vector_store = vector_store
		self.strategy = strategy
		self.max_top_k = max_top_k
		self.expected_identity = expected_identity

	def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
		"""Embed and search one request while preserving protocol exceptions as causes."""

		if not isinstance(request, RetrievalRequest):
			raise TypeError("request must be a RetrievalRequest")
		if request.top_k > self.max_top_k:
			raise ValueError(f"top_k must not exceed configured maximum {self.max_top_k}")

		total_started = time.perf_counter()
		embedding_started = total_started
		try:
			identity = self.embedding_provider.identity
			if not isinstance(identity, EmbeddingIdentity):
				raise RetrievalError("Embedding provider returned no valid EmbeddingIdentity")
			if self.expected_identity is not None and identity != self.expected_identity:
				raise RetrievalError(
					"Embedding provider identity does not match the validated index identity"
				)
			query_embedding = self.embedding_provider.embed_query(request.query)
			embedding_ms = (time.perf_counter() - embedding_started) * 1000
			if not isinstance(query_embedding, np.ndarray):
				query_embedding = np.asarray(query_embedding)
			if query_embedding.ndim != 1 or query_embedding.shape != (identity.dimension,):
				raise RetrievalError(
					"Embedding provider vector dimension does not match its identity "
					f"({query_embedding.shape} versus {identity.dimension})"
				)
		except RetrievalError:
			raise
		except Exception as exc:
			raise RetrievalError(f"Unable to create a compatible query embedding: {exc}") from exc

		search_started = time.perf_counter()
		try:
			results = self.vector_store.similarity_search(
				query_embedding,
				top_k=request.top_k,
				where=_thaw(request.where) if request.where is not None else None,
				model_name=identity.model_name,
				model_revision=identity.model_revision,
			)
		except Exception as exc:
			raise RetrievalError(f"Vector-store search failed: {exc}") from exc
		search_ms = (time.perf_counter() - search_started) * 1000
		ordered_results = tuple(results)
		telemetry = RetrievalTelemetry(
			embedding_ms=embedding_ms,
			search_ms=search_ms,
			total_ms=(time.perf_counter() - total_started) * 1000,
			requested_top_k=request.top_k,
			returned_count=len(ordered_results),
		)
		return RetrievalResponse(
			query=request.query,
			strategy=self.strategy,
			embedding_identity=identity,
			results=ordered_results,
			telemetry=telemetry,
		)


def _parse_where_json(value: str) -> dict[str, Any]:
	"""Parse a Chroma metadata filter from a JSON object."""

	try:
		parsed = json.loads(value)
	except json.JSONDecodeError as exc:
		raise argparse.ArgumentTypeError(f"invalid JSON: {exc.msg}") from exc
	if not isinstance(parsed, dict):
		raise argparse.ArgumentTypeError("must be a JSON object")
	return parsed


def _build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Search an active TravelIQ vector collection.")
	parser.add_argument("--query", required=True, help="Question or search text")
	parser.add_argument("--strategy", choices=STRATEGIES, default="recursive")
	parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
	parser.add_argument("--where-json", type=_parse_where_json, default=None)
	parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
	parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
	parser.add_argument("--json", action="store_true", dest="json_output")
	return parser


def _response_to_json(response: RetrievalResponse) -> dict[str, Any]:
	"""Convert response DTOs and metadata to JSON-compatible data."""

	return {
		"query": response.query,
		"strategy": response.strategy,
		"embedding_identity": asdict(response.embedding_identity),
		"telemetry": asdict(response.telemetry),
		"results": [
			{
				"rank": rank,
				"chunk_id": result.chunk_id,
				"document": result.document,
				"metadata": result.metadata,
				"distance": result.distance,
				"cosine_similarity": result.cosine_similarity,
			}
			for rank, result in enumerate(response.results, start=1)
		],
	}


def _format_human_response(response: RetrievalResponse) -> str:
	"""Format ranked results without treating similarity as confidence."""

	lines = [
		f"Query: {response.query}",
		f"Strategy: {response.strategy}",
		(
			"Embedding identity: "
			f"{response.embedding_identity.model_name}@"
			f"{response.embedding_identity.model_revision} "
			f"({response.embedding_identity.dimension} dimensions)"
		),
		(
			f"Latency: embedding {response.telemetry.embedding_ms:.2f} ms; "
			f"search {response.telemetry.search_ms:.2f} ms; "
			f"total {response.telemetry.total_ms:.2f} ms"
		),
	]
	if not response.results:
		lines.append("No matching records.")
	for rank, result in enumerate(response.results, start=1):
		metadata = result.metadata
		lines.extend(
			[
				"",
				f"Rank {rank} — {metadata.get('title', '')}",
				f"Chunk ID: {result.chunk_id}",
				f"Document ID: {metadata.get('document_id', '')}",
				f"Source URL: {metadata.get('source_url', '')}",
				f"Section path: {metadata.get('section_path', '')}",
				f"Section paths: {metadata.get('section_paths', '')}",
				f"Cosine similarity: {result.cosine_similarity}",
				result.document,
			]
		)
	return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
	"""Run retrieval from validated artifacts and an existing active registry only."""

	parser = _build_parser()
	args = parser.parse_args(argv)
	if args.top_k < 1:
		parser.error("--top-k must be a positive integer")
	if args.top_k > DEFAULT_MAX_TOP_K:
		parser.error(f"--top-k must not exceed {DEFAULT_MAX_TOP_K}")
	if not args.query.strip():
		parser.error("--query must not be empty or whitespace-only")

	try:
		# Third-party model loading or database code must not write diagnostics into
		# machine-readable stdout. Human output is printed after this context.
		with contextlib.redirect_stdout(sys.stderr):
			artifacts = load_index_artifacts(args.strategy)
			db_path = args.db_path
			registry_path = db_path / "traveliq_active_collections.json"
			if not registry_path.is_file():
				raise VectorStoreError(
					f"No active vector-store registry found at {registry_path}; "
					f"index strategy {args.strategy!r} before retrieval"
				)
			store: VectorStore = ChromaVectorStore(db_path, strategy=args.strategy)
			stats = store.collection_stats()
			if stats.get("model_name") != artifacts.model_name:
				raise IncompatibleIndexError("Active collection model does not match validated artifacts")
			if stats.get("model_revision") != artifacts.model_revision:
				raise IncompatibleIndexError("Active collection revision does not match validated artifacts")
			validation = store.validate_collection(artifacts)
			if not validation.get("passed"):
				raise IncompatibleIndexError(
					"Active collection failed validation against artifacts: "
					+ "; ".join(validation.get("errors", []))
				)
			expected_identity = EmbeddingIdentity(
				model_name=artifacts.model_name,
				model_revision=artifacts.model_revision,
				dimension=int(artifacts.vectors.shape[1]),
			)
			provider: EmbeddingProvider = SentenceTransformerEmbeddingProvider(
				artifacts.model_name,
				revision=artifacts.model_revision,
				device=args.device,
			)
			retriever = SemanticRetriever(
				provider,
				store,
				strategy=args.strategy,
				expected_identity=expected_identity,
			)
			response = retriever.retrieve(
				RetrievalRequest(args.query, top_k=args.top_k, where=args.where_json)
			)
		if args.json_output:
			print(json.dumps(_response_to_json(response), ensure_ascii=False))
		else:
			print(_format_human_response(response))
		return 0
	except Exception as exc:
		print(f"Retrieval error: {exc}", file=sys.stderr)
		return 1


if __name__ == "__main__":
	raise SystemExit(main())
