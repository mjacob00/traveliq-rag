"""Reusable weighted-RRF orchestration for semantic and BM25 retrieval."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from src.retrieval_contracts import (
	LexicalResponseProtocol,
	SemanticResponseProtocol,
	finite_number,
	freeze,
	normalize_filter,
	thaw,
)

DEFAULT_TOP_K = 5
DEFAULT_CANDIDATES = 10
DEFAULT_RRF_K = 60
DEFAULT_MAX_TOP_K = 50
PROVENANCE_FIELDS = ("document_id", "source_url", "content_hash")


class SemanticRetrieverProtocol(Protocol):
	strategy: str
	max_top_k: int

	def retrieve(self, request: Any) -> SemanticResponseProtocol: ...


class LexicalRetrieverProtocol(Protocol):
	strategy: str
	max_top_k: int

	def retrieve(self, query: str, *, top_k: int, where: Mapping[str, Any] | None = None) -> LexicalResponseProtocol: ...


@dataclass(frozen=True, slots=True)
class HybridConfig:
	"""Immutable candidate budgets, RRF constant, and channel weights."""

	semantic_candidates: int = DEFAULT_CANDIDATES
	lexical_candidates: int = DEFAULT_CANDIDATES
	rrf_k: int = DEFAULT_RRF_K
	semantic_weight: float = 1.0
	lexical_weight: float = 1.0

	def __post_init__(self) -> None:
		for name in ("semantic_candidates", "lexical_candidates", "rrf_k"):
			value = getattr(self, name)
			if isinstance(value, bool) or not isinstance(value, int) or value < 1:
				raise ValueError(f"{name} must be a positive integer")
		for name in ("semantic_weight", "lexical_weight"):
			finite_number(getattr(self, name), name, minimum=0)
		if self.semantic_weight == 0 and self.lexical_weight == 0:
			raise ValueError("At least one retrieval weight must be positive")


@dataclass(frozen=True, slots=True)
class HybridRetrievalRequest:
	"""Query, final result count, and optional cross-backend metadata filter."""

	query: str
	top_k: int = DEFAULT_TOP_K
	where: Mapping[str, Any] | None = None

	def __post_init__(self) -> None:
		if not isinstance(self.query, str) or not self.query.strip():
			raise ValueError("query must not be empty or whitespace-only")
		if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
			raise ValueError("top_k must be a positive integer")
		object.__setattr__(self, "where", normalize_filter(self.where))


@dataclass(frozen=True, slots=True)
class HybridResult:
	"""One fused chunk with original channel results and separate score values."""

	chunk_id: str
	text: str
	metadata: Mapping[str, Any]
	rrf_score: float
	best_rank: int
	semantic_rank: int | None
	lexical_rank: int | None
	cosine_similarity: float | None
	bm25_score: float | None


@dataclass(frozen=True, slots=True)
class HybridTelemetry:
	"""Per-channel latency/counts and fusion-level candidate accounting."""

	semantic_ms: float
	lexical_ms: float
	fusion_ms: float
	total_ms: float
	semantic_candidate_count: int
	lexical_candidate_count: int
	unique_candidate_count: int
	overlap_count: int
	semantic_requested_candidates: int
	lexical_requested_candidates: int
	requested_top_k: int
	returned_count: int


@dataclass(frozen=True, slots=True)
class HybridRetrievalResponse:
	"""Immutable hybrid response; channel scores are never conflated."""

	query: str
	strategy: str
	results: tuple[HybridResult, ...]
	telemetry: HybridTelemetry


class HybridRetrievalError(RuntimeError):
	"""Raised when retrieval backends fail or return incompatible evidence."""


def _result_text(result: Any, *, semantic: bool) -> str:
	text = getattr(result, "document" if semantic else "text", None)
	if not isinstance(text, str):
		raise HybridRetrievalError("Retriever returned a result without valid passage text")
	return text


def _provenance(result: Any, *, semantic: bool) -> tuple[Any, ...]:
	metadata = getattr(result, "metadata", None)
	if not isinstance(metadata, Mapping):
		raise HybridRetrievalError("Retriever returned a result without metadata")
	values = tuple(metadata.get(field) for field in PROVENANCE_FIELDS)
	if any(not isinstance(value, str) or not value for value in values):
		raise HybridRetrievalError("Retriever result is missing required source provenance")
	return (_result_text(result, semantic=semantic), *values)


def _index_results(results: Sequence[Any], channel: str, *, semantic: bool) -> dict[str, Any]:
	indexed: dict[str, Any] = {}
	for result in results:
		chunk_id = getattr(result, "chunk_id", None)
		if not isinstance(chunk_id, str) or not chunk_id:
			raise HybridRetrievalError(f"{channel} returned a result with an invalid chunk ID")
		if chunk_id in indexed:
			raise HybridRetrievalError(f"{channel} returned duplicate chunk ID {chunk_id}")
		_provenance(result, semantic=semantic)
		indexed[chunk_id] = result
	return indexed


class HybridRetriever:
	"""Sequentially query injected retrievers and fuse by source chunk ID."""

	def __init__(
		self,
		semantic_retriever: SemanticRetrieverProtocol,
		lexical_retriever: LexicalRetrieverProtocol,
		*,
		config: HybridConfig = HybridConfig(),
		max_top_k: int = DEFAULT_MAX_TOP_K,
		source_chunks: Mapping[str, Mapping[str, Any]] | None = None,
	) -> None:
		if isinstance(max_top_k, bool) or not isinstance(max_top_k, int) or not 1 <= max_top_k <= DEFAULT_MAX_TOP_K:
			raise ValueError(f"max_top_k must be an integer between 1 and {DEFAULT_MAX_TOP_K}")
		if not isinstance(config, HybridConfig):
			raise TypeError("config must be a HybridConfig")
		if config.semantic_candidates > semantic_retriever.max_top_k:
			raise ValueError("semantic_candidates exceed semantic retriever max_top_k")
		if config.lexical_candidates > lexical_retriever.max_top_k:
			raise ValueError("lexical_candidates exceed lexical retriever max_top_k")
		self.semantic_retriever = semantic_retriever
		self.lexical_retriever = lexical_retriever
		self.config = config
		self.max_top_k = max_top_k
		self.source_chunks = source_chunks

	def retrieve(self, request: HybridRetrievalRequest) -> HybridRetrievalResponse:
		"""Retrieve sequentially, validate provenance, and return deterministic RRF."""
		if not isinstance(request, HybridRetrievalRequest):
			raise TypeError("request must be a HybridRetrievalRequest")
		if request.top_k > self.max_top_k:
			raise ValueError(f"top_k must not exceed configured maximum {self.max_top_k}")
		where = thaw(request.where) if request.where is not None else None
		started = time.perf_counter()
		try:
			from src.retriever import RetrievalRequest
			semantic_response = self.semantic_retriever.retrieve(
				RetrievalRequest(request.query, top_k=self.config.semantic_candidates, where=where)
			)
		except Exception as exc:
			raise HybridRetrievalError(f"Semantic retrieval failed: {exc}") from exc
		semantic_done = time.perf_counter()
		try:
			lexical_response = self.lexical_retriever.retrieve(
				request.query, top_k=self.config.lexical_candidates, where=where
			)
		except Exception as exc:
			raise HybridRetrievalError(f"Lexical retrieval failed: {exc}") from exc
		lexical_done = time.perf_counter()
		if semantic_response.strategy != lexical_response.strategy:
			raise HybridRetrievalError("Semantic and lexical retrievers use incompatible strategies")
		semantic = _index_results(semantic_response.results, "SemanticRetriever", semantic=True)
		lexical = _index_results(lexical_response.results, "BM25Retriever", semantic=False)
		for chunk_id in semantic.keys() & lexical.keys():
			if _provenance(semantic[chunk_id], semantic=True) != _provenance(lexical[chunk_id], semantic=False):
				raise HybridRetrievalError(
					f"Semantic and lexical provenance disagree for chunk ID {chunk_id}"
				)
		if self.source_chunks is not None:
			for chunk_id, result in (*semantic.items(), *lexical.items()):
				source = self.source_chunks.get(chunk_id)
				if source is None:
					raise HybridRetrievalError(f"Retriever returned unknown source chunk ID {chunk_id}")
				semantic_channel = chunk_id in semantic and result is semantic.get(chunk_id)
				actual = _provenance(result, semantic=semantic_channel)
				expected = (source.get("text"), *(source.get(field) for field in PROVENANCE_FIELDS))
				if actual != expected:
					raise HybridRetrievalError(f"Retrieved text or provenance differs from source chunk {chunk_id}")
				if hashlib.sha256(actual[0].encode("utf-8")).hexdigest() != source.get("content_hash"):
					raise HybridRetrievalError(f"Retrieved text fails source content hash for chunk {chunk_id}")

		fusion_started = time.perf_counter()
		ranks: dict[str, tuple[int | None, int | None, float]] = {}
		for position, chunk_id in enumerate(semantic, 1):
			if self.config.semantic_weight > 0:
				ranks[chunk_id] = (position, None, self.config.semantic_weight / (self.config.rrf_k + position))
		for position, chunk_id in enumerate(lexical, 1):
			if self.config.lexical_weight == 0:
				continue
			sem_rank, _, score = ranks.get(chunk_id, (None, None, 0.0))
			ranks[chunk_id] = (sem_rank, position, score + self.config.lexical_weight / (self.config.rrf_k + position))
		ordered = sorted(
			ranks,
			key=lambda key: (-ranks[key][2], min(value for value in ranks[key][:2] if value is not None), key),
		)[: request.top_k]
		fused: list[HybridResult] = []
		for chunk_id in ordered:
			semantic_result = semantic.get(chunk_id)
			lexical_result = lexical.get(chunk_id)
			sem_rank, lex_rank, score = ranks[chunk_id]
			primary = semantic_result if semantic_result is not None else lexical_result
			assert primary is not None
			metadata = primary.metadata
			fused.append(HybridResult(
				chunk_id=chunk_id,
				text=_result_text(primary, semantic=semantic_result is not None),
				metadata=freeze(metadata),
				rrf_score=score,
				best_rank=min(value for value in (sem_rank, lex_rank) if value is not None),
				semantic_rank=sem_rank,
				lexical_rank=lex_rank,
				cosine_similarity=getattr(semantic_result, "cosine_similarity", None),
				bm25_score=getattr(lexical_result, "bm25_score", None),
			))
		fusion_done = time.perf_counter()
		semantic_ms = float(semantic_response.telemetry.total_ms)
		lexical_ms = float(lexical_response.telemetry.total_ms)
		telemetry = HybridTelemetry(
			semantic_ms=semantic_ms,
			lexical_ms=lexical_ms,
			fusion_ms=(fusion_done - fusion_started) * 1000,
			total_ms=(fusion_done - started) * 1000,
			semantic_candidate_count=len(semantic),
			lexical_candidate_count=int(getattr(lexical_response.telemetry, "candidate_count", len(lexical))),
			unique_candidate_count=len(semantic.keys() | lexical.keys()),
			overlap_count=len(semantic.keys() & lexical.keys()),
			semantic_requested_candidates=self.config.semantic_candidates,
			lexical_requested_candidates=self.config.lexical_candidates,
			requested_top_k=request.top_k,
			returned_count=len(fused),
		)
		return HybridRetrievalResponse(request.query, semantic_response.strategy, tuple(fused), telemetry)


def _parse_where(value: str) -> dict[str, Any]:
	try:
		parsed = json.loads(value)
	except json.JSONDecodeError as exc:
		raise argparse.ArgumentTypeError(f"invalid JSON: {exc.msg}") from exc
	if not isinstance(parsed, dict):
		raise argparse.ArgumentTypeError("must be a JSON object")
	try:
		normalize_filter(parsed)
	except ValueError as exc:
		raise argparse.ArgumentTypeError(str(exc)) from exc
	return parsed


def _json_response(response: HybridRetrievalResponse) -> dict[str, Any]:
	return {
		"query": response.query,
		"strategy": response.strategy,
		"telemetry": asdict(response.telemetry),
		"results": [{
			"rank": rank,
			"chunk_id": item.chunk_id,
			"text": item.text,
			"metadata": thaw(item.metadata),
			"rrf_score": item.rrf_score,
			"best_rank": item.best_rank,
			"semantic_rank": item.semantic_rank,
			"lexical_rank": item.lexical_rank,
			"cosine_similarity": item.cosine_similarity,
			"bm25_score": item.bm25_score,
		} for rank, item in enumerate(response.results, 1)],
	}


def _build_parser() -> argparse.ArgumentParser:
	from src.vector_store import DEFAULT_DB_PATH, STRATEGIES
	parser = argparse.ArgumentParser(description="Search validated active TravelIQ collections with hybrid retrieval.")
	parser.add_argument("--query", required=True)
	parser.add_argument("--strategy", choices=STRATEGIES, default="recursive")
	parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
	parser.add_argument("--semantic-candidates", type=int, default=DEFAULT_CANDIDATES)
	parser.add_argument("--lexical-candidates", type=int, default=DEFAULT_CANDIDATES)
	parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
	parser.add_argument("--semantic-weight", type=float, default=1.0)
	parser.add_argument("--lexical-weight", type=float, default=1.0)
	parser.add_argument("--where-json", type=_parse_where, default=None)
	parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
	parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
	parser.add_argument("--json", action="store_true", dest="json_output")
	return parser


def main(argv: Sequence[str] | None = None) -> int:
	"""Validate existing active artifacts, then perform read-only hybrid search."""
	from src.bm25_retriever import BM25Retriever
	from src.embeddings import EmbeddingIdentity, SentenceTransformerEmbeddingProvider
	from src.retriever import SemanticRetriever
	from src.vector_store import (
		ChromaVectorStore, IncompatibleIndexError, VectorStoreError, load_index_artifacts,
	)

	parser = _build_parser()
	args = parser.parse_args(argv)
	if not args.query.strip():
		parser.error("--query must not be empty or whitespace-only")
	for name in ("top_k", "semantic_candidates", "lexical_candidates", "rrf_k"):
		if getattr(args, name) < 1 or getattr(args, name) > DEFAULT_MAX_TOP_K and name != "rrf_k":
			parser.error(f"--{name.replace('_', '-')} is outside the supported range")
	try:
		config = HybridConfig(args.semantic_candidates, args.lexical_candidates, args.rrf_k, args.semantic_weight, args.lexical_weight)
		with contextlib.redirect_stdout(sys.stderr):
			artifacts = load_index_artifacts(args.strategy)
			registry = args.db_path / "traveliq_active_collections.json"
			if not registry.is_file():
				raise VectorStoreError(f"No active vector-store registry at {registry}; refusing to create or index one")
			store = ChromaVectorStore(args.db_path, strategy=args.strategy)
			stats = store.collection_stats()
			collection_state = tuple(
				stats.get(key) for key in ("collection_name", "index_fingerprint", "count", "model_name", "model_revision")
			)
			registry_digest = hashlib.sha256(registry.read_bytes()).hexdigest()
			if stats.get("model_name") != artifacts.model_name or stats.get("model_revision") != artifacts.model_revision:
				raise IncompatibleIndexError("Active collection identity differs from validated embedding artifacts")
			validation = store.validate_collection(artifacts)
			if not validation.get("passed"):
				raise IncompatibleIndexError("Active collection failed validation: " + "; ".join(validation.get("errors", [])))
			identity = EmbeddingIdentity(artifacts.model_name, artifacts.model_revision, int(artifacts.vectors.shape[1]))
			provider = SentenceTransformerEmbeddingProvider(artifacts.model_name, revision=artifacts.model_revision, device=args.device)
			semantic = SemanticRetriever(provider, store, strategy=args.strategy, max_top_k=args.semantic_candidates, expected_identity=identity)
			lexical = BM25Retriever(artifacts.chunks, strategy=args.strategy, tokenizer_strategy="stopwords", max_top_k=args.lexical_candidates)
			chunks_by_id = {chunk["chunk_id"]: chunk for chunk in artifacts.chunks}
			if len(chunks_by_id) != len(artifacts.chunks):
				raise IncompatibleIndexError("Validated source corpus contains duplicate chunk IDs")
			service = HybridRetriever(semantic, lexical, config=config, source_chunks=chunks_by_id)
			response = service.retrieve(HybridRetrievalRequest(args.query, args.top_k, args.where_json))
			final_stats = store.collection_stats()
			final_state = tuple(
				final_stats.get(key) for key in ("collection_name", "index_fingerprint", "count", "model_name", "model_revision")
			)
			if final_state != collection_state:
				raise IncompatibleIndexError("Active collection state changed during read-only retrieval")
			if hashlib.sha256(registry.read_bytes()).hexdigest() != registry_digest:
				raise IncompatibleIndexError("Active collection registry changed during retrieval")
			final_validation = store.validate_collection(artifacts)
			if not final_validation.get("passed"):
				raise IncompatibleIndexError("Active collection failed post-query validation: " + "; ".join(final_validation.get("errors", [])))
		if args.json_output:
			print(json.dumps(_json_response(response), ensure_ascii=False))
		else:
			print(f"Query: {response.query}\nStrategy: {response.strategy}")
			print(f"Latency: semantic {response.telemetry.semantic_ms:.2f} ms; BM25 {response.telemetry.lexical_ms:.2f} ms; total {response.telemetry.total_ms:.2f} ms")
			for rank, item in enumerate(response.results, 1):
				print(f"\n{rank}. {item.metadata.get('title', '')} [{item.chunk_id}] RRF={item.rrf_score:.8f} (semantic rank={item.semantic_rank}, BM25 rank={item.lexical_rank})")
				print(f"{item.metadata.get('source_url', '')}\n{item.text}")
		return 0
	except Exception as exc:
		print(f"Hybrid retrieval error: {exc}", file=sys.stderr)
		return 1


if __name__ == "__main__":
	raise SystemExit(main())