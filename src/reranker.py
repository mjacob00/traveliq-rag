"""Provider-neutral cross-encoder reranking for TravelIQ retrieval candidates."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

import numpy as np

from src.hybrid_retriever import (
	HybridConfig,
	HybridRetrievalRequest,
	HybridRetrievalResponse,
	HybridRetriever,
)
from src.retrieval_contracts import freeze, thaw

DEFAULT_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
DEFAULT_DEVICE = "auto"
DEFAULT_BATCH_SIZE = 8
DEFAULT_MAX_CANDIDATES = 20
DEFAULT_TOP_K = 4
DEFAULT_MAX_PAIR_TOKENS = 512
TRUNCATION_POLICIES = ("strict", "passage-only")


@dataclass(frozen=True, slots=True)
class RerankerConfig:
	"""Immutable cross-encoder execution and result configuration."""
	model_name: str = DEFAULT_MODEL_NAME
	model_revision: str | None = None
	device: str = DEFAULT_DEVICE
	batch_size: int = DEFAULT_BATCH_SIZE
	max_candidates: int = DEFAULT_MAX_CANDIDATES
	top_k: int = DEFAULT_TOP_K
	max_pair_tokens: int = DEFAULT_MAX_PAIR_TOKENS
	truncation_policy: str = "strict"
	scoring_mode: str = "raw-logit"

	def __post_init__(self) -> None:
		if not isinstance(self.model_name, str) or not self.model_name.strip():
			raise ValueError("model_name must not be empty")
		if self.model_revision is not None and (not isinstance(self.model_revision, str) or not self.model_revision.strip()):
			raise ValueError("model_revision must be a non-empty string or None")
		if self.device not in {"auto", "cpu", "mps"}:
			raise ValueError("device must be one of: auto, cpu, mps")
		for name in ("batch_size", "max_candidates", "top_k", "max_pair_tokens"):
			value = getattr(self, name)
			if isinstance(value, bool) or not isinstance(value, int) or value < 1:
				raise ValueError(f"{name} must be a positive integer")
		if self.max_candidates > 50:
			raise ValueError("max_candidates must not exceed 50")
		if self.max_pair_tokens > 512:
			raise ValueError("max_pair_tokens must not exceed 512")
		if self.truncation_policy not in TRUNCATION_POLICIES:
			raise ValueError("truncation_policy must be strict or passage-only")
		if self.scoring_mode != "raw-logit":
			raise ValueError("scoring_mode must be raw-logit")


@dataclass(frozen=True, slots=True)
class RerankerIdentity:
	"""Model provenance and whether the execution is immutable/pinned."""
	model_name: str
	model_revision: str | None
	device: str
	pinned: bool

	def __post_init__(self) -> None:
		if not isinstance(self.model_name, str) or not self.model_name.strip():
			raise ValueError("model_name must not be empty")
		if self.model_revision is not None and (not isinstance(self.model_revision, str) or not self.model_revision.strip()):
			raise ValueError("model_revision must be a non-empty string or None")

	@property
	def execution_mode(self) -> str:
		return "pinned" if self.pinned else "experimental"


@dataclass(frozen=True, slots=True)
class RerankerRequest:
	"""A question and existing fused retrieval candidates."""
	query: str
	candidates: Sequence[Any]
	top_k: int | None = None
	strategy: str = ""

	def __post_init__(self) -> None:
		if not isinstance(self.query, str) or not self.query.strip():
			raise ValueError("query must not be empty or whitespace-only")
		if isinstance(self.candidates, (str, bytes)) or not isinstance(self.candidates, Sequence):
			raise TypeError("candidates must be a sequence")
		object.__setattr__(self, "candidates", tuple(self.candidates))
		if self.top_k is not None:
			if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
				raise ValueError("top_k must be a positive integer")
		if not isinstance(self.strategy, str):
			raise ValueError("strategy must be a string")


@dataclass(frozen=True, slots=True)
class RerankerTelemetry:
	"""Model lifecycle, token, inference, and total reranking measurements."""
	initialization_ms: float
	tokenization_ms: float
	inference_ms: float
	total_ms: float
	requested_candidate_count: int
	scored_count: int
	returned_count: int
	truncated_pair_count: int
	maximum_pair_length: int
	model_identity: RerankerIdentity
	device: str
	original_pair_lengths: tuple[int, ...] = ()
	scoring_pair_lengths: tuple[int, ...] = ()
	removed_token_counts: tuple[int, ...] = ()
	pair_details: tuple[Any, ...] = ()


@dataclass(frozen=True, slots=True)
class RerankPairTelemetry:
	"""One complete pair's token accounting, preserved by chunk ID."""
	chunk_id: str
	original_pair_length: int
	scoring_pair_length: int
	removed_token_count: int
	truncated: bool


@dataclass(frozen=True, slots=True)
class RerankerResult:
	"""One result retaining all fused evidence and channel scores."""
	chunk_id: str
	text: str
	metadata: Mapping[str, Any]
	rrf_score: float
	best_rank: int
	semantic_rank: int | None
	lexical_rank: int | None
	cosine_similarity: float | None
	bm25_score: float | None
	cross_encoder_score: float
	original_fused_rank: int


@dataclass(frozen=True, slots=True)
class RerankerResponse:
	"""Immutable reranked evidence and reproducibility telemetry."""
	query: str
	strategy: str
	results: tuple[RerankerResult, ...]
	telemetry: RerankerTelemetry


class RerankerError(RuntimeError):
	"""Raised for reranker configuration, token, model, or score failures."""


class RerankerProtocol(Protocol):
	def rerank(self, request: RerankerRequest) -> RerankerResponse: ...


# Descriptive aliases for callers that use explicit cross-encoder naming.
CrossEncoderResult = RerankerResult
CrossEncoderResponse = RerankerResponse
CrossEncoderTelemetry = RerankerTelemetry


def resolve_device(device: str, *, mps_available: bool | None = None) -> str:
	"""Resolve an execution device and fail explicitly for unavailable MPS."""
	if device not in {"auto", "cpu", "mps"}:
		raise ValueError("device must be one of: auto, cpu, mps")
	if device == "cpu":
		return "cpu"
	if mps_available is None:
		try:
			import torch
			mps_available = bool(torch.backends.mps.is_available())
		except ImportError as exc:
			raise RuntimeError("PyTorch is required to resolve the reranker device") from exc
	if device == "mps":
		if not mps_available:
			raise RuntimeError("MPS was explicitly requested but is unavailable")
		return "mps"
	return "mps" if mps_available else "cpu"


def _sync_mps(device: str) -> None:
	if device == "mps":
		import torch
		if hasattr(torch, "mps"):
			torch.mps.synchronize()


def _encoded_ids(encoded: Any) -> list[Any]:
	if isinstance(encoded, Mapping):
		encoded = encoded.get("input_ids")
	if encoded is None:
		raise RerankerError("Cross-encoder tokenizer returned no input_ids")
	ids = encoded
	if isinstance(ids, (list, tuple)) and ids and isinstance(ids[0], (list, tuple)):
		ids = ids[0]
	if not isinstance(ids, (list, tuple)):
		raise RerankerError("Cross-encoder tokenizer returned invalid input_ids")
	return list(ids)


class SentenceTransformerCrossEncoderReranker:
	"""Lazy Sentence Transformers CrossEncoder adapter with strict validation."""

	def __init__(
		self,
		config: RerankerConfig | None = None,
		*,
		model: Any | None = None,
		model_loader: Callable[..., Any] | None = None,
		mps_available: bool | None = None,
	) -> None:
		if config is None:
			config = RerankerConfig()
		if not isinstance(config, RerankerConfig):
			raise TypeError("config must be a RerankerConfig")
		self.config = config
		self.device = resolve_device(config.device, mps_available=mps_available)
		self._model_loader = model_loader
		self._model: Any | None = None
		self._tokenizer: Any | None = None
		self.resolved_revision: str | None = None
		self.initialization_ms = 0.0
		if model is not None:
			self._adopt_model(model)

	def _resolve_model_revision(self, model: Any) -> str | None:
		if self.config.model_revision is not None:
			return self.config.model_revision
		for candidate in (
			getattr(model, "_commit_hash", None),
			getattr(getattr(model, "model", None), "config", None)._commit_hash
				if hasattr(getattr(getattr(model, "model", None), "config", None), "_commit_hash") else None,
			getattr(getattr(model, "tokenizer", None), "init_kwargs", {}).get("_commit_hash")
				if isinstance(getattr(getattr(model, "tokenizer", None), "init_kwargs", None), dict) else None,
		):
			if isinstance(candidate, str) and candidate:
				return candidate
		if not Path(self.config.model_name).exists():
			try:
				from huggingface_hub import snapshot_download
				snapshot_path = Path(snapshot_download(
					repo_id=self.config.model_name,
					revision=None,
					local_files_only=True,
				))
			except Exception:
				return None
		return None

	def _adopt_model(self, model: Any) -> None:
		self._model = model
		self._tokenizer = getattr(model, "tokenizer", None)
		if self._tokenizer is None:
			raise RerankerError("Cross-encoder model does not expose a tokenizer")
		self.resolved_revision = self._resolve_model_revision(model)

	def _load_model(self) -> Any:
		if self._model is not None:
			return self._model
		started = time.perf_counter()
		loader = self._model_loader
		if loader is None:
			try:
				from sentence_transformers import CrossEncoder
			except ImportError as exc:
				raise RerankerError("sentence-transformers is required for cross-encoder reranking") from exc
			loader = CrossEncoder
		kwargs: dict[str, Any] = {
			"device": self.device,
			"max_length": 512,
			"trust_remote_code": False,
		}
		if self.config.model_revision is not None:
			kwargs["revision"] = self.config.model_revision
		try:
			model = loader(self.config.model_name, **kwargs)
		except Exception as exc:
			raise RerankerError(f"Unable to initialize cross-encoder model: {exc}") from exc
		_sync_mps(self.device)
		self.initialization_ms = (time.perf_counter() - started) * 1000
		self._adopt_model(model)
		return model

	@property
	def identity(self) -> RerankerIdentity:
		model = self._load_model()
		del model
		return RerankerIdentity(
			model_name=self.config.model_name,
			model_revision=self.resolved_revision,
			device=self.device,
			pinned=self.resolved_revision is not None,
		)

	def _pair_limit(self) -> int:
		model = self._model
		limits = [self.config.max_pair_tokens]
		for value in (
			getattr(model, "max_seq_length", None),
			getattr(getattr(model, "model", None), "config", None).max_position_embeddings
				if hasattr(getattr(getattr(model, "model", None), "config", None), "max_position_embeddings") else None,
			getattr(self._tokenizer, "model_max_length", None),
		):
			if isinstance(value, int) and not isinstance(value, bool) and 0 < value < 1_000_000:
				limits.append(value)
		return min(limits)

	def _pair_length(self, question: str, passage: str) -> int:
		try:
			encoded = self._tokenizer(
				question,
				passage,
				add_special_tokens=True,
				truncation=False,
			)
		except Exception as exc:
			raise RerankerError(f"Cross-encoder tokenization failed: {exc}") from exc
		return len(_encoded_ids(encoded))

	def _prepare_pair(self, question: str, passage: str, limit: int) -> tuple[str, int, int, bool]:
		original_length = self._pair_length(question, passage)
		if original_length <= limit:
			return passage, original_length, original_length, False
		if self.config.truncation_policy == "strict":
			raise RerankerError(
				f"Question-passage pair requires {original_length} tokens, exceeding limit {limit}; "
				"use passage-only truncation explicitly"
			)
		try:
			question_ids = _encoded_ids(self._tokenizer(question, add_special_tokens=False, truncation=False))
			passage_ids = _encoded_ids(self._tokenizer(passage, add_special_tokens=False, truncation=False))
		except Exception as exc:
			raise RerankerError(f"Cross-encoder tokenization failed: {exc}") from exc
		pair_specials = int(getattr(self._tokenizer, "num_special_tokens_to_add", lambda pair=False: 0)(pair=True))
		passage_budget = limit - len(question_ids) - pair_specials
		if passage_budget < 0:
			raise RerankerError(
				f"Question requires at least {len(question_ids)} tokens plus {pair_specials} pair-special tokens; "
				f"exceeding model pair limit {limit}; questions are never truncated"
			)
		truncated_ids = passage_ids[:passage_budget]
		try:
			scoring_passage = self._tokenizer.decode(
				truncated_ids,
				skip_special_tokens=True,
				clean_up_tokenization_spaces=False,
			)
		except Exception as exc:
			raise RerankerError(f"Unable to decode truncated passage: {exc}") from exc
		scored_length = self._pair_length(question, scoring_passage)
		while truncated_ids and scored_length > limit:
			truncated_ids = truncated_ids[:-1]
			scoring_passage = self._tokenizer.decode(truncated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
			scored_length = self._pair_length(question, scoring_passage)
		if scored_length > limit:
			raise RerankerError("Unable to fit pair within limit without truncating the question")
		return scoring_passage, original_length, scored_length, True

	def rerank(self, request: RerankerRequest) -> RerankerResponse:
		if not isinstance(request, RerankerRequest):
			raise TypeError("request must be a RerankerRequest")
		total_started = time.perf_counter()
		candidates = tuple(request.candidates)
		seen: set[str] = set()
		for candidate in candidates:
			chunk_id = getattr(candidate, "chunk_id", None)
			if not isinstance(chunk_id, str) or not chunk_id:
				raise RerankerError("Reranker candidate has an invalid chunk ID")
			if chunk_id in seen:
				raise RerankerError(f"Reranker candidate list contains duplicate chunk ID {chunk_id}")
			seen.add(chunk_id)
			text = getattr(candidate, "text", None)
			metadata = getattr(candidate, "metadata", None)
			if not isinstance(text, str) or not text:
				raise RerankerError("Reranker candidate is missing valid passage text")
			if not isinstance(metadata, Mapping):
				raise RerankerError("Reranker candidate is missing metadata")
		if len(candidates) > self.config.max_candidates:
			raise RerankerError(f"Requested candidate count exceeds max_candidates={self.config.max_candidates}")
		if not candidates:
			identity = RerankerIdentity(self.config.model_name, self.resolved_revision, self.device, self.resolved_revision is not None or self.config.model_revision is not None)
			telemetry = RerankerTelemetry(
				initialization_ms=0.0,
				tokenization_ms=0.0,
				inference_ms=0.0,
				total_ms=(time.perf_counter() - total_started) * 1000,
				requested_candidate_count=0,
				scored_count=0,
				returned_count=0,
				truncated_pair_count=0,
				maximum_pair_length=0,
				model_identity=identity,
				device=self.device,
			)
			return RerankerResponse(request.query, request.strategy, (), telemetry)

		load_started = time.perf_counter()
		model = self._load_model()
		initialization_ms = self.initialization_ms if self.initialization_ms else (time.perf_counter() - load_started) * 1000
		identity = RerankerIdentity(
			model_name=self.config.model_name,
			model_revision=self.resolved_revision,
			device=self.device,
			pinned=self.resolved_revision is not None,
		)
		limit = self._pair_limit()
		token_started = time.perf_counter()
		pairs: list[tuple[str, str]] = []
		pair_lengths: list[tuple[int, int]] = []
		pair_details: list[RerankPairTelemetry] = []
		truncated_count = 0
		for candidate in candidates:
			scoring_passage, original_length, scored_length, truncated = self._prepare_pair(request.query, candidate.text, limit)
			pairs.append((request.query, scoring_passage))
			pair_lengths.append((original_length, scored_length))
			pair_details.append(RerankPairTelemetry(
				chunk_id=candidate.chunk_id,
				original_pair_length=original_length,
				scoring_pair_length=scored_length,
				removed_token_count=max(0, original_length - scored_length),
				truncated=truncated,
			))
			truncated_count += int(truncated)
		tokenization_ms = (time.perf_counter() - token_started) * 1000
		maximum_pair_length = max(scored for _, scored in pair_lengths)

		_sync_mps(self.device)
		inference_started = time.perf_counter()
		try:
			raw = model.predict(pairs, batch_size=self.config.batch_size, show_progress_bar=False)
			scores = np.asarray(raw, dtype=np.float64).reshape(-1)
		except Exception as exc:
			raise RerankerError(f"Cross-encoder inference failed: {exc}") from exc
		_sync_mps(self.device)
		inference_ms = (time.perf_counter() - inference_started) * 1000
		if scores.shape != (len(pairs),):
			raise RerankerError(f"Cross-encoder returned {scores.size} scores for {len(pairs)} pairs")
		if not np.isfinite(scores).all():
			raise RerankerError("Cross-encoder returned a non-finite score")

		ordered = sorted(
			((index + 1, candidate, float(scores[index])) for index, candidate in enumerate(candidates)),
			key=lambda entry: (-entry[2], entry[0]),
		)
		top_k = request.top_k if request.top_k is not None else self.config.top_k
		if top_k > self.config.max_candidates:
			raise RerankerError(f"top_k must not exceed max_candidates={self.config.max_candidates}")
		if top_k > len(candidates):
			top_k = len(candidates)
		results = tuple(
			RerankerResult(
				chunk_id=candidate.chunk_id,
				text=candidate.text,
				metadata=freeze(candidate.metadata),
				rrf_score=float(candidate.rrf_score),
				best_rank=int(candidate.best_rank),
				semantic_rank=getattr(candidate, "semantic_rank", None),
				lexical_rank=getattr(candidate, "lexical_rank", None),
				cosine_similarity=getattr(candidate, "cosine_similarity", None),
				bm25_score=getattr(candidate, "bm25_score", None),
				cross_encoder_score=score,
				original_fused_rank=fused_rank,
			)
			for fused_rank, candidate, score in ordered[:top_k]
		)
		telemetry = RerankerTelemetry(
			initialization_ms=initialization_ms,
			tokenization_ms=tokenization_ms,
			inference_ms=inference_ms,
			total_ms=(time.perf_counter() - total_started) * 1000,
			requested_candidate_count=len(candidates),
			scored_count=len(pairs),
			returned_count=len(results),
			truncated_pair_count=truncated_count,
			maximum_pair_length=maximum_pair_length,
			model_identity=identity,
			device=self.device,
			original_pair_lengths=tuple(original for original, _ in pair_lengths),
			scoring_pair_lengths=tuple(scored for _, scored in pair_lengths),
			removed_token_counts=tuple(max(0, original - scored) for original, scored in pair_lengths),
			pair_details=tuple(pair_details),
		)
		strategy = getattr(candidates[0], "strategy", "")
		return RerankerResponse(request.query, request.strategy, results, telemetry)


def _parse_where(value: str) -> dict[str, Any]:
	try:
		parsed = json.loads(value)
	except json.JSONDecodeError as exc:
		raise argparse.ArgumentTypeError(f"invalid JSON: {exc.msg}") from exc
	if not isinstance(parsed, dict):
		raise argparse.ArgumentTypeError("must be a JSON object")
	try:
		from src.retrieval_contracts import normalize_filter
		normalize_filter(parsed)
	except ValueError as exc:
		raise argparse.ArgumentTypeError(str(exc)) from exc
	return parsed


def _response_to_json(response: RerankerResponse) -> dict[str, Any]:
	return {
		"query": response.query,
		"strategy": response.strategy,
		"telemetry": {
			**asdict(response.telemetry),
			"model_identity": {
				**asdict(response.telemetry.model_identity),
				"execution_mode": response.telemetry.model_identity.execution_mode,
			},
			"pair_details": [asdict(detail) for detail in response.telemetry.pair_details],
		},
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
			"cross_encoder_score": item.cross_encoder_score,
			"original_fused_rank": item.original_fused_rank,
		} for rank, item in enumerate(response.results, 1)],
	}


def _build_parser() -> argparse.ArgumentParser:
	from src.retriever import DEFAULT_DB_PATH
	from src.vector_store import STRATEGIES
	parser = argparse.ArgumentParser(description="Fuse and cross-encoder rerank validated TravelIQ retrieval candidates.")
	parser.add_argument("--query", required=True)
	parser.add_argument("--strategy", choices=STRATEGIES, default="recursive")
	parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
	parser.add_argument("--semantic-candidates", type=int, default=10)
	parser.add_argument("--lexical-candidates", type=int, default=10)
	parser.add_argument("--rrf-k", type=int, default=60)
	parser.add_argument("--semantic-weight", type=float, default=1.0)
	parser.add_argument("--lexical-weight", type=float, default=1.0)
	parser.add_argument("--candidate-limit", "--reranker-candidates", dest="candidate_limit", type=int, default=DEFAULT_MAX_CANDIDATES)
	parser.add_argument("--fused-candidates", type=int, default=None, help="Limit the fused pool; default uses the full unique union")
	parser.add_argument("--where-json", type=_parse_where, default=None)
	parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
	parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
	parser.add_argument("--model-revision", "--revision", dest="model_revision", default=None)
	parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
	parser.add_argument("--truncation-policy", choices=TRUNCATION_POLICIES, default="strict")
	parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
	parser.add_argument("--json", action="store_true", dest="json_output")
	return parser


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover
	"""Compose production hybrid retrieval and reusable cross-encoder reranking."""
	from src.bm25_retriever import BM25Retriever
	from src.embeddings import EmbeddingIdentity, SentenceTransformerEmbeddingProvider
	from src.retriever import SemanticRetriever
	from src.vector_store import (
		ChromaVectorStore,
		IncompatibleIndexError,
		VectorStoreError,
		load_index_artifacts,
	)

	parser = _build_parser()
	args = parser.parse_args(argv)
	if not args.query.strip():
		parser.error("--query must not be empty or whitespace-only")
	for name in ("top_k", "semantic_candidates", "lexical_candidates", "candidate_limit"):
		value = getattr(args, name)
		if isinstance(value, bool) or not isinstance(value, int) or value < 1:
			parser.error(f"--{name.replace('_', '-')} must be a positive integer")
	if args.semantic_candidates > 50 or args.lexical_candidates > 50:
		parser.error("--semantic-candidates and --lexical-candidates must not exceed 50")
	if args.candidate_limit > 50:
		parser.error("--candidate-limit must not exceed 50")
	if args.fused_candidates is not None and args.fused_candidates < 1:
		parser.error("--fused-candidates must be a positive integer")

	try:
		with contextlib.redirect_stdout(sys.stderr):
			artifacts = load_index_artifacts(args.strategy)
			registry = args.db_path / "traveliq_active_collections.json"
			if not registry.is_file():
				raise VectorStoreError(f"No active vector-store registry at {registry}; refusing to create or index one")
			store = ChromaVectorStore(args.db_path, strategy=args.strategy)
			stats = store.collection_stats()
			collection_state = tuple(stats.get(key) for key in ("collection_name", "index_fingerprint", "count", "model_name", "model_revision"))
			registry_digest = hashlib.sha256(registry.read_bytes()).hexdigest()
			if stats.get("model_name") != artifacts.model_name or stats.get("model_revision") != artifacts.model_revision:
				raise IncompatibleIndexError("Active collection identity differs from validated embedding artifacts")
			validation = store.validate_collection(artifacts)
			if not validation.get("passed"):
				raise IncompatibleIndexError("Active collection failed validation: " + "; ".join(validation.get("errors", [])))
			identity = EmbeddingIdentity(artifacts.model_name, artifacts.model_revision, int(artifacts.vectors.shape[1]))
			embedding = SentenceTransformerEmbeddingProvider(artifacts.model_name, revision=artifacts.model_revision, device=args.device)
			semantic = SemanticRetriever(embedding, store, strategy=args.strategy, max_top_k=args.semantic_candidates, expected_identity=identity)
			lexical = BM25Retriever(artifacts.chunks, strategy=args.strategy, tokenizer_strategy="stopwords", max_top_k=args.lexical_candidates)
			chunks_by_id = {chunk["chunk_id"]: chunk for chunk in artifacts.chunks}
			if len(chunks_by_id) != len(artifacts.chunks):
				raise IncompatibleIndexError("Validated source corpus contains duplicate chunk IDs")
			hybrid_config = HybridConfig(args.semantic_candidates, args.lexical_candidates, args.rrf_k, args.semantic_weight, args.lexical_weight)
			hybrid = HybridRetriever(semantic, lexical, config=hybrid_config, source_chunks=chunks_by_id)
			full_union_limit = args.semantic_candidates + args.lexical_candidates
			fused_limit = args.fused_candidates if args.fused_candidates is not None else full_union_limit
			fused_limit = min(fused_limit, 50)
			fused: HybridRetrievalResponse = hybrid.retrieve(HybridRetrievalRequest(args.query, fused_limit, args.where_json))
			candidate_limit = min(args.candidate_limit, fused_limit)
			reranker_config = RerankerConfig(
				model_name=args.model_name,
				model_revision=args.model_revision,
				device=args.device,
				batch_size=args.batch_size,
				max_candidates=candidate_limit,
				top_k=min(args.top_k, candidate_limit),
				truncation_policy=args.truncation_policy,
			)
			reranker = SentenceTransformerCrossEncoderReranker(reranker_config)
			response = reranker.rerank(RerankerRequest(args.query, fused.results, top_k=min(args.top_k, candidate_limit), strategy=args.strategy))
			final_stats = store.collection_stats()
			final_state = tuple(final_stats.get(key) for key in ("collection_name", "index_fingerprint", "count", "model_name", "model_revision"))
			if final_state != collection_state:
				raise IncompatibleIndexError("Active collection state changed during read-only reranking")
			if hashlib.sha256(registry.read_bytes()).hexdigest() != registry_digest:
				raise IncompatibleIndexError("Active collection registry changed during reranking")
			final_validation = store.validate_collection(artifacts)
			if not final_validation.get("passed"):
				raise IncompatibleIndexError("Active collection failed post-query validation: " + "; ".join(final_validation.get("errors", [])))
		if args.json_output:
			print(json.dumps(_response_to_json(response), ensure_ascii=False))
		else:
			print(f"Query: {response.query}\nStrategy: {response.strategy}")
			identity = response.telemetry.model_identity
			print(f"Cross-encoder: {identity.model_name}@{identity.model_revision or 'unavailable'} ({identity.execution_mode}) on {identity.device}")
			print(f"Reranking latency: {response.telemetry.inference_ms:.2f} ms; total: {response.telemetry.total_ms:.2f} ms")
			for rank, item in enumerate(response.results, 1):
				print(f"\n{rank}. {item.metadata.get('title', '')} [{item.chunk_id}] cross-encoder={item.cross_encoder_score:.8f} original_fused_rank={item.original_fused_rank}")
				print(f"{item.metadata.get('source_url', '')}\n{item.text}")
		return 0
	except Exception as exc:
		print(f"Reranking error: {exc}", file=sys.stderr)
		return 1


if __name__ == "__main__":  # pragma: no cover
	raise SystemExit(main())
