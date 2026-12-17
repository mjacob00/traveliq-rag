"""Reusable, in-memory BM25 lexical retrieval for TravelIQ chunk artifacts.

This module intentionally has no embedding, vector-store, model, or network
dependency. It indexes source ``text`` once and retains original chunk
provenance for every lexical result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from rank_bm25 import BM25Okapi

DEFAULT_TOP_K = 5
DEFAULT_MAX_TOP_K = 50
DEFAULT_CHUNKS_DIR = Path("data/chunks")
DEFAULT_TOKENIZER_STRATEGY = "stopwords"
# Mirror src.chunking.STRATEGIES without importing its Transformers dependency.
STRATEGIES = ("fixed", "recursive", "section_aware", "section_aware_v2")
TOKENIZER_STRATEGIES = ("baseline", "stopwords", "normalized")
STOP_WORDS = frozenset({
	"a", "an", "the", "is", "are", "be", "in", "on", "of", "to", "and", "or",
	"where", "what", "how", "can", "i", "my", "you", "your", "it", "for",
})
NORMALIZATION = MappingProxyType({
	"dogs": "dog",
	"pets": "pet",
	"leashes": "leash",
	"areas": "area",
	"temperatures": "temperature",
})
REQUIRED_FIELDS = (
	"chunk_id", "document_id", "title", "source_url", "category",
	"retrieval_timestamp", "source_content_hash", "chunk_index",
	"chunking_strategy", "section_path", "section_paths", "text", "content_hash",
)
_TEXT_TOKEN = re.compile(r"\b\w+\b")
_LOGICAL_OPERATORS = {"$and", "$or"}
_COMPARISON_OPERATORS = {"$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin"}
_FILTERABLE_FIELDS = frozenset({
	"chunk_id", "document_id", "title", "source_url", "category",
	"retrieval_timestamp", "source_content_hash", "chunk_index",
	"chunking_strategy", "strategy", "section_path", "section_paths",
	"content_hash", "token_count", "embedding_token_count",
})


def _is_filter_scalar(value: Any) -> bool:
	return isinstance(value, (str, int, float, bool)) and not isinstance(value, complex)


def tokenize(text: str, strategy: str = DEFAULT_TOKENIZER_STRATEGY) -> list[str]:
	"""Tokenize text with one of the deliberately limited experiment variants."""
	if not isinstance(text, str):
		raise ValueError("text must be a string")
	if strategy not in TOKENIZER_STRATEGIES:
		raise ValueError(f"Unknown tokenizer strategy: {strategy}")
	tokens = _TEXT_TOKEN.findall(text.lower())
	if strategy in {"stopwords", "normalized"}:
		tokens = [token for token in tokens if token not in STOP_WORDS]
	if strategy == "normalized":
		tokens = [NORMALIZATION.get(token, token) for token in tokens]
	return tokens


def _freeze(value: Any) -> Any:
	"""Recursively freeze JSON-style metadata and provenance values."""
	if isinstance(value, Mapping):
		return MappingProxyType({key: _freeze(item) for key, item in value.items()})
	if isinstance(value, (list, tuple)):
		return tuple(_freeze(item) for item in value)
	return value


def _thaw(value: Any) -> Any:
	"""Convert immutable metadata back to JSON-compatible containers."""
	if isinstance(value, Mapping):
		return {key: _thaw(item) for key, item in value.items()}
	if isinstance(value, tuple):
		return [_thaw(item) for item in value]
	return value


def _filter_value(chunk: Mapping[str, Any], field: str, strategy: str) -> Any:
	if field == "strategy":
		return strategy
	value = chunk.get(field)
	if field in {"section_path", "section_paths"} and value is not None:
		return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
	return value


def _validate_filter(where: Mapping[str, Any] | None, strategy: str) -> None:
	"""Validate the supported Chroma-like scalar metadata filter subset."""
	if where is None:
		return
	if not isinstance(where, Mapping) or not where:
		raise ValueError("where must be a non-empty metadata-filter mapping")
	for key, value in where.items():
		if key in _LOGICAL_OPERATORS:
			if not isinstance(value, (list, tuple)) or not value:
				raise ValueError(f"{key} requires a non-empty list of filter objects")
			for child in value:
				if not isinstance(child, Mapping):
					raise ValueError(f"{key} entries must be filter objects")
				_validate_filter(child, strategy)
			continue
		if key.startswith("$"):
			raise ValueError(f"Unsupported filter expression: {key}")
		if key not in _FILTERABLE_FIELDS:
			raise ValueError(f"Unsupported metadata filter field: {key}")
		if isinstance(value, Mapping):
			if len(value) != 1:
				raise ValueError(f"{key} must contain exactly one comparison operator")
			operator, operand = next(iter(value.items()))
			if operator not in _COMPARISON_OPERATORS:
				raise ValueError(f"Unsupported metadata comparison: {operator}")
			if operator in {"$in", "$nin"} and (
				not isinstance(operand, (list, tuple)) or not operand
			):
				raise ValueError(f"{operator} requires a non-empty list")
			if operator in {"$in", "$nin"} and not all(_is_filter_scalar(item) for item in operand):
				raise ValueError(f"{operator} values must be scalars")
			if operator not in {"$in", "$nin"} and not _is_filter_scalar(operand):
				raise ValueError(f"{operator} requires a scalar value")
		elif isinstance(value, (list, tuple, set)):
			raise ValueError("Metadata filter values must be scalars or comparison objects")
		elif not _is_filter_scalar(value):
			raise ValueError("Metadata filter values must be scalar")


def _matches_filter(chunk: Mapping[str, Any], where: Mapping[str, Any] | None, strategy: str) -> bool:
	if where is None:
		return True
	for field, expression in where.items():
		if field == "$and":
			if not all(_matches_filter(chunk, child, strategy) for child in expression):
				return False
			continue
		if field == "$or":
			if not any(_matches_filter(chunk, child, strategy) for child in expression):
				return False
			continue
		actual = _filter_value(chunk, field, strategy)
		if isinstance(expression, Mapping):
			operator, expected = next(iter(expression.items()))
			if operator in {"$eq", "$ne"}:
				matched = actual == expected
				if (operator == "$eq" and not matched) or (operator == "$ne" and matched):
					return False
			elif operator in {"$in", "$nin"}:
				matched = actual in expected
				if matched == (operator == "$nin"):
					return False
			else:
				if (
					isinstance(actual, bool)
					or not isinstance(actual, (int, float))
					or isinstance(expected, bool)
					or not isinstance(expected, (int, float))
				):
					raise ValueError(f"Invalid comparison for metadata field {field}")
				try:
					matched = {
						"$gt": actual > expected,
						"$gte": actual >= expected,
						"$lt": actual < expected,
						"$lte": actual <= expected,
					}[operator]
				except (TypeError, KeyError) as exc:
					raise ValueError(f"Invalid comparison for metadata field {field}") from exc
				if not matched:
					return False
		else:
			if actual != expression:
				return False
	return True


@dataclass(frozen=True, slots=True)
class LexicalRetrievalResult:
	"""One BM25-ranked source chunk, with lexical score kept distinct from cosine."""

	chunk_id: str
	text: str
	metadata: Mapping[str, Any]
	bm25_score: float
	matched_terms: tuple[str, ...]
	rank: int


@dataclass(frozen=True, slots=True)
class LexicalRetrievalTelemetry:
	"""Elapsed lexical-index/search timings and candidate/result counts."""

	initialization_ms: float
	tokenization_ms: float
	search_ms: float
	total_ms: float
	candidate_count: int
	requested_top_k: int
	returned_count: int


@dataclass(frozen=True, slots=True)
class LexicalRetrievalResponse:
	"""Immutable response contract for one lexical retrieval request."""

	query: str
	strategy: str
	tokenizer_strategy: str
	results: tuple[LexicalRetrievalResult, ...]
	telemetry: LexicalRetrievalTelemetry


class BM25Retriever:
	"""Build and reuse one global-corpus BM25Okapi index for source chunks."""

	def __init__(
		self,
		chunks: Sequence[Mapping[str, Any]],
		*,
		strategy: str = "recursive",
		tokenizer_strategy: str = DEFAULT_TOKENIZER_STRATEGY,
		k1: float = 1.5,
		b: float = 0.75,
		max_top_k: int = DEFAULT_MAX_TOP_K,
	) -> None:
		started = time.perf_counter()
		if strategy not in STRATEGIES:
			raise ValueError(f"Unknown chunking strategy: {strategy}")
		if tokenizer_strategy not in TOKENIZER_STRATEGIES:
			raise ValueError(f"Unknown tokenizer strategy: {tokenizer_strategy}")
		if isinstance(k1, bool) or not isinstance(k1, (int, float)) or not math.isfinite(k1) or k1 <= 0:
			raise ValueError("k1 must be a finite positive number")
		if isinstance(b, bool) or not isinstance(b, (int, float)) or not math.isfinite(b) or not 0 <= b <= 1:
			raise ValueError("b must be a finite number between 0 and 1")
		if isinstance(max_top_k, bool) or not isinstance(max_top_k, int) or not 1 <= max_top_k <= DEFAULT_MAX_TOP_K:
			raise ValueError(f"max_top_k must be an integer between 1 and {DEFAULT_MAX_TOP_K}")
		if not isinstance(chunks, Sequence) or isinstance(chunks, (str, bytes)) or not chunks:
			raise ValueError("corpus must be a non-empty sequence of chunk objects")

		copied_chunks: list[dict[str, Any]] = []
		seen_ids: set[str] = set()
		for index, source in enumerate(chunks):
			if not isinstance(source, Mapping):
				raise ValueError(f"Chunk {index} must be an object")
			chunk = dict(source)
			missing = [field for field in REQUIRED_FIELDS if field not in chunk]
			if missing:
				raise ValueError(f"Chunk {index} is missing required fields: {', '.join(missing)}")
			for field in (
				"chunk_id", "document_id", "title", "source_url", "category",
				"retrieval_timestamp", "source_content_hash", "chunking_strategy",
			):
				if not isinstance(chunk[field], str) or not chunk[field].strip():
					raise ValueError(f"Chunk {index} has invalid {field}")
			if chunk["chunking_strategy"] != strategy:
				raise ValueError(
					f"Chunk {index} strategy {chunk['chunking_strategy']!r} does not match {strategy!r}"
				)
			if isinstance(chunk["chunk_index"], bool) or not isinstance(chunk["chunk_index"], int) or chunk["chunk_index"] < 0:
				raise ValueError(f"Chunk {index} has invalid chunk_index")
			if not isinstance(chunk["section_path"], list) or not isinstance(chunk["section_paths"], list):
				raise ValueError(f"Chunk {index} section paths must be lists")
			if any(not isinstance(part, str) for part in chunk["section_path"]):
				raise ValueError(f"Chunk {index} section_path entries must be strings")
			if any(
				not isinstance(path, list) or any(not isinstance(part, str) for part in path)
				for path in chunk["section_paths"]
			):
				raise ValueError(f"Chunk {index} section_paths must contain string paths")
			if not isinstance(chunk["text"], str) or not chunk["text"].strip():
				raise ValueError(f"Chunk {index} has empty or invalid text")
			if not isinstance(chunk["content_hash"], str) or hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest() != chunk["content_hash"]:
				raise ValueError(f"Chunk {index} content hash does not match text")
			chunk_id = chunk["chunk_id"]
			if chunk_id in seen_ids:
				raise ValueError(f"Duplicate chunk ID: {chunk_id}")
			seen_ids.add(chunk_id)
			copied_chunks.append(chunk)

		self.strategy = strategy
		self.tokenizer_strategy = tokenizer_strategy
		self.k1 = float(k1)
		self.b = float(b)
		self.max_top_k = max_top_k
		self._chunks = tuple(_freeze(chunk) for chunk in copied_chunks)
		self._texts = tuple(chunk["text"] for chunk in copied_chunks)
		self._tokens = tuple(tokenize(text, tokenizer_strategy) for text in self._texts)
		# rank_bm25 divides by vocabulary size when calculating its average IDF.
		# A fully stop-word-only corpus is still a valid empty lexical index.
		self._bm25 = (
			BM25Okapi(self._tokens, k1=self.k1, b=self.b)
			if any(self._tokens)
			else None
		)
		self.initialization_ms = (time.perf_counter() - started) * 1000

	@classmethod
	def from_jsonl(cls, path: Path | str, **kwargs: Any) -> BM25Retriever:
		"""Load source chunks from JSONL and build one lexical index."""
		chunk_path = Path(path)
		if not chunk_path.is_file():
			raise FileNotFoundError(f"Chunk file not found: {chunk_path}")
		rows: list[dict[str, Any]] = []
		for line_number, line in enumerate(chunk_path.read_text(encoding="utf-8").splitlines(), 1):
			if not line.strip():
				continue
			try:
				row = json.loads(line)
			except json.JSONDecodeError as exc:
				raise ValueError(f"Invalid JSON in {chunk_path}:{line_number}: {exc}") from exc
			if not isinstance(row, dict):
				raise ValueError(f"Chunk at {chunk_path}:{line_number} must be a JSON object")
			rows.append(row)
		return cls(rows, **kwargs)

	def retrieve(
		self,
		query: str,
		*,
		top_k: int = DEFAULT_TOP_K,
		where: Mapping[str, Any] | None = None,
	) -> LexicalRetrievalResponse:
		"""Search with global BM25 statistics, then filter and select final top-K."""
		if not isinstance(query, str) or not query.strip():
			raise ValueError("query must not be empty or whitespace-only")
		if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= self.max_top_k:
			raise ValueError(f"top_k must be an integer between 1 and {self.max_top_k}")
		_validate_filter(where, self.strategy)
		total_started = time.perf_counter()
		tokenization_started = total_started
		query_tokens = tokenize(query, self.tokenizer_strategy)
		tokenization_ms = (time.perf_counter() - tokenization_started) * 1000
		search_started = time.perf_counter()
		query_terms = set(query_tokens)
		candidates: list[tuple[int, float, tuple[str, ...]]] = []
		if query_terms:
			scores = self._bm25.get_scores(query_tokens) if self._bm25 is not None else ()
			for index, (chunk, document_tokens) in enumerate(zip(self._chunks, self._tokens, strict=True)):
				matched_terms = tuple(sorted(query_terms.intersection(document_tokens)))
				if matched_terms and _matches_filter(chunk, where, self.strategy):
					candidates.append((index, float(scores[index]), matched_terms))
		candidates.sort(key=lambda candidate: (-candidate[1], candidate[0]))
		search_ms = (time.perf_counter() - search_started) * 1000
		selected = candidates[:top_k]
		results = tuple(
			LexicalRetrievalResult(
				chunk_id=self._chunks[index]["chunk_id"],
				text=self._texts[index],
				metadata=_freeze({
					key: value
					for key, value in self._chunks[index].items()
					if key not in {"text", "embedding_text"}
				}),
				bm25_score=score,
				matched_terms=matched,
				rank=rank,
			)
			for rank, (index, score, matched) in enumerate(selected, start=1)
		)
		telemetry = LexicalRetrievalTelemetry(
			initialization_ms=self.initialization_ms,
			tokenization_ms=tokenization_ms,
			search_ms=search_ms,
			total_ms=(time.perf_counter() - total_started) * 1000,
			candidate_count=len(candidates),
			requested_top_k=top_k,
			returned_count=len(results),
		)
		return LexicalRetrievalResponse(
			query=query,
			strategy=self.strategy,
			tokenizer_strategy=self.tokenizer_strategy,
			results=results,
			telemetry=telemetry,
		)


def _parse_where_json(value: str) -> dict[str, Any]:
	try:
		parsed = json.loads(value)
	except json.JSONDecodeError as exc:
		raise argparse.ArgumentTypeError(f"invalid JSON: {exc.msg}") from exc
	if not isinstance(parsed, dict):
		raise argparse.ArgumentTypeError("must be a JSON object")
	return parsed


def _build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Search TravelIQ chunks with BM25 lexical retrieval.")
	parser.add_argument("--query", required=True, help="Question or search text")
	parser.add_argument("--strategy", choices=STRATEGIES, default="recursive")
	parser.add_argument(
		"--tokenizer", choices=TOKENIZER_STRATEGIES, default=DEFAULT_TOKENIZER_STRATEGY
	)
	parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
	parser.add_argument("--where-json", type=_parse_where_json, default=None)
	parser.add_argument("--k1", type=float, default=1.5)
	parser.add_argument("--b", type=float, default=0.75)
	parser.add_argument("--json", action="store_true", dest="json_output")
	return parser


def _response_to_json(response: LexicalRetrievalResponse) -> dict[str, Any]:
	"""Serialize the immutable lexical response without relabeling its score."""
	return {
		"query": response.query,
		"strategy": response.strategy,
		"tokenizer_strategy": response.tokenizer_strategy,
		"telemetry": asdict(response.telemetry),
		"results": [
			{
				"rank": result.rank,
				"chunk_id": result.chunk_id,
				"text": result.text,
				"metadata": _thaw(result.metadata),
				"bm25_score": result.bm25_score,
				"matched_terms": list(result.matched_terms),
			}
			for result in response.results
		],
	}


def main(argv: Sequence[str] | None = None) -> int:
	"""Run a read-only lexical search; JSON data goes to stdout, errors to stderr."""
	parser = _build_parser()
	args = parser.parse_args(argv)
	if not 1 <= args.top_k <= DEFAULT_MAX_TOP_K:
		parser.error(f"--top-k must be between 1 and {DEFAULT_MAX_TOP_K}")
	if not args.query.strip():
		parser.error("--query must not be empty or whitespace-only")
	if not math.isfinite(args.k1) or args.k1 <= 0:
		parser.error("--k1 must be a finite positive number")
	if not math.isfinite(args.b) or not 0 <= args.b <= 1:
		parser.error("--b must be a finite number between 0 and 1")
	try:
		_validate_filter(args.where_json, args.strategy)
	except ValueError as exc:
		parser.error(str(exc))
	try:
		retriever = BM25Retriever.from_jsonl(
			DEFAULT_CHUNKS_DIR / f"{args.strategy}.jsonl",
			strategy=args.strategy,
			tokenizer_strategy=args.tokenizer,
			k1=args.k1,
			b=args.b,
		)
		response = retriever.retrieve(args.query, top_k=args.top_k, where=args.where_json)
	except Exception as exc:
		print(f"BM25 retrieval error: {exc}", file=sys.stderr)
		return 1
	if args.json_output:
		print(json.dumps(_response_to_json(response), ensure_ascii=False))
	else:
		print(f"Query: {response.query}")
		print(f"Strategy: {response.strategy}; tokenizer: {response.tokenizer_strategy}")
		print(f"Candidates: {response.telemetry.candidate_count}; returned: {response.telemetry.returned_count}")
		print(f"Latency: init {response.telemetry.initialization_ms:.2f} ms; tokenization {response.telemetry.tokenization_ms:.2f} ms; search {response.telemetry.search_ms:.2f} ms; total {response.telemetry.total_ms:.2f} ms")
		if not response.results:
			print("No lexical matches.")
		for result in response.results:
			print(f"\nRank {result.rank} | BM25 score: {result.bm25_score:.4f}")
			print(f"Chunk ID: {result.chunk_id}")
			print(f"Title: {result.metadata.get('title', '')}")
			print(f"Source: {result.metadata.get('source_url', '')}")
			print(f"Matched terms: {', '.join(result.matched_terms)}")
			print(result.text)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
