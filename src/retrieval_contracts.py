"""Dependency-neutral contracts shared by TravelIQ retrieval backends."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable


def freeze(value: Any) -> Any:
	"""Recursively freeze mappings and JSON-style sequences."""
	if isinstance(value, Mapping):
		return MappingProxyType({key: freeze(item) for key, item in value.items()})
	if isinstance(value, (list, tuple)):
		return tuple(freeze(item) for item in value)
	return value


def thaw(value: Any) -> Any:
	"""Return ordinary dictionaries/lists for backend calls and JSON output."""
	if isinstance(value, Mapping):
		return {key: thaw(item) for key, item in value.items()}
	if isinstance(value, tuple):
		return [thaw(item) for item in value]
	return value


def normalize_filter(where: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
	"""Validate the common Chroma/BM25 scalar filter subset and freeze it.

	The subset intentionally excludes BM25-only fields such as ``chunk_id`` and
	``chunking_strategy``. Section paths are encoded as compact JSON strings to
	match the persisted Chroma metadata representation.
	"""
	if where is None:
		return None
	if not isinstance(where, Mapping) or not where:
		raise ValueError("where must be None or a non-empty metadata-filter mapping")
	fields = {
		"document_id", "title", "source_url", "strategy", "content_hash",
		"category", "retrieval_timestamp", "source_content_hash", "chunk_index",
		"token_count", "embedding_token_count", "section_path", "section_paths",
	}
	operators = {"$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin"}
	logical = {"$and", "$or"}
	numeric_fields = {"chunk_index", "token_count", "embedding_token_count"}

	def scalar(item: Any) -> bool:
		return (
			isinstance(item, (str, int, float, bool))
			and not isinstance(item, complex)
			and (not isinstance(item, float) or math.isfinite(item))
		)

	def normalize_node(node: Mapping[str, Any]) -> dict[str, Any]:
		if not node:
			raise ValueError("Filter expressions must not be empty")
		out: dict[str, Any] = {}
		for field, expression in node.items():
			if not isinstance(field, str):
				raise ValueError("Metadata filter field names must be strings")
			if field in logical:
				if not isinstance(expression, (list, tuple)) or not expression:
					raise ValueError(f"{field} requires a non-empty list of filter objects")
				if any(not isinstance(child, Mapping) for child in expression):
					raise ValueError(f"{field} entries must be filter objects")
				out[field] = [normalize_node(child) for child in expression]
				continue
			if field.startswith("$"):
				raise ValueError(f"Unsupported filter expression: {field}")
			if field not in fields:
				raise ValueError(f"Unsupported or backend-incompatible metadata field: {field}")
			if isinstance(expression, Mapping):
				if len(expression) != 1:
					raise ValueError(f"{field} must contain exactly one comparison operator")
				operator, operand = next(iter(expression.items()))
				if operator not in operators:
					raise ValueError(f"Unsupported metadata comparison: {operator}")
				if operator in {"$in", "$nin"}:
					if not isinstance(operand, (list, tuple)) or not operand or not all(scalar(v) for v in operand):
						raise ValueError(f"{operator} requires a non-empty list of scalar values")
					if field in numeric_fields and any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in operand):
						raise ValueError(f"{field} filters require numeric values")
					if field not in numeric_fields and any(not isinstance(v, str) for v in operand):
						raise ValueError(f"{field} filters require string values")
					operand = list(operand)
				elif not scalar(operand):
					raise ValueError(f"{operator} requires a scalar value")
				if operator in {"$gt", "$gte", "$lt", "$lte"}:
					if field not in numeric_fields:
						raise ValueError(f"{operator} is only supported for numeric metadata fields")
					if isinstance(operand, bool) or not isinstance(operand, (int, float)):
						raise ValueError(f"{operator} requires a numeric value")
				elif operator not in {"$in", "$nin"}:
					if field in numeric_fields and (isinstance(operand, bool) or not isinstance(operand, (int, float))):
						raise ValueError(f"{field} filters require numeric values")
					if field not in numeric_fields and not isinstance(operand, str):
						raise ValueError(f"{field} filters require string values")
				if field in {"section_path", "section_paths"} and operator in {"$in", "$nin"}:
					operand = [_normalize_section(field, item) for item in operand]
				else:
					operand = _normalize_section(field, operand)
				out[field] = {operator: operand}
			else:
				if not scalar(expression):
					raise ValueError("Metadata filter values must be scalars or comparison objects")
				if field in numeric_fields and (isinstance(expression, bool) or not isinstance(expression, (int, float))):
					raise ValueError(f"{field} filters require numeric values")
				if field not in numeric_fields and not isinstance(expression, str):
					raise ValueError(f"{field} filters require string values")
				out[field] = _normalize_section(field, expression)
		return out

	return freeze(normalize_node(where))


def _normalize_section(field: str, value: Any) -> Any:
	if field not in {"section_path", "section_paths"}:
		return value
	if not isinstance(value, str):
		raise ValueError(f"{field} filters must use the JSON-encoded string representation")
	try:
		decoded = json.loads(value)
	except json.JSONDecodeError as exc:
		raise ValueError(f"{field} filter must contain valid JSON") from exc
	if field == "section_path" and (
		not isinstance(decoded, list) or not all(isinstance(part, str) for part in decoded)
	):
		raise ValueError("section_path must encode a list of strings")
	if field == "section_paths" and (
		not isinstance(decoded, list)
		or any(not isinstance(path, list) or not all(isinstance(part, str) for part in path) for path in decoded)
	):
		raise ValueError("section_paths must encode a list of string paths")
	return json.dumps(decoded, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class RetrievalFilter:
	"""Validated immutable filter usable by both semantic and lexical stores."""

	where: Mapping[str, Any] | None = None

	def __post_init__(self) -> None:
		object.__setattr__(self, "where", normalize_filter(self.where))


@runtime_checkable
class SemanticResultProtocol(Protocol):
	chunk_id: str
	document: str
	metadata: Mapping[str, Any]
	distance: float | None
	cosine_similarity: float | None


@runtime_checkable
class LexicalResultProtocol(Protocol):
	chunk_id: str
	text: str
	metadata: Mapping[str, Any]
	bm25_score: float
	matched_terms: Sequence[str]
	rank: int


@runtime_checkable
class SemanticResponseProtocol(Protocol):
	strategy: str
	results: Sequence[SemanticResultProtocol]
	telemetry: Any


@runtime_checkable
class LexicalResponseProtocol(Protocol):
	strategy: str
	results: Sequence[LexicalResultProtocol]
	telemetry: Any


def finite_number(value: Any, name: str, *, minimum: float | None = None) -> float:
	"""Validate finite numeric configuration while excluding booleans."""
	if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
		raise ValueError(f"{name} must be a finite number")
	if minimum is not None and value < minimum:
		raise ValueError(f"{name} must be at least {minimum}")
	return float(value)