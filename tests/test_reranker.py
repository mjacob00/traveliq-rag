"""Offline unit tests for the provider-neutral TravelIQ cross-encoder reranker."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

from src.reranker import (
	RerankerConfig,
	RerankerError,
	RerankerRequest,
	SentenceTransformerCrossEncoderReranker,
	_build_parser,
	_response_to_json,
)


class FakeTokenizer:
	model_max_length = 512

	def __init__(self, special_tokens: int = 2) -> None:
		self.special_tokens = special_tokens
		self.calls: list[Any] = []

	def num_special_tokens_to_add(self, pair: bool = False) -> int:
		return self.special_tokens if pair else 0

	def __call__(
		self,
		question: str,
		passage: str | None = None,
		*,
		add_special_tokens: bool = True,
		truncation: bool = False,
	) -> dict[str, list[int]]:
		self.calls.append((question, passage, add_special_tokens, truncation))
		text = question if passage is None else question + " " + passage
		count = len(text.split())
		if add_special_tokens:
			count += self.special_tokens
		return {"input_ids": list(range(count))}

	def decode(self, ids: list[int], **kwargs: Any) -> str:
		return " ".join(f"token{i}" for i in ids)


class FakeModel:
	def __init__(self, scores: Any = None, error: Exception | None = None) -> None:
		self.tokenizer = FakeTokenizer()
		self.max_seq_length = 512
		self.scores = scores
		self.error = error
		self.calls: list[Any] = []
		self._commit_hash = None

	def predict(self, pairs: list[tuple[str, str]], **kwargs: Any) -> Any:
		self.calls.append((pairs, kwargs))
		if self.error:
			raise self.error
		if self.scores is None:
			return np.arange(len(pairs), dtype=float)[::-1]
		return self.scores


class Candidate:
	def __init__(self, chunk_id: str, text: str = "Passage", fused_rank: int = 1) -> None:
		self.chunk_id = chunk_id
		self.text = text
		self.metadata = MappingProxyType({"title": chunk_id, "source_url": f"https://example.test/{chunk_id}"})
		self.rrf_score = 1.0 / (61 + fused_rank)
		self.best_rank = fused_rank
		self.semantic_rank = fused_rank
		self.lexical_rank = None
		self.cosine_similarity = 0.9
		self.bm25_score = 2.0


def candidates(count: int = 3) -> tuple[Candidate, ...]:
	return tuple(Candidate(f"c{i}", f"Passage {i}", i + 1) for i in range(count))


def test_lazy_initialization_model_reuse_and_empty_candidates() -> None:
	loaded = 0
	model = FakeModel()

	def loader(*args: Any, **kwargs: Any) -> FakeModel:
		nonlocal loaded
		loaded += 1
		return model

	reranker = SentenceTransformerCrossEncoderReranker(model_loader=loader, mps_available=False)
	empty = reranker.rerank(RerankerRequest("dog rules", (), strategy="recursive"))
	assert loaded == 0 and empty.results == () and empty.telemetry.scored_count == 0

	response = reranker.rerank(RerankerRequest("dog rules", candidates(3), strategy="recursive"))
	assert loaded == 1 and len(model.calls) == 1
	reranker.rerank(RerankerRequest("dog rules", candidates(2)))
	assert loaded == 1 and len(model.calls) == 2


def test_device_selection_and_explicit_mps_failure() -> None:
	from src.reranker import resolve_device
	assert resolve_device("cpu", mps_available=True) == "cpu"
	assert resolve_device("auto", mps_available=True) == "mps"
	assert resolve_device("auto", mps_available=False) == "cpu"
	with pytest.raises(RuntimeError, match="MPS"):
		resolve_device("mps", mps_available=False)
	with pytest.raises(ValueError):
		resolve_device("cuda", mps_available=False)


def test_revision_handling_and_identity_status() -> None:
	model = FakeModel([0.1])
	model._commit_hash = "abcdef123"
	reranker = SentenceTransformerCrossEncoderReranker(model=model, mps_available=False)
	identity = reranker.identity
	assert identity.model_revision == "abcdef123"
	assert identity.execution_mode == "pinned"

	pinned = SentenceTransformerCrossEncoderReranker(
		RerankerConfig(model_revision="deadbeef"), model=model, mps_available=False
	)
	assert pinned.identity.model_revision == "deadbeef"
	assert pinned.identity.pinned

	no_revision = SentenceTransformerCrossEncoderReranker(RerankerConfig(model_name="/tmp/no-such-reranker-model"), model=FakeModel([0.1]), mps_available=False)
	assert no_revision.identity.model_revision is None
	assert no_revision.identity.execution_mode == "experimental"


@pytest.mark.parametrize("config", [
	{"model_name": ""}, {"batch_size": 0}, {"max_candidates": 51}, {"top_k": True},
	{"max_pair_tokens": 513}, {"truncation_policy": "silent"}, {"scoring_mode": "probability"},
	{"device": "cuda"}, {"model_revision": ""},
])
def test_configuration_validation(config: dict[str, Any]) -> None:
	with pytest.raises(ValueError):
		RerankerConfig(**config)


def test_raw_logit_ordering_and_deterministic_ties_preserve_evidence() -> None:
	model = FakeModel([0.5, 0.9, 0.5])
	reranker = SentenceTransformerCrossEncoderReranker(RerankerConfig(top_k=3), model=model, mps_available=False)
	response = reranker.rerank(RerankerRequest("dog rules", candidates(3), strategy="recursive"))
	assert [item.chunk_id for item in response.results] == ["c1", "c0", "c2"]
	assert [item.original_fused_rank for item in response.results] == [2, 1, 3]
	assert response.results[0].text == "Passage 1"
	assert response.results[0].metadata["source_url"] == "https://example.test/c1"
	assert response.results[0].cross_encoder_score == 0.9
	assert response.results[0].rrf_score != response.results[0].cross_encoder_score

	model = FakeModel([1.0, 1.0, 1.0])
	reranker = SentenceTransformerCrossEncoderReranker(RerankerConfig(top_k=3), model=model, mps_available=False)
	response = reranker.rerank(RerankerRequest("dog rules", candidates(3)))
	assert [item.chunk_id for item in response.results] == ["c0", "c1", "c2"]


@pytest.mark.parametrize("scores", [
	[np.nan], [np.inf], [], [0.1, 0.2], [[0.1, 0.2]],
])
def test_malformed_nonfinite_and_wrong_score_counts(scores: Any) -> None:
	model = FakeModel(scores)
	reranker = SentenceTransformerCrossEncoderReranker(RerankerConfig(top_k=1), model=model, mps_available=False)
	with pytest.raises(RerankerError):
		reranker.rerank(RerankerRequest("query", (Candidate("c0"),)))


def test_duplicate_candidates_and_top_k_boundaries() -> None:
	model = FakeModel([0.1, 0.2])
	reranker = SentenceTransformerCrossEncoderReranker(RerankerConfig(max_candidates=2, top_k=2), model=model, mps_available=False)
	with pytest.raises(RerankerError, match="duplicate"):
		reranker.rerank(RerankerRequest("query", (Candidate("x"), Candidate("x"))))
	response = reranker.rerank(RerankerRequest("query", candidates(2), top_k=1))
	assert len(response.results) == 1
	with pytest.raises(RerankerError, match="top_k"):
		reranker.rerank(RerankerRequest("query", candidates(2), top_k=3))


def test_top_k_exceeds_max_candidates_is_rejected() -> None:
	reranker = SentenceTransformerCrossEncoderReranker(RerankerConfig(max_candidates=1, top_k=2), model=FakeModel([0.1]), mps_available=False)
	with pytest.raises(RerankerError, match="top_k"):
		reranker.rerank(RerankerRequest("query", (Candidate("x"),)))


def test_strict_rejection_and_passage_only_truncation() -> None:
	model = FakeModel([0.1])
	model.max_seq_length = 8
	model.tokenizer.special_tokens = 2
	strict = SentenceTransformerCrossEncoderReranker(RerankerConfig(max_pair_tokens=8, truncation_policy="strict"), model=model, mps_available=False)
	with pytest.raises(RerankerError, match="exceeding limit"):
		strict.rerank(RerankerRequest("a b c", (Candidate("x", "one two three four five six"),)))

	model = FakeModel([0.1])
	model.max_seq_length = 8
	truncated = SentenceTransformerCrossEncoderReranker(RerankerConfig(max_pair_tokens=8, truncation_policy="passage-only"), model=model, mps_available=False)
	response = truncated.rerank(RerankerRequest("a b", (Candidate("x", "one two three four five six"),)))
	assert response.results[0].text == "one two three four five six"
	assert response.telemetry.truncated_pair_count == 1
	pair = response.telemetry.pair_details[0]
	assert pair.original_pair_length > pair.scoring_pair_length
	assert pair.removed_token_count == pair.original_pair_length - pair.scoring_pair_length


def test_oversized_question_never_truncated() -> None:
	model = FakeModel([0.1])
	model.max_seq_length = 5
	model.tokenizer.special_tokens = 2
	reranker = SentenceTransformerCrossEncoderReranker(RerankerConfig(max_pair_tokens=5, truncation_policy="passage-only"), model=model, mps_available=False)
	with pytest.raises(RerankerError, match="questions are never truncated"):
		reranker.rerank(RerankerRequest("one two three four", (Candidate("x", "passage"),)))


def test_request_evidence_validation_and_error_propagation() -> None:
	model = FakeModel(error=RuntimeError("boom"))
	reranker = SentenceTransformerCrossEncoderReranker(model=model, mps_available=False)
	with pytest.raises(RerankerError, match="inference failed") as captured:
		reranker.rerank(RerankerRequest("query", (Candidate("x", "text"),)))
	assert isinstance(captured.value.__cause__, RuntimeError)
	with pytest.raises(RerankerError, match="duplicate"):
		reranker.rerank(RerankerRequest("query", (Candidate("x"), Candidate("x"))))

	bad = Candidate("x")
	bad.text = ""
	with pytest.raises(RerankerError, match="passage text"):
		reranker.rerank(RerankerRequest("query", (bad,)))


def test_request_identity_and_filter_validation() -> None:
	with pytest.raises(ValueError, match="query"):
		RerankerRequest(" ", ())
	with pytest.raises(TypeError, match="sequence"):
		RerankerRequest("query", "not-a-sequence")
	with pytest.raises(ValueError, match="top_k"):
		RerankerRequest("query", (), top_k=0)
	from src.reranker import RerankerIdentity
	with pytest.raises(ValueError, match="model_name"):
		RerankerIdentity("", None, "cpu", False)
	with pytest.raises(ValueError, match="model_revision"):
		RerankerIdentity("model", "", "cpu", False)
	from src.reranker import _parse_where
	with pytest.raises(Exception):
		_parse_where("[1]")
	with pytest.raises(Exception):
		_parse_where("{bad")


def test_model_loader_and_tokenizer_error_propagation() -> None:
	def failing_loader(*args: Any, **kwargs: Any) -> Any:
		raise RuntimeError("model unavailable")
	reranker = SentenceTransformerCrossEncoderReranker(model_loader=failing_loader, mps_available=False)
	with pytest.raises(RerankerError, match="Unable to initialize"):
		reranker.rerank(RerankerRequest("query", (Candidate("x"),)))

	model = FakeModel([0.1])
	model.tokenizer = object()
	reranker = SentenceTransformerCrossEncoderReranker(model=model, mps_available=False)
	with pytest.raises(RerankerError, match="Cross-encoder tokenization failed"):
		reranker.rerank(RerankerRequest("query", (Candidate("x"),)))


def test_telemetry_json_serialization_and_request_immutability() -> None:
	model = FakeModel([0.2])
	reranker = SentenceTransformerCrossEncoderReranker(RerankerConfig(top_k=1), model=model, mps_available=False)
	response = reranker.rerank(RerankerRequest("question", (Candidate("x"),), strategy="recursive"))
	encoded = _response_to_json(response)
	assert encoded["strategy"] == "recursive"
	assert encoded["telemetry"]["requested_candidate_count"] == 1
	assert encoded["telemetry"]["scored_count"] == 1
	assert encoded["telemetry"]["model_identity"]["execution_mode"] in {"experimental", "pinned"}
	json.dumps(encoded)
	with pytest.raises((FrozenInstanceError, AttributeError)):
		response.query = "changed"  # type: ignore[misc]


def test_cli_argument_validation() -> None:
	parser = _build_parser()
	args = parser.parse_args(["--query", "dog rules", "--semantic-candidates", "12", "--lexical-candidates", "10", "--candidate-limit", "20", "--json"])
	assert args.semantic_candidates == 12
	assert args.candidate_limit == 20
	assert args.truncation_policy == "strict"
	with pytest.raises(SystemExit):
		parser.parse_args([])


def test_malformed_request_and_model_interfaces() -> None:
	with pytest.raises(TypeError, match="sequence"):
		RerankerRequest("query", b"bytes")
	with pytest.raises(ValueError, match="strategy"):
		RerankerRequest("query", (), strategy=123)  # type: ignore[arg-type]

	class NoTokenizerModel:
		pass
	with pytest.raises(RerankerError, match="does not expose a tokenizer"):
		SentenceTransformerCrossEncoderReranker(model=NoTokenizerModel(), mps_available=False)

	class NoIdsTokenizer:
		model_max_length = 512
		def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
			return {}
		def decode(self, *args: Any, **kwargs: Any) -> str:
			return ""
		def num_special_tokens_to_add(self, pair: bool = False) -> int:
			return 0
	model = FakeModel([0.1])
	model.tokenizer = NoIdsTokenizer()
	reranker = SentenceTransformerCrossEncoderReranker(model=model, mps_available=False)
	with pytest.raises(RerankerError, match="no input_ids"):
		reranker.rerank(RerankerRequest("query", (Candidate("x"),)))
