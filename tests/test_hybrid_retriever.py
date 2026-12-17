"""Offline unit tests for reusable hybrid retrieval orchestration."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from src.hybrid_retriever import (
	HybridConfig,
	HybridRetrievalError,
	HybridRetrievalRequest,
	HybridRetriever,
	_json_response,
)


@dataclass(frozen=True)
class SemanticResult:
	chunk_id: str
	document: str
	metadata: dict[str, Any]
	distance: float = 0.1
	cosine_similarity: float = 0.9


@dataclass(frozen=True)
class LexicalResult:
	chunk_id: str
	text: str
	metadata: dict[str, Any]
	bm25_score: float = 2.5
	matched_terms: tuple[str, ...] = ("dog",)
	rank: int = 1


def metadata(chunk_id: str, *, url: str | None = None) -> dict[str, str]:
	return {"document_id": "doc-" + chunk_id, "source_url": url or f"https://example.test/{chunk_id}", "content_hash": "hash-" + chunk_id, "title": chunk_id}


def semantic_result(chunk_id: str, *, text: str | None = None) -> SemanticResult:
	return SemanticResult(chunk_id, text or f"Passage {chunk_id}", metadata(chunk_id))


def lexical_result(chunk_id: str, *, text: str | None = None) -> LexicalResult:
	return LexicalResult(chunk_id, text or f"Passage {chunk_id}", metadata(chunk_id))


class FakeSemantic:
	strategy = "recursive"
	max_top_k = 50

	def __init__(self, results: tuple[Any, ...] = (), error: Exception | None = None) -> None:
		self.results, self.error, self.calls = results, error, []

	def retrieve(self, request: Any) -> Any:
		self.calls.append(request)
		if self.error:
			raise self.error
		return SimpleNamespace(strategy=self.strategy, results=self.results, telemetry=SimpleNamespace(total_ms=2.0))


class FakeLexical:
	strategy = "recursive"
	max_top_k = 50

	def __init__(self, results: tuple[Any, ...] = (), error: Exception | None = None, candidates: int | None = None) -> None:
		self.results, self.error, self.calls, self.candidates = results, error, [], candidates

	def retrieve(self, query: str, *, top_k: int, where: Any = None) -> Any:
		self.calls.append((query, top_k, where))
		if self.error:
			raise self.error
		return SimpleNamespace(strategy=self.strategy, results=self.results, telemetry=SimpleNamespace(total_ms=3.0, candidate_count=self.candidates if self.candidates is not None else len(self.results)))


def service(semantic: tuple[Any, ...] = (), lexical: tuple[Any, ...] = (), **kwargs: Any) -> tuple[HybridRetriever, FakeSemantic, FakeLexical]:
	s = FakeSemantic(semantic)
	l = FakeLexical(lexical)
	return HybridRetriever(s, l, **kwargs), s, l


def test_rrf_deduplicates_channels_preserves_scores_and_reports_telemetry() -> None:
	retriever, sem, lex = service(
		(semantic_result("shared"), semantic_result("semantic")),
		(lexical_result("shared"), lexical_result("lexical")),
	)
	response = retriever.retrieve(HybridRetrievalRequest("dog rules", top_k=4))
	assert [result.chunk_id for result in response.results] == ["shared", "lexical", "semantic"]
	assert response.results[0].semantic_rank == response.results[0].lexical_rank == 1
	assert response.results[0].cosine_similarity == 0.9
	assert response.results[0].bm25_score == 2.5
	assert response.telemetry.unique_candidate_count == 3
	assert response.telemetry.overlap_count == 1
	assert response.telemetry.semantic_candidate_count == 2
	assert response.telemetry.lexical_candidate_count == 2
	assert response.telemetry.semantic_requested_candidates == 10
	assert response.telemetry.lexical_requested_candidates == 10
	assert response.telemetry.returned_count == 3
	assert sem.calls[0].top_k == lex.calls[0][1] == 10


def test_fusion_ties_break_by_best_rank_then_chunk_id() -> None:
	retriever, _, _ = service(
		(semantic_result("z"), semantic_result("b"), semantic_result("a")),
		config=HybridConfig(semantic_candidates=10, lexical_candidates=10, semantic_weight=1, lexical_weight=0),
	)
	assert [item.chunk_id for item in retriever.retrieve(HybridRetrievalRequest("query")).results] == ["z", "b", "a"]
	assert retriever.retrieve(HybridRetrievalRequest("query")).results[0].semantic_rank == 1


def test_custom_weights_and_candidate_budgets_are_applied() -> None:
	config = HybridConfig(semantic_candidates=2, lexical_candidates=3, semantic_weight=0.25, lexical_weight=2)
	retriever, sem, lex = service((semantic_result("s"),), (lexical_result("l"),), config=config)
	response = retriever.retrieve(HybridRetrievalRequest("query"))
	assert [item.chunk_id for item in response.results] == ["l", "s"]
	assert sem.calls[0].top_k == 2 and lex.calls[0][1] == 3


def test_zero_weight_channel_is_not_fused_but_remains_in_candidate_counts() -> None:
	config = HybridConfig(semantic_candidates=10, lexical_candidates=10, semantic_weight=1, lexical_weight=0)
	retriever, _, _ = service((semantic_result("s"),), (lexical_result("l"),), config=config)
	response = retriever.retrieve(HybridRetrievalRequest("query"))
	assert [result.chunk_id for result in response.results] == ["s"]
	assert response.telemetry.unique_candidate_count == 2
	assert response.telemetry.lexical_candidate_count == 1


@pytest.mark.parametrize("semantic,lexical", [((), (lexical_result("l"),)), ((semantic_result("s"),), ()), ((), ())])
def test_empty_channel_fallbacks(semantic: tuple[Any, ...], lexical: tuple[Any, ...]) -> None:
	retriever, _, _ = service(semantic, lexical)
	response = retriever.retrieve(HybridRetrievalRequest("query"))
	assert len(response.results) == len(semantic) + len(lexical)
	assert response.telemetry.unique_candidate_count == len(response.results)


def test_filter_is_validated_once_and_passed_to_both_retrievers() -> None:
	retriever, sem, lex = service()
	request = HybridRetrievalRequest("query", where={"$and": [{"strategy": "recursive"}, {"category": "safety"}]})
	retriever.retrieve(request)
	assert sem.calls[0].where["$and"][0]["strategy"] == "recursive"
	assert lex.calls[0][2] == {"$and": [{"strategy": "recursive"}, {"category": "safety"}]}


def test_cross_backend_provenance_mismatch_fails_closed() -> None:
	bad = LexicalResult("shared", "Passage shared", metadata("shared", url="https://bad.test"))
	retriever, _, _ = service((semantic_result("shared"),), (bad,))
	with pytest.raises(HybridRetrievalError, match="provenance disagree"):
		retriever.retrieve(HybridRetrievalRequest("query"))


def test_source_corpus_mismatch_and_unknown_ids_fail_closed() -> None:
	valid = {
		"chunk_id": "x", "text": "Passage x", "document_id": "doc-x",
		"source_url": "https://example.test/x", "content_hash": "hash-x",
	}
	retriever = HybridRetriever(FakeSemantic((semantic_result("x"),)), FakeLexical(), source_chunks={"x": valid})
	with pytest.raises(HybridRetrievalError, match="fails source content hash"):
		retriever.retrieve(HybridRetrievalRequest("query"))
	retriever = HybridRetriever(FakeSemantic((semantic_result("missing"),)), FakeLexical(), source_chunks={})
	with pytest.raises(HybridRetrievalError, match="unknown source chunk ID"):
		retriever.retrieve(HybridRetrievalRequest("query"))


def test_result_contract_rejects_missing_text_id_or_provenance() -> None:
	bad_id = SemanticResult("", "text", metadata("x"))
	retriever, _, _ = service((bad_id,), ())
	with pytest.raises(HybridRetrievalError, match="invalid chunk ID"):
		retriever.retrieve(HybridRetrievalRequest("query"))
	bad_metadata = SemanticResult("x", "text", {})
	retriever, _, _ = service((bad_metadata,), ())
	with pytest.raises(HybridRetrievalError, match="missing required source provenance"):
		retriever.retrieve(HybridRetrievalRequest("query"))
	bad_text = SimpleNamespace(chunk_id="x", document=None, metadata=metadata("x"))
	retriever, _, _ = service((bad_text,), ())
	with pytest.raises(HybridRetrievalError, match="valid passage text"):
		retriever.retrieve(HybridRetrievalRequest("query"))


@pytest.mark.parametrize("channel,results", [("semantic", (semantic_result("x"), semantic_result("x"))), ("lexical", (lexical_result("x"), lexical_result("x")))])
def test_duplicate_ids_within_backend_are_rejected(channel: str, results: tuple[Any, ...]) -> None:
	kwargs = {channel: results}
	retriever, _, _ = service(**kwargs)
	with pytest.raises(HybridRetrievalError, match="duplicate chunk ID"):
		retriever.retrieve(HybridRetrievalRequest("query"))


def test_strategy_mismatch_and_backend_exceptions_preserve_causes() -> None:
	retriever, _, lex = service((semantic_result("x"),), (lexical_result("y"),))
	lex.strategy = "fixed"
	with pytest.raises(HybridRetrievalError, match="incompatible strategies"):
		retriever.retrieve(HybridRetrievalRequest("query"))
	cause = RuntimeError("vector is unavailable")
	retriever, sem, _ = service()
	sem.error = cause
	with pytest.raises(HybridRetrievalError, match="Semantic retrieval failed") as captured:
		retriever.retrieve(HybridRetrievalRequest("query"))
	assert captured.value.__cause__ is cause
	cause = OSError("BM25 failure")
	retriever, _, lex = service()
	lex.error = cause
	with pytest.raises(HybridRetrievalError, match="Lexical retrieval failed") as captured:
		retriever.retrieve(HybridRetrievalRequest("query"))
	assert captured.value.__cause__ is cause


@pytest.mark.parametrize("config", [
	{"semantic_candidates": 0}, {"lexical_candidates": True}, {"rrf_k": 0},
	{"semantic_weight": -1}, {"lexical_weight": float("nan")},
	{"semantic_weight": 0, "lexical_weight": 0},
])
def test_invalid_config_is_rejected(config: dict[str, Any]) -> None:
	with pytest.raises(ValueError):
		HybridConfig(**config)


@pytest.mark.parametrize("query,top_k", [(" ", 1), ("question", 0), ("question", True)])
def test_invalid_requests_are_rejected(query: str, top_k: Any) -> None:
	with pytest.raises(ValueError):
		HybridRetrievalRequest(query, top_k)


def test_top_k_limit_and_retriever_candidate_limits_are_enforced() -> None:
	with pytest.raises(ValueError, match="semantic_candidates"):
		HybridRetriever(FakeSemantic(), FakeLexical(), config=HybridConfig(semantic_candidates=51))
	retriever, _, _ = service()
	with pytest.raises(ValueError, match="maximum"):
		retriever.retrieve(HybridRetrievalRequest("query", top_k=51))


def test_json_serialization_keeps_channel_scores_separate_and_response_immutable() -> None:
	retriever, _, _ = service((semantic_result("x"),), (lexical_result("x"),))
	response = retriever.retrieve(HybridRetrievalRequest("question"))
	encoded = _json_response(response)
	assert encoded["results"][0]["cosine_similarity"] == 0.9
	assert encoded["results"][0]["bm25_score"] == 2.5
	assert "score" not in encoded["results"][0]
	with pytest.raises((FrozenInstanceError, AttributeError)):
		response.query = "changed"  # type: ignore[misc]
	with pytest.raises(TypeError):
		response.results[0].metadata["title"] = "changed"  # type: ignore[index]


def test_cli_parse_helpers_reject_invalid_filters() -> None:
	from src.hybrid_retriever import _parse_where
	with pytest.raises(Exception):
		_parse_where('{"chunk_id":"not shared"}')
	with pytest.raises(Exception):
		_parse_where("[")
	with pytest.raises(Exception):
		_parse_where("[]")


@pytest.mark.parametrize("json_output", [True, False])
def test_cli_validates_active_collection_and_emits_requested_format(
	tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], json_output: bool
) -> None:
	import hashlib
	from types import SimpleNamespace

	from src import bm25_retriever, embeddings, hybrid_retriever, retriever, vector_store

	text = "Dogs must be leashed."
	digest = hashlib.sha256(text.encode()).hexdigest()
	chunk = {
		"chunk_id": "x", "text": text, "document_id": "doc-x", "source_url": "https://example.test/x",
		"content_hash": digest, "title": "Dogs", "chunking_strategy": "recursive",
	}
	metadata_value = {"document_id": "doc-x", "source_url": "https://example.test/x", "content_hash": digest, "title": "Dogs"}
	semantic_value = SemanticResult("x", text, metadata_value, 0.1, 0.9)
	lexical_value = LexicalResult("x", text, metadata_value, 1.5, ("dogs",), 1)
	artifacts = SimpleNamespace(chunks=(chunk,), vectors=SimpleNamespace(shape=(1, 3)), model_name="model", model_revision="revision")
	db_path = tmp_path / "db"
	db_path.mkdir()
	(db_path / "traveliq_active_collections.json").write_text("{}", encoding="utf-8")

	class Provider:
		def __init__(self, *args: Any, **kwargs: Any) -> None:
			self.args, self.kwargs = args, kwargs

	class Store:
		def __init__(self, *args: Any, **kwargs: Any) -> None:
			pass
		def collection_stats(self) -> dict[str, str]:
			return {"model_name": "model", "model_revision": "revision"}
		def validate_collection(self, artifacts: Any) -> dict[str, Any]:
			return {"passed": True, "errors": []}

	class Semantic:
		def __init__(self, *args: Any, **kwargs: Any) -> None:
			self.max_top_k = kwargs["max_top_k"]
		def retrieve(self, request: Any) -> Any:
			return SimpleNamespace(strategy="recursive", results=(semantic_value,), telemetry=SimpleNamespace(total_ms=1.0))

	class Lexical:
		def __init__(self, *args: Any, **kwargs: Any) -> None:
			self.max_top_k = kwargs["max_top_k"]
		def retrieve(self, query: str, *, top_k: int, where: Any = None) -> Any:
			return SimpleNamespace(strategy="recursive", results=(lexical_value,), telemetry=SimpleNamespace(total_ms=2.0, candidate_count=1))

	monkeypatch.setattr(vector_store, "load_index_artifacts", lambda strategy: artifacts)
	monkeypatch.setattr(vector_store, "ChromaVectorStore", Store)
	monkeypatch.setattr(embeddings, "SentenceTransformerEmbeddingProvider", Provider)
	monkeypatch.setattr(retriever, "SemanticRetriever", Semantic)
	monkeypatch.setattr(bm25_retriever, "BM25Retriever", Lexical)
	argv = ["--query", "Where are dogs allowed?", "--db-path", str(db_path)]
	if json_output:
		argv.append("--json")
	assert hybrid_retriever.main(argv) == 0
	output = capsys.readouterr().out
	if json_output:
		assert json.loads(output)["results"][0]["chunk_id"] == "x"
	else:
		assert "Query: Where are dogs allowed?" in output
		assert "https://example.test/x" in output


def test_cli_missing_active_registry_is_read_only_failure(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
	from types import SimpleNamespace
	from src import hybrid_retriever, vector_store

	monkeypatch.setattr(vector_store, "load_index_artifacts", lambda strategy: SimpleNamespace())
	assert hybrid_retriever.main(["--query", "question", "--db-path", str(tmp_path)]) == 1
	assert "refusing to create or index" in capsys.readouterr().err


@pytest.mark.parametrize("args", [[], ["--query", " "], ["--query", "q", "--top-k", "0"], ["--query", "q", "--semantic-candidates", "51"]])
def test_cli_invalid_arguments_are_rejected(args: list[str]) -> None:
	from src.hybrid_retriever import main
	with pytest.raises(SystemExit) as exc:
		main(args)
	assert exc.value.code == 2