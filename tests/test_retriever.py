"""Offline tests for provider-neutral semantic retrieval orchestration and CLI."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src import retriever
from src.embeddings import EmbeddingIdentity
from src.vector_store import IncompatibleIndexError, RetrievalResult


IDENTITY = EmbeddingIdentity("test/model", "immutable-test-revision", 3)


def make_result(chunk_id: str, *, similarity: float) -> RetrievalResult:
	return RetrievalResult(
		chunk_id=chunk_id,
		document=f"Passage {chunk_id}",
		metadata={
			"document_id": "yellowstone-safety",
			"title": "Safety",
			"source_url": "https://example.test/safety",
			"section_path": '["# Safety", "## Wildlife"]',
			"section_paths": '[["# Safety", "## Wildlife"]]',
		},
		distance=1.0 - similarity,
		cosine_similarity=similarity,
	)


class FakeProvider:
	def __init__(
		self,
		*,
		identity: Any = IDENTITY,
		vector: np.ndarray | None = None,
		error: Exception | None = None,
	) -> None:
		self._identity = identity
		self.vector = vector if vector is not None else np.array([1, 0, 0], dtype=np.float32)
		self.error = error
		self.queries: list[str] = []
		self.identity_reads = 0

	@property
	def identity(self) -> Any:
		self.identity_reads += 1
		if self.error is not None:
			raise self.error
		return self._identity

	@property
	def embedding_dimension(self) -> int:
		return IDENTITY.dimension

	def embed_documents(self, texts: Any) -> np.ndarray:
		raise NotImplementedError

	def embed_query(self, text: str) -> np.ndarray:
		self.queries.append(text)
		if self.error is not None:
			raise self.error
		return self.vector


class FakeStore:
	def __init__(
		self,
		*,
		results: list[RetrievalResult] | None = None,
		error: Exception | None = None,
	) -> None:
		self.results = results or []
		self.error = error
		self.calls: list[dict[str, Any]] = []

	def index(self, artifacts: Any, *, batch_size: int = 100, rebuild: bool = False) -> dict[str, Any]:
		raise NotImplementedError

	def similarity_search(
		self,
		query_embedding: np.ndarray,
		*,
		top_k: int,
		where: dict[str, Any] | None,
		model_name: str,
		model_revision: str,
	) -> list[RetrievalResult]:
		self.calls.append({
			"query_embedding": query_embedding,
			"top_k": top_k,
			"where": where,
			"model_name": model_name,
			"model_revision": model_revision,
		})
		if self.error is not None:
			raise self.error
		return self.results

	def get_by_chunk_id(self, chunk_id: str) -> RetrievalResult | None:
		raise NotImplementedError

	def collection_stats(self) -> dict[str, Any]:
		raise NotImplementedError

	def validate_collection(self, artifacts: Any = None) -> dict[str, Any]:
		raise NotImplementedError


def make_retriever(
	*,
	provider: FakeProvider | None = None,
	store: FakeStore | None = None,
	**kwargs: Any,
) -> tuple[retriever.SemanticRetriever, FakeProvider, FakeStore]:
	provider = provider or FakeProvider()
	store = store or FakeStore()
	return retriever.SemanticRetriever(provider, store, **kwargs), provider, store


def test_success_preserves_order_identity_and_source_provenance() -> None:
	first = make_result("first", similarity=0.91)
	second = make_result("second", similarity=0.72)
	service, provider, store = make_retriever(
		store=FakeStore(results=[first, second]), strategy="recursive"
	)

	response = service.retrieve(retriever.RetrievalRequest("  park safety?  ", top_k=2))

	assert response.query == "  park safety?  "
	assert response.strategy == "recursive"
	assert response.embedding_identity == IDENTITY
	assert response.results == (first, second)
	assert response.results[0].document == "Passage first"
	assert response.results[0].metadata["document_id"] == "yellowstone-safety"
	assert response.results[0].metadata["source_url"] == "https://example.test/safety"
	assert response.results[0].metadata["section_path"] == '["# Safety", "## Wildlife"]'
	assert response.results[0].cosine_similarity == 0.91
	assert provider.queries == ["  park safety?  "]
	assert store.calls[0]["model_name"] == IDENTITY.model_name
	assert store.calls[0]["model_revision"] == IDENTITY.model_revision


@pytest.mark.parametrize("query", ["", " ", "\t\n", None])
def test_request_rejects_empty_or_non_string_query(query: Any) -> None:
	with pytest.raises(ValueError, match="query"):
		retriever.RetrievalRequest(query)


@pytest.mark.parametrize("top_k", [0, -1, True, False, 1.0, "2", None])
def test_request_rejects_invalid_top_k(top_k: Any) -> None:
	with pytest.raises(ValueError, match="top_k"):
		retriever.RetrievalRequest("question", top_k=top_k)


def test_request_defaults_and_freezes_metadata_filter() -> None:
	request = retriever.RetrievalRequest("question", where={"category": "safety"})
	assert request.top_k == 5
	with pytest.raises(TypeError):
		request.where["category"] = "planning"  # type: ignore[index]
	with pytest.raises(FrozenInstanceError):
		request.query = "changed"  # type: ignore[misc]


def test_top_k_configured_limit_is_enforced() -> None:
	service, provider, store = make_retriever(max_top_k=2)
	with pytest.raises(ValueError, match="maximum 2"):
		service.retrieve(retriever.RetrievalRequest("question", top_k=3))
	assert provider.queries == []
	assert store.calls == []


@pytest.mark.parametrize("maximum", [0, -1, True, 1.5])
def test_constructor_rejects_invalid_top_k_limit(maximum: Any) -> None:
	with pytest.raises(ValueError, match="max_top_k"):
		make_retriever(max_top_k=maximum)


def test_metadata_filter_is_forwarded_without_mutating_request() -> None:
	request = retriever.RetrievalRequest(
		"question", where={"$and": [{"category": "safety"}, {"strategy": "recursive"}]}
	)
	service, _, store = make_retriever()

	service.retrieve(request)

	assert store.calls[0]["where"] == {
		"$and": [{"category": "safety"}, {"strategy": "recursive"}]
	}


def test_inconsistent_vector_dimension_fails_closed_before_search() -> None:
	provider = FakeProvider(vector=np.array([1, 0], dtype=np.float32))
	service, _, store = make_retriever(provider=provider)
	with pytest.raises(retriever.RetrievalError, match="dimension"):
		service.retrieve(retriever.RetrievalRequest("question"))
	assert store.calls == []


def test_missing_or_invalid_identity_fails_closed() -> None:
	provider = FakeProvider(identity=None)
	service, _, store = make_retriever(provider=provider)
	with pytest.raises(retriever.RetrievalError, match="EmbeddingIdentity"):
		service.retrieve(retriever.RetrievalRequest("question"))
	assert store.calls == []


def test_expected_identity_mismatch_fails_before_embedding_or_search() -> None:
	provider = FakeProvider()
	service, _, store = make_retriever(
		provider=provider,
		expected_identity=EmbeddingIdentity("test/model", "other-revision", 3),
	)
	with pytest.raises(retriever.RetrievalError, match="validated index identity"):
		service.retrieve(retriever.RetrievalRequest("question"))
	assert provider.queries == []
	assert store.calls == []


def test_store_rejects_incompatible_revision_and_cause_is_preserved() -> None:
	cause = IncompatibleIndexError("revision mismatch")
	service, _, _ = make_retriever(store=FakeStore(error=cause))

	with pytest.raises(retriever.RetrievalError, match="Vector-store search failed") as captured:
		service.retrieve(retriever.RetrievalRequest("question"))
	assert captured.value.__cause__ is cause


@pytest.mark.parametrize("where", [None, {"category": "not-present"}])
def test_empty_search_results_are_returned(where: dict[str, Any] | None) -> None:
	service, _, _ = make_retriever(store=FakeStore(results=[]))
	response = service.retrieve(retriever.RetrievalRequest("question", where=where))
	assert response.results == ()
	assert response.telemetry.returned_count == 0


def test_embedding_failure_is_wrapped_with_original_cause() -> None:
	cause = RuntimeError("embedding backend failed")
	service, _, store = make_retriever(provider=FakeProvider(error=cause))
	with pytest.raises(retriever.RetrievalError, match="query embedding") as captured:
		service.retrieve(retriever.RetrievalRequest("question"))
	assert captured.value.__cause__ is cause
	assert store.calls == []


def test_store_failure_is_wrapped_with_original_cause() -> None:
	cause = OSError("database unavailable")
	service, _, _ = make_retriever(store=FakeStore(error=cause))
	with pytest.raises(retriever.RetrievalError, match="Vector-store search failed") as captured:
		service.retrieve(retriever.RetrievalRequest("question"))
	assert captured.value.__cause__ is cause


def test_telemetry_uses_monotonic_clock_and_tracks_counts(monkeypatch: pytest.MonkeyPatch) -> None:
	clock = iter([10.0, 11.25, 11.75, 12.25, 12.5])
	monkeypatch.setattr(retriever.time, "perf_counter", lambda: next(clock))
	service, _, _ = make_retriever(store=FakeStore(results=[make_result("one", similarity=0.5)]))

	response = service.retrieve(retriever.RetrievalRequest("question", top_k=4))

	assert response.telemetry.embedding_ms == 1250.0
	assert response.telemetry.search_ms == 500.0
	assert response.telemetry.total_ms == 2500.0
	assert response.telemetry.requested_top_k == 4
	assert response.telemetry.returned_count == 1


def test_provider_and_store_instances_are_reused_across_requests() -> None:
	service, provider, store = make_retriever()
	service.retrieve(retriever.RetrievalRequest("first"))
	service.retrieve(retriever.RetrievalRequest("second"))
	assert provider.queries == ["first", "second"]
	assert len(store.calls) == 2
	assert provider.identity_reads == 2


def test_json_response_serializes_identity_telemetry_and_provenance() -> None:
	service, _, _ = make_retriever(store=FakeStore(results=[make_result("one", similarity=0.7)]))
	response = service.retrieve(retriever.RetrievalRequest("question"))
	serialized = retriever._response_to_json(response)
	decoded = json.loads(json.dumps(serialized))
	assert decoded["embedding_identity"] == {
		"model_name": "test/model",
		"model_revision": "immutable-test-revision",
		"dimension": 3,
	}
	assert decoded["results"][0]["metadata"]["source_url"] == "https://example.test/safety"
	assert decoded["telemetry"]["returned_count"] == 1


def test_cli_invalid_arguments_and_where_json() -> None:
	with pytest.raises(SystemExit) as missing_query:
		retriever.main([])
	assert missing_query.value.code == 2
	with pytest.raises(SystemExit) as invalid_top_k:
		retriever.main(["--query", "test", "--top-k", "0"])
	assert invalid_top_k.value.code == 2
	with pytest.raises(SystemExit) as invalid_filter:
		retriever.main(["--query", "test", "--where-json", "[]"])
	assert invalid_filter.value.code == 2


def test_cli_json_stdout_is_valid_and_diagnostics_go_to_stderr(
	monkeypatch: pytest.MonkeyPatch,
	tmp_path: Path,
	capsys: pytest.CaptureFixture[str],
) -> None:
	class Artifacts:
		model_name = IDENTITY.model_name
		model_revision = IDENTITY.model_revision
		vectors = np.zeros((1, IDENTITY.dimension), dtype=np.float32)

	class CliProvider(FakeProvider):
		def __init__(self, *args: Any, **kwargs: Any) -> None:
			super().__init__()

	class CliStore(FakeStore):
		def __init__(self, db_path: Path, *, strategy: str) -> None:
			super().__init__(results=[make_result("cli-result", similarity=0.8)])

		def collection_stats(self) -> dict[str, Any]:
			return {"model_name": IDENTITY.model_name, "model_revision": IDENTITY.model_revision}

		def validate_collection(self, artifacts: Any = None) -> dict[str, Any]:
			return {"passed": True, "errors": []}

	registry_path = tmp_path / "traveliq_active_collections.json"
	registry_path.write_text('{"collections": {"recursive": {"collection_name": "active"}}}')
	monkeypatch.setattr(retriever, "load_index_artifacts", lambda strategy: Artifacts())
	monkeypatch.setattr(retriever, "ChromaVectorStore", CliStore)
	monkeypatch.setattr(retriever, "SentenceTransformerEmbeddingProvider", CliProvider)
	monkeypatch.setattr(retriever, "DEFAULT_DB_PATH", tmp_path)

	status = retriever.main(["--query", "test", "--json"])
	captured = capsys.readouterr()

	assert status == 0
	assert json.loads(captured.out)["results"][0]["chunk_id"] == "cli-result"
	assert "Retrieval error" not in captured.out


def test_cli_missing_index_returns_nonzero_without_creating_registry(
	monkeypatch: pytest.MonkeyPatch,
	tmp_path: Path,
	capsys: pytest.CaptureFixture[str],
) -> None:
	class Artifacts:
		model_name = IDENTITY.model_name
		model_revision = IDENTITY.model_revision
		vectors = np.zeros((1, IDENTITY.dimension), dtype=np.float32)

	monkeypatch.setattr(retriever, "load_index_artifacts", lambda strategy: Artifacts())
	monkeypatch.setattr(retriever, "DEFAULT_DB_PATH", tmp_path)
	status = retriever.main(["--query", "test"])
	captured = capsys.readouterr()
	assert status == 1
	assert "No active vector-store registry" in captured.err
	assert not (tmp_path / "traveliq_active_collections.json").exists()
