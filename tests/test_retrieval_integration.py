"""Offline integration tests composing TravelIQ's production retrieval stages.

All models are deterministic fakes, and Chroma data is created under pytest's
isolated temporary directory. These tests never access model hubs or production
vector-index artifacts.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.bm25_retriever import BM25Retriever
from src.embeddings import EmbeddingIdentity, SentenceTransformerEmbeddingProvider
from src.hybrid_retriever import (
    HybridConfig,
    HybridRetrievalError,
    HybridRetrievalRequest,
    HybridRetriever,
)
from src.reranker import (
    RerankerConfig,
    RerankerError,
    RerankerRequest,
    SentenceTransformerCrossEncoderReranker,
)
from src.retriever import RetrievalError, RetrievalRequest, SemanticRetriever
from src.vector_store import ChromaVectorStore, IndexArtifacts, _expected_manifest_row

MODEL_NAME = "test/fake-embedding"
MODEL_REVISION = "fake-embedding-revision"


class WordTokenizer:
    model_max_length = 512

    def __init__(self) -> None:
        self.special_tokens = 2

    def __call__(
        self,
        first: str,
        second: str | None = None,
        *,
        add_special_tokens: bool = True,
        truncation: bool = False,
    ) -> dict[str, list[int]]:
        text = first if second is None else f"{first} {second}"
        count = len(text.split()) + (self.special_tokens if add_special_tokens else 0)
        return {"input_ids": list(range(count))}

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        return self.special_tokens if pair else 0

    def decode(self, ids: list[int], **_: Any) -> str:
        return " ".join("token" for _ in ids)


class FakeEmbeddingModel:
    tokenizer = WordTokenizer()
    max_seq_length = 512
    _commit_hash = MODEL_REVISION

    def get_embedding_dimension(self) -> int:
        return 3

    @staticmethod
    def _vector(text: str) -> list[float]:
        lowered = text.lower()
        if lowered.startswith("represent this sentence for searching relevant passages:"):
            # Keep the rare lexical-only probe semantically outside the top-10.
            if "rarekeyword" in lowered:
                return [0.0, 0.0, 1.0]
            if "bison" in lowered:
                return [0.0, 1.0, 0.0]
            if "wheelchair" in lowered or "accessible" in lowered:
                return [0.0, 0.0, 1.0]
            return [1.0, 0.0, 0.0]
        if "rarekeyword" in lowered:
            return [0.0, 1.0, 0.0]
        if "semantic filler" in lowered:
            return [0.0, 0.0, 1.0]
        if "bison" in lowered:
            return [0.0, 1.0, 0.0]
        if "wheelchair" in lowered or "accessible" in lowered:
            return [0.0, 0.0, 1.0]
        return [1.0, 0.0, 0.0]

    def encode(self, texts: list[str], **_: Any) -> np.ndarray:
        return np.asarray([self._vector(text) for text in texts], dtype=np.float32)


class FakeCrossEncoder:
    def __init__(self, *, max_seq_length: int = 512, tied_scores: bool = False) -> None:
        self.tokenizer = WordTokenizer()
        self.max_seq_length = max_seq_length
        self.tied_scores = tied_scores
        self._commit_hash = "fake-cross-encoder-revision"
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs: list[tuple[str, str]], **_: Any) -> np.ndarray:
        self.calls.append(pairs)
        if self.tied_scores:
            return np.zeros(len(pairs), dtype=np.float32)
        return np.asarray(
            [sum(token in passage.lower().split() for token in query.lower().split()) for query, passage in pairs],
            dtype=np.float32,
        )


@dataclass
class SemanticCapture:
    retriever: SemanticRetriever
    calls: list[RetrievalRequest]

    @property
    def strategy(self) -> str:
        return self.retriever.strategy

    @property
    def max_top_k(self) -> int:
        return self.retriever.max_top_k

    def retrieve(self, request: RetrievalRequest) -> Any:
        self.calls.append(request)
        response = self.retriever.retrieve(request)
        self.last_response = response
        return response


@dataclass
class LexicalCapture:
    retriever: BM25Retriever
    calls: list[tuple[str, int, Any]]

    @property
    def strategy(self) -> str:
        return self.retriever.strategy

    @property
    def max_top_k(self) -> int:
        return self.retriever.max_top_k

    def retrieve(self, query: str, *, top_k: int, where: Any = None) -> Any:
        self.calls.append((query, top_k, where))
        response = self.retriever.retrieve(query, top_k=top_k, where=where)
        self.last_response = response
        return response


def _chunk(chunk_id: str, text: str, document_id: str) -> dict[str, Any]:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "title": f"Title {chunk_id}",
        "source_url": f"https://example.test/{document_id}#{chunk_id}",
        "category": "pets" if document_id == "yellowstone-pets" else "planning",
        "retrieval_timestamp": "2026-01-01T00:00:00Z",
        "source_content_hash": f"source-{document_id}",
        "chunk_index": int(chunk_id.removeprefix("c")) if chunk_id.startswith("c") else 0,
        "chunking_strategy": "recursive",
        "section_path": ["Test", "Section"],
        "section_paths": [["Test", "Section"]],
        "text": text,
        "embedding_text": text,
        "content_hash": digest,
        "token_count": len(text.split()),
        "embedding_token_count": len(text.split()),
    }


def _corpus() -> tuple[dict[str, Any], ...]:
    rows = [
        _chunk("c0", "Dogs must be leashed in developed areas.", "yellowstone-pets"),
        _chunk("c1", "Pets are prohibited on most trails.", "yellowstone-pets"),
        _chunk("c2", "Service animals have separate access rules.", "yellowstone-accessibility"),
        _chunk("c3", "Give bison and other wildlife plenty of distance.", "yellowstone-safety"),
        _chunk("c4", "Old Faithful has wheelchair accessible routes.", "yellowstone-accessibility"),
        _chunk("c5", "Winter roads and services have seasonal closures.", "yellowstone-roads"),
        _chunk("c6", "Dogs should remain on a leash near facilities.", "yellowstone-pets"),
        _chunk("c7", "Leash requirements protect pets and wildlife.", "yellowstone-pets"),
        _chunk("c8", "Paris restaurants serve a variety of meals.", "outside-corpus"),
        _chunk("c9", "General campground planning information.", "yellowstone-campgrounds"),
        _chunk("c10", "rarekeyword document is lexically distinctive.", "rare-document"),
    ]
    rows.extend(
        _chunk(f"c{index}", f"semantic filler document {index}.", "filler-document")
        for index in range(11, 26)
    )
    rows.extend(
        _chunk(f"c{index}", f"rarekeyword lexical document {index}.", "rare-document")
        for index in range(26, 41)
    )
    return tuple(rows)


def _build_pipeline(tmp_path: Path, *, cross_model: FakeCrossEncoder | None = None) -> tuple[Any, ...]:
    chunks = _corpus()
    vectors = np.asarray([FakeEmbeddingModel._vector(row["embedding_text"]) for row in chunks], dtype=np.float32)
    manifest = tuple(_expected_manifest_row(index, row) for index, row in enumerate(chunks))
    artifacts = IndexArtifacts(
        strategy="recursive",
        chunks=chunks,
        manifest=manifest,
        vectors=vectors,
        model_name=MODEL_NAME,
        model_revision=MODEL_REVISION,
        embedding_artifact_fingerprint="fake-artifact-fingerprint",
        source_chunk_sha256="fake-source-sha256",
        vector_file_sha256="fake-vector-sha256",
        manifest_file_sha256="fake-manifest-sha256",
        embedding_report_sha256="fake-report-sha256",
        index_fingerprint="fake-index-fingerprint",
    )
    store = ChromaVectorStore(tmp_path / "temporary-chroma", strategy="recursive")
    store.index(artifacts)
    assert store.validate_collection(artifacts)["passed"]

    provider = SentenceTransformerEmbeddingProvider(
        MODEL_NAME,
        revision=MODEL_REVISION,
        device="cpu",
        model=FakeEmbeddingModel(),
    )
    identity = EmbeddingIdentity(MODEL_NAME, MODEL_REVISION, 3)
    semantic_impl = SemanticRetriever(
        provider, store, strategy="recursive", max_top_k=10, expected_identity=identity
    )
    semantic = SemanticCapture(semantic_impl, [])
    lexical_impl = BM25Retriever(chunks, strategy="recursive", tokenizer_strategy="stopwords", max_top_k=10)
    lexical = LexicalCapture(lexical_impl, [])
    hybrid = HybridRetriever(
        semantic,
        lexical,
        config=HybridConfig(semantic_candidates=10, lexical_candidates=10, rrf_k=60),
        source_chunks={row["chunk_id"]: row for row in chunks},
    )
    cross = cross_model or FakeCrossEncoder()
    reranker = SentenceTransformerCrossEncoderReranker(
        RerankerConfig(
            model_name="test/fake-cross-encoder",
            model_revision="fake-cross-encoder-revision",
            device="cpu",
            max_candidates=20,
            top_k=4,
            truncation_policy="strict",
        ),
        model=cross,
        mps_available=False,
    )
    return chunks, artifacts, store, provider, semantic, lexical, hybrid, reranker, cross


def test_end_to_end_request_propagation_filters_scores_and_evidence(tmp_path: Path) -> None:
    chunks, artifacts, store, provider, semantic, lexical, hybrid, reranker, _ = _build_pipeline(tmp_path)
    before_registry = store.registry_path.read_bytes()
    before_chunks = tuple((row["chunk_id"], row["content_hash"]) for row in chunks)
    request = HybridRetrievalRequest(
        "Dogs leash", top_k=4, where={"document_id": "yellowstone-pets"}
    )
    fused = hybrid.retrieve(request)
    reranked = reranker.rerank(
        RerankerRequest(request.query, fused.results, top_k=2, strategy="recursive")
    )

    assert semantic.calls[-1].query == lexical.calls[-1][0] == "Dogs leash"
    assert semantic.calls[-1].top_k == lexical.calls[-1][1] == 10
    assert semantic.calls[-1].where == lexical.calls[-1][2] == {"document_id": "yellowstone-pets"}
    assert fused.telemetry.unique_candidate_count == len(fused.results)
    assert fused.telemetry.overlap_count > 0
    assert fused.telemetry.unique_candidate_count < (
        fused.telemetry.semantic_candidate_count + len(lexical.last_response.results)
    )
    assert all(item.metadata["document_id"] == "yellowstone-pets" for item in fused.results)
    assert len(reranked.results) == 2
    for result in reranked.results:
        source = next(row for row in chunks if row["chunk_id"] == result.chunk_id)
        assert (result.text, result.metadata["source_url"], result.metadata["content_hash"]) == (
            source["text"], source["source_url"], source["content_hash"]
        )
        assert result.cross_encoder_score != result.rrf_score
        assert result.cosine_similarity is not None
        assert result.bm25_score is not None
        assert result.semantic_rank is not None and result.lexical_rank is not None

    # An out-of-channel lexical match survives fusion, so the complete unique
    # union is larger than the first ten semantic candidates.
    full_union = hybrid.retrieve(HybridRetrievalRequest("rarekeyword", top_k=20))
    assert full_union.telemetry.semantic_candidate_count == 10
    assert full_union.telemetry.lexical_candidate_count == 16
    assert full_union.telemetry.unique_candidate_count == 20
    assert len(full_union.results) == 20
    lexical_only_ids = {item.chunk_id for item in lexical.last_response.results} - {
        item.chunk_id for item in semantic.last_response.results
    }
    assert lexical_only_ids
    assert lexical_only_ids - {item.chunk_id for item in full_union.results[:10]}
    assert lexical_only_ids.issubset({item.chunk_id for item in full_union.results})
    limited = reranker.rerank(RerankerRequest("rarekeyword", full_union.results[:10], top_k=4))
    complete = reranker.rerank(RerankerRequest("rarekeyword", full_union.results, top_k=4))
    assert limited.telemetry.scored_count == 10
    assert complete.telemetry.scored_count == 20
    assert len(complete.results) == 4

    # No-match filters produce an empty union; reranking that union must not
    # initialize or invoke a model.
    empty = hybrid.retrieve(
        HybridRetrievalRequest("Dogs leash", where={"document_id": "not-in-corpus"})
    )
    unloaded = SentenceTransformerCrossEncoderReranker(
        RerankerConfig(model_name="test/unloaded", device="cpu"),
        model_loader=lambda *_args, **_kwargs: pytest.fail("empty candidates initialized a model"),
        mps_available=False,
    )
    assert empty.results == ()
    assert unloaded.rerank(RerankerRequest("Dogs leash", empty.results)).results == ()

    # A query with semantic matches but no lexical terms exercises the empty
    # lexical channel without dropping semantic evidence.
    semantic_only = hybrid.retrieve(HybridRetrievalRequest("zzzxqv987654", top_k=4))
    assert semantic_only.telemetry.lexical_candidate_count == 0
    assert semantic_only.telemetry.semantic_candidate_count > 0
    assert semantic_only.results
    assert store.registry_path.read_bytes() == before_registry
    assert tuple((row["chunk_id"], row["content_hash"]) for row in chunks) == before_chunks
    assert store.validate_collection(artifacts)["passed"]
    assert provider.identity == EmbeddingIdentity(MODEL_NAME, MODEL_REVISION, 3)


def test_invalid_requests_errors_and_both_empty_channels(tmp_path: Path) -> None:
    chunks, artifacts, store, provider, semantic, lexical, hybrid, _, _ = _build_pipeline(tmp_path)
    with pytest.raises(ValueError, match="query"):
        HybridRetrievalRequest(" ")
    with pytest.raises(ValueError, match="top_k"):
        HybridRetrievalRequest("valid", top_k=0)
    with pytest.raises(TypeError):
        hybrid.retrieve("not a request")  # type: ignore[arg-type]

    no_candidates = hybrid.retrieve(
        HybridRetrievalRequest("dogs", where={"document_id": "absent"})
    )
    assert no_candidates.results == ()
    assert no_candidates.telemetry.semantic_candidate_count == 0
    assert no_candidates.telemetry.lexical_candidate_count == 0

    class BrokenStore:
        def similarity_search(self, *_args: Any, **_kwargs: Any) -> Any:
            raise OSError("isolated fake store failure")

    broken_semantic = SemanticRetriever(
        provider, BrokenStore(), strategy="recursive", max_top_k=10,
        expected_identity=EmbeddingIdentity(MODEL_NAME, MODEL_REVISION, 3),
    )
    broken_hybrid = HybridRetriever(
        broken_semantic, BM25Retriever(chunks, strategy="recursive", max_top_k=10),
        config=HybridConfig(semantic_candidates=10, lexical_candidates=10),
    )
    with pytest.raises(HybridRetrievalError, match="Semantic retrieval failed") as caught:
        broken_hybrid.retrieve(HybridRetrievalRequest("dogs"))
    assert isinstance(caught.value.__cause__, RetrievalError)
    assert isinstance(caught.value.__cause__.__cause__, OSError)
    assert semantic.calls and lexical.calls
    assert store.validate_collection(artifacts)["passed"]


def test_reranker_duplicate_ties_token_policies_and_model_reuse() -> None:
    embedding_loads = 0

    def embedding_loader(*_args: Any, **_kwargs: Any) -> FakeEmbeddingModel:
        nonlocal embedding_loads
        embedding_loads += 1
        return FakeEmbeddingModel()

    embedding_provider = SentenceTransformerEmbeddingProvider(
        MODEL_NAME,
        revision=MODEL_REVISION,
        device="cpu",
        model_loader=embedding_loader,
    )
    assert embedding_provider.identity == EmbeddingIdentity(MODEL_NAME, MODEL_REVISION, 3)
    embedding_provider.embed_query("dogs leash")
    embedding_provider.embed_query("bison distance")
    assert embedding_loads == 1

    tied = FakeCrossEncoder(tied_scores=True)
    loads = 0

    def loader(*_args: Any, **_kwargs: Any) -> FakeCrossEncoder:
        nonlocal loads
        loads += 1
        return tied

    reranker = SentenceTransformerCrossEncoderReranker(
        RerankerConfig(model_name="test/tied", model_revision="fake-revision", device="cpu", top_k=2),
        model_loader=loader,
        mps_available=False,
    )
    candidates = (
        type("Candidate", (), {"chunk_id": "a", "text": "dog leash", "metadata": {"source_url": "a"}, "rrf_score": 0.5, "best_rank": 1})(),
        type("Candidate", (), {"chunk_id": "b", "text": "dog trail", "metadata": {"source_url": "b"}, "rrf_score": 0.4, "best_rank": 2})(),
        type("Candidate", (), {"chunk_id": "c", "text": "pet rules", "metadata": {"source_url": "c"}, "rrf_score": 0.3, "best_rank": 3})(),
    )
    response = reranker.rerank(RerankerRequest("dog", candidates, top_k=2))
    repeated = reranker.rerank(RerankerRequest("dog", candidates, top_k=2))
    assert [item.chunk_id for item in response.results] == ["a", "b"]
    assert [item.chunk_id for item in repeated.results] == ["a", "b"]
    assert loads == 1
    assert response.telemetry.scored_count == 3
    assert response.telemetry.returned_count == 2
    assert response.telemetry.model_identity.pinned

    with pytest.raises(RerankerError, match="duplicate"):
        reranker.rerank(RerankerRequest("dog", (candidates[0], candidates[0])))

    long_candidate = type(
        "Candidate", (), {"chunk_id": "long", "text": "word " * 20, "metadata": {}, "rrf_score": 0.1, "best_rank": 1}
    )()
    short_limit_model = FakeCrossEncoder(max_seq_length=8)
    strict = SentenceTransformerCrossEncoderReranker(
        RerankerConfig(model_name="test/strict", device="cpu", max_pair_tokens=8),
        model=short_limit_model,
        mps_available=False,
    )
    with pytest.raises(RerankerError, match="exceeding limit"):
        strict.rerank(RerankerRequest("dog", (long_candidate,)))

    passage_only = SentenceTransformerCrossEncoderReranker(
        RerankerConfig(
            model_name="test/truncate", device="cpu", max_pair_tokens=8,
            truncation_policy="passage-only",
        ),
        model=FakeCrossEncoder(max_seq_length=8),
        mps_available=False,
    )
    truncated = passage_only.rerank(RerankerRequest("dog", (long_candidate,)))
    assert truncated.telemetry.truncated_pair_count == 1
    assert truncated.results[0].text == long_candidate.text
    with pytest.raises(RerankerError, match="questions are never truncated"):
        passage_only.rerank(RerankerRequest("question " * 8, (long_candidate,)))

    broken = SentenceTransformerCrossEncoderReranker(
        RerankerConfig(model_name="test/broken", device="cpu"),
        model_loader=lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("model init failure")),
        mps_available=False,
    )
    with pytest.raises(RerankerError, match="Unable to initialize") as caught:
        broken.rerank(RerankerRequest("dog", (candidates[0],)))
    assert isinstance(caught.value.__cause__, RuntimeError)
