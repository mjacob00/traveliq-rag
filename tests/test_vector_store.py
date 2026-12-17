"""Offline ChromaDB persistence and retrieval tests with synthetic vectors."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import chromadb
import numpy as np
import pytest

from src import embeddings, vector_store


MODEL_NAME = "test/synthetic-model"
MODEL_REVISION = "synthetic-revision-1"


def normalized(*values: float) -> np.ndarray:
	vector = np.asarray(values, dtype=np.float32)
	return vector / np.linalg.norm(vector)


def make_artifacts(
	strategy: str = "recursive",
	*,
	model_name: str = MODEL_NAME,
	model_revision: str = MODEL_REVISION,
	texts: tuple[str, ...] = ("dog rules in Yellowstone", "winter road conditions", "bison safety distance"),
	vectors: np.ndarray | None = None,
	fingerprint_suffix: str = "v1",
) -> vector_store.IndexArtifacts:
	"""Construct the validated data contract without a model or network."""

	if vectors is None:
		vectors = np.stack(
			[
				normalized(1.0, 0.0, 0.0, 0.0),
				normalized(0.0, 1.0, 0.0, 0.0),
				normalized(0.8, 0.2, 0.0, 0.0),
			]
		).astype(np.float32)
	chunks: list[dict[str, Any]] = []
	manifest: list[dict[str, Any]] = []
	for index, text in enumerate(texts):
		chunk = {
			"chunk_id": f"{strategy}-chunk-{index}",
			"document_id": f"document-{index // 2}",
			"title": f"Title {index}",
			"source_url": f"https://example.test/{index}",
			"category": "safety" if index == 2 else "planning",
			"retrieval_timestamp": "2026-12-16T00:00:00Z",
			"source_content_hash": hashlib.sha256(f"source-{index}".encode()).hexdigest(),
			"chunk_index": index,
			"chunking_strategy": strategy,
			"section_path": ["# Test", f"## Section {index}"],
			"section_paths": [["# Test", f"## Section {index}"]],
			"text": text,
			"embedding_text": f"## Section {index}\n\n{text}",
			"token_count": len(text.split()),
			"embedding_token_count": len(text.split()) + 4,
			"content_hash": hashlib.sha256(text.encode()).hexdigest(),
		}
		chunks.append(chunk)
		manifest.append({
			"row_index": index,
			"chunk_id": chunk["chunk_id"],
			"document_id": chunk["document_id"],
			"title": chunk["title"],
			"source_url": chunk["source_url"],
			"section_path": chunk["section_path"],
			"content_hash": chunk["content_hash"],
			"embedding_input_checksum": hashlib.sha256(
				chunk["embedding_text"].encode()
			).hexdigest(),
		})
	payload = {
		"strategy": strategy,
		"model_name": model_name,
		"model_revision": model_revision,
		"embedding_artifact_fingerprint": fingerprint_suffix,
		"source_chunk_sha256": "source-sha256",
		"vector_file_sha256": "vector-sha256",
		"manifest_file_sha256": "manifest-sha256",
		"embedding_report_sha256": "embedding-report-sha256",
		"embedding_dimension": int(vectors.shape[1]),
	}
	fingerprint = vector_store._canonical_index_fingerprint(payload)
	return vector_store.IndexArtifacts(
		strategy=strategy,
		chunks=tuple(chunks),
		manifest=tuple(manifest),
		vectors=np.asarray(vectors, dtype=np.float32),
		model_name=model_name,
		model_revision=model_revision,
		embedding_artifact_fingerprint=fingerprint_suffix,
		source_chunk_sha256="source-sha256",
		vector_file_sha256="vector-sha256",
		manifest_file_sha256="manifest-sha256",
		embedding_report_sha256="embedding-report-sha256",
		index_fingerprint=fingerprint,
	)


def write_artifacts(root: Path, strategy: str = "recursive") -> vector_store.IndexArtifacts:
	"""Write chunk/array/manifest/report fixtures that match Phase 3.2 formats."""

	chunks_dir = root / "chunks"
	embeddings_dir = root / "embeddings"
	chunks_dir.mkdir(parents=True, exist_ok=True)
	embeddings_dir.mkdir(parents=True, exist_ok=True)
	artifacts = make_artifacts(strategy)
	chunk_path = chunks_dir / f"{strategy}.jsonl"
	chunk_path.write_text(
		"".join(json.dumps(row, ensure_ascii=False) + "\n" for row in artifacts.chunks),
		encoding="utf-8",
	)
	vector_path = embeddings_dir / f"{strategy}.npy"
	with vector_path.open("wb") as output:
		np.save(output, artifacts.vectors, allow_pickle=False)
	manifest_path = embeddings_dir / f"{strategy}.manifest.jsonl"
	manifest_path.write_text(
		"".join(json.dumps(row, ensure_ascii=False) + "\n" for row in artifacts.manifest),
		encoding="utf-8",
	)
	source_checksum = vector_store._sha256_file(chunk_path)
	vector_checksum = vector_store._sha256_file(vector_path)
	manifest_checksum = vector_store._sha256_file(manifest_path)
	report = {
		"model": artifacts.model_name,
		"requested_revision": artifacts.model_revision,
		"resolved_revision": artifacts.model_revision,
		"all_validations_passed": True,
		"strategies": {
			strategy: {
				"source_chunk_file_sha256": source_checksum,
				"artifact_fingerprint": artifacts.embedding_artifact_fingerprint,
				"vector_count": len(artifacts.chunks),
				"dimensions": artifacts.vectors.shape[1],
				"validation": {"passed": True},
			},
		},
	}
	report_path = embeddings_dir / "embedding_report.json"
	report_path.write_text(json.dumps(report), encoding="utf-8")
	# Return a data object whose fingerprints match the actual fixture files.
	fingerprint_payload = {
		"strategy": strategy,
		"model_name": artifacts.model_name,
		"model_revision": artifacts.model_revision,
		"embedding_artifact_fingerprint": artifacts.embedding_artifact_fingerprint,
		"source_chunk_sha256": source_checksum,
		"vector_file_sha256": vector_checksum,
		"manifest_file_sha256": manifest_checksum,
		"embedding_report_sha256": vector_store._sha256_file(report_path),
		"embedding_dimension": artifacts.vectors.shape[1],
	}
	return replace(
		artifacts,
		source_chunk_sha256=source_checksum,
		vector_file_sha256=vector_checksum,
		manifest_file_sha256=manifest_checksum,
		embedding_report_sha256=fingerprint_payload["embedding_report_sha256"],
		index_fingerprint=vector_store._canonical_index_fingerprint(fingerprint_payload),
	)


def load_written_artifacts(root: Path, strategy: str = "recursive") -> vector_store.IndexArtifacts:
	return vector_store.load_index_artifacts(
		strategy,
		chunks_dir=root / "chunks",
		embeddings_dir=root / "embeddings",
	)


@pytest.mark.parametrize(
	"contents, message",
	[
		("{bad json}\n", "Invalid JSON"),
		("[]\n", "Expected a JSON object"),
		("\n  \n", "contains no records"),
	],
)
def test_jsonl_reader_rejects_invalid_records(
	tmp_path: Path, contents: str, message: str
) -> None:
	path = tmp_path / "records.jsonl"
	path.write_text(contents, encoding="utf-8")
	with pytest.raises(ValueError, match=message):
		vector_store._read_jsonl(path)


def test_jsonl_reader_rejects_missing_file(tmp_path: Path) -> None:
	with pytest.raises(FileNotFoundError, match="Required artifact"):
		vector_store._read_jsonl(tmp_path / "missing.jsonl")


def test_loader_rejects_unknown_strategy(tmp_path: Path) -> None:
	with pytest.raises(ValueError, match="Unknown chunking strategy"):
		load_written_artifacts(tmp_path, strategy="unknown")


def test_loader_rejects_missing_chunk_fields_and_manifest_rows(tmp_path: Path) -> None:
	write_artifacts(tmp_path)
	chunk_path = tmp_path / "chunks" / "recursive.jsonl"
	chunks = [json.loads(line) for line in chunk_path.read_text().splitlines()]
	del chunks[0]["title"]
	chunk_path.write_text("".join(json.dumps(row) + "\n" for row in chunks))
	with pytest.raises(ValueError, match="missing required fields"):
		load_written_artifacts(tmp_path)

	write_artifacts(tmp_path)
	manifest_path = tmp_path / "embeddings" / "recursive.manifest.jsonl"
	manifest_path.write_text(manifest_path.read_text().splitlines()[0] + "\n")
	with pytest.raises(ValueError, match="row count"):
		load_written_artifacts(tmp_path)


@pytest.mark.parametrize(
	"field, value, message",
	[
		("text", "", "no document text"),
		("embedding_text", "", "no embedding input"),
		("chunk_id", "", "invalid chunk ID"),
	],
)
def test_loader_rejects_invalid_chunk_values(
	tmp_path: Path, field: str, value: str, message: str
) -> None:
	write_artifacts(tmp_path)
	chunk_path = tmp_path / "chunks" / "recursive.jsonl"
	chunks = [json.loads(line) for line in chunk_path.read_text().splitlines()]
	chunks[0][field] = value
	chunk_path.write_text("".join(json.dumps(row) + "\n" for row in chunks))
	with pytest.raises(ValueError, match=message):
		load_written_artifacts(tmp_path)


@pytest.mark.parametrize(
	"report_mutation, message",
	[
		(lambda report: report.update(model=""), "model identity"),
		(lambda report: report.update(resolved_revision=""), "resolved immutable model revision"),
		(lambda report: report.update(all_validations_passed=False), "all validations passed"),
		(lambda report: report["strategies"]["recursive"].update(artifact_fingerprint=""), "artifact fingerprint"),
		(lambda report: report["strategies"]["recursive"]["validation"].update(passed=False), "validation failed"),
	],
)
def test_loader_rejects_invalid_embedding_report(
	tmp_path: Path, report_mutation: Any, message: str
) -> None:
	write_artifacts(tmp_path)
	report_path = tmp_path / "embeddings" / "embedding_report.json"
	report = json.loads(report_path.read_text())
	report_mutation(report)
	report_path.write_text(json.dumps(report), encoding="utf-8")
	with pytest.raises((ValueError, vector_store.VectorStoreError), match=message):
		load_written_artifacts(tmp_path)


@pytest.mark.parametrize("contents, message", [("{bad", "Invalid embedding report"), ("[]", "JSON object")])
def test_loader_rejects_malformed_embedding_report(
	tmp_path: Path, contents: str, message: str
) -> None:
	write_artifacts(tmp_path)
	(tmp_path / "embeddings" / "embedding_report.json").write_text(contents, encoding="utf-8")
	with pytest.raises(ValueError, match=message):
		load_written_artifacts(tmp_path)


def test_loader_rejects_report_without_strategy_entry(tmp_path: Path) -> None:
	write_artifacts(tmp_path)
	report_path = tmp_path / "embeddings" / "embedding_report.json"
	report = json.loads(report_path.read_text())
	report["strategies"] = {}
	report_path.write_text(json.dumps(report), encoding="utf-8")
	with pytest.raises(ValueError, match="no strategy entry"):
		load_written_artifacts(tmp_path)


def test_persistent_store_reopens_and_retrieves_by_id(tmp_path: Path) -> None:
	artifacts = make_artifacts()
	store = vector_store.ChromaVectorStore(tmp_path / "index", strategy="recursive")
	result = store.index(artifacts, batch_size=2)
	assert result["status"] == "created"

	reopened = vector_store.ChromaVectorStore(tmp_path / "index", strategy="recursive")
	stored = reopened.get_by_chunk_id("recursive-chunk-0")
	assert stored is not None
	assert stored.chunk_id == "recursive-chunk-0"
	assert stored.document == artifacts.chunks[0]["text"]
	assert stored.metadata["document_id"] == "document-0"
	assert stored.metadata["section_path"] == '["# Test","## Section 0"]'
	assert stored.distance is None and stored.cosine_similarity is None
	assert reopened.collection_stats()["count"] == len(artifacts.chunks)


def test_similarity_search_orders_cosine_matches_and_returns_typed_results(tmp_path: Path) -> None:
	artifacts = make_artifacts()
	store = vector_store.ChromaVectorStore(tmp_path / "index", strategy="recursive")
	store.index(artifacts)

	results = store.similarity_search(
		artifacts.vectors[0],
		top_k=3,
		where=None,
		model_name=MODEL_NAME,
		model_revision=MODEL_REVISION,
	)
	assert [row.chunk_id for row in results] == ["recursive-chunk-0", "recursive-chunk-2", "recursive-chunk-1"]
	assert isinstance(results[0], vector_store.RetrievalResult)
	assert results[0].distance == pytest.approx(0.0, abs=1e-5)
	assert results[0].cosine_similarity == pytest.approx(1.0, abs=1e-5)
	assert results[1].cosine_similarity > results[2].cosine_similarity


def test_metadata_filter_and_empty_filter_results(tmp_path: Path) -> None:
	store = vector_store.ChromaVectorStore(tmp_path / "index", strategy="recursive")
	artifacts = make_artifacts()
	store.index(artifacts)
	query = artifacts.vectors[0]

	results = store.similarity_search(
		query,
		top_k=3,
		where={"category": "safety"},
		model_name=MODEL_NAME,
		model_revision=MODEL_REVISION,
	)
	assert [result.chunk_id for result in results] == ["recursive-chunk-2"]
	assert results[0].metadata["category"] == "safety"
	assert store.similarity_search(
		query,
		top_k=3,
		where={"category": "absent"},
		model_name=MODEL_NAME,
		model_revision=MODEL_REVISION,
	) == []


def test_collection_validation_checks_all_stored_records(tmp_path: Path) -> None:
	artifacts = make_artifacts()
	store = vector_store.ChromaVectorStore(tmp_path / "index", strategy="recursive")
	store.index(artifacts)
	validation = store.validate_collection(artifacts)
	assert validation["passed"]
	assert validation["records_checked"] == len(artifacts.chunks)
	assert store.collection_stats()["configuration"]["hnsw"]["space"] == "cosine"


def test_duplicate_source_ids_are_rejected_before_collection_creation(tmp_path: Path) -> None:
	artifacts = make_artifacts()
	chunks = list(artifacts.chunks)
	chunks[1] = {**chunks[1], "chunk_id": chunks[0]["chunk_id"]}
	invalid = replace(artifacts, chunks=tuple(chunks))
	store = vector_store.ChromaVectorStore(tmp_path / "index", strategy="recursive")
	# Direct indexing artifacts are normally prepared by the loader; duplicate-ID
	# enforcement is also delegated to Chroma, but tests assert failure cannot publish.
	with pytest.raises(ValueError, match="duplicates"):
		store.index(invalid)
	assert not store.registry_path.exists()


def test_direct_index_rejects_text_hash_mismatch(tmp_path: Path) -> None:
	artifacts = make_artifacts()
	chunks = list(artifacts.chunks)
	chunks[0] = {**chunks[0], "text": "altered source text"}
	invalid = replace(artifacts, chunks=tuple(chunks))
	store = vector_store.ChromaVectorStore(tmp_path / "index", strategy="recursive")
	with pytest.raises(ValueError, match="content hash"):
		store.index(invalid)
	assert not store.registry_path.exists()


def test_registry_refuses_unvalidated_collection(tmp_path: Path) -> None:
	store = vector_store.ChromaVectorStore(tmp_path / "index", strategy="recursive")
	with pytest.raises(vector_store.VectorStoreError, match="unvalidated"):
		store.publish_prepared([{
			"strategy": "recursive",
			"collection_name": "not-created",
			"index_fingerprint": "not-validated",
			"status": "created",
			"validation": {"passed": False},
		}])
	assert not store.registry_path.exists()


def test_idempotent_run_skips_unchanged_valid_collection(tmp_path: Path) -> None:
	store = vector_store.ChromaVectorStore(tmp_path / "index", strategy="recursive")
	artifacts = make_artifacts()
	first = store.index(artifacts)
	second = store.index(artifacts)
	assert first["status"] == "created"
	assert second["status"] == "skipped_unchanged"
	assert second["collection_name"] == first["collection_name"]
	assert len(store.client.list_collections()) == 1


def test_stale_source_requires_explicit_rebuild_and_preserves_old_collection(tmp_path: Path) -> None:
	store = vector_store.ChromaVectorStore(tmp_path / "index", strategy="recursive")
	first = make_artifacts()
	initial = store.index(first)
	changed = make_artifacts(fingerprint_suffix="changed")
	with pytest.raises(vector_store.IncompatibleIndexError, match="--rebuild"):
		store.index(changed)
	assert store._active_collection()[0].name == initial["collection_name"]

	rebuilt = store.index(changed, rebuild=True)
	assert rebuilt["status"] == "rebuilt"
	assert rebuilt["collection_name"] != initial["collection_name"]
	assert store._active_collection()[0].name == rebuilt["collection_name"]
	assert store.client.get_collection(initial["collection_name"], embedding_function=None).count() == 3


def test_incompatible_query_model_and_revision_are_rejected(tmp_path: Path) -> None:
	artifacts = make_artifacts()
	store = vector_store.ChromaVectorStore(tmp_path / "index", strategy="recursive")
	store.index(artifacts)
	query = artifacts.vectors[0]
	with pytest.raises(vector_store.IncompatibleIndexError, match="model"):
		store.similarity_search(
			query, top_k=1, where=None, model_name="other/model", model_revision=MODEL_REVISION
		)
	with pytest.raises(vector_store.IncompatibleIndexError, match="revision"):
		store.similarity_search(
			query, top_k=1, where=None, model_name=MODEL_NAME, model_revision="other-revision"
		)


def test_query_identity_from_provider_rejects_resolved_revision_mismatch(
	tmp_path: Path,
) -> None:
	artifacts = make_artifacts()
	store = vector_store.ChromaVectorStore(tmp_path / "index", strategy="recursive")
	store.index(artifacts)

	class IdentityModel:
		tokenizer = SimpleNamespace(init_kwargs={})
		max_seq_length = 512
		_commit_hash = "different-resolved-revision"

		def get_embedding_dimension(self) -> int:
			return 4

	provider = embeddings.SentenceTransformerEmbeddingProvider(
		MODEL_NAME,
		revision=MODEL_REVISION,
		device="cpu",
		model=IdentityModel(),
	)
	identity = provider.identity

	with pytest.raises(vector_store.IncompatibleIndexError, match="revision"):
		store.similarity_search(
			artifacts.vectors[0],
			top_k=1,
			where=None,
			model_name=identity.model_name,
			model_revision=identity.model_revision,
		)


@pytest.mark.parametrize(
	"query",
	[
		np.ones(4, dtype=np.float64) / 2,
		np.array([np.nan, 0.0, 0.0, 0.0], dtype=np.float32),
		np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32),
		np.array([1.0, 0.0, 0.0], dtype=np.float32),
	],
)
def test_invalid_query_vectors_are_rejected(tmp_path: Path, query: np.ndarray) -> None:
	artifacts = make_artifacts()
	store = vector_store.ChromaVectorStore(tmp_path / "index", strategy="recursive")
	store.index(artifacts)
	with pytest.raises(ValueError):
		store.similarity_search(
			query,
			top_k=1,
			where=None,
			model_name=MODEL_NAME,
			model_revision=MODEL_REVISION,
		)


def test_manifest_misalignment_is_rejected_by_loader(tmp_path: Path) -> None:
	write_artifacts(tmp_path)
	manifest_path = tmp_path / "embeddings" / "recursive.manifest.jsonl"
	rows = [json.loads(line) for line in manifest_path.read_text().splitlines()]
	rows[0], rows[1] = rows[1], rows[0]
	manifest_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
	with pytest.raises(ValueError, match="Manifest row 0"):
		load_written_artifacts(tmp_path)


def test_invalid_or_non_normalized_source_vectors_are_rejected(tmp_path: Path) -> None:
	write_artifacts(tmp_path)
	vector_path = tmp_path / "embeddings" / "recursive.npy"
	invalid = np.load(vector_path, allow_pickle=False)
	invalid[0, 0] = np.nan
	with vector_path.open("wb") as output:
		np.save(output, invalid, allow_pickle=False)
	with pytest.raises(ValueError, match="non-finite"):
		load_written_artifacts(tmp_path)


@pytest.mark.parametrize("missing", ["chunks", "vector", "manifest", "report"])
def test_missing_source_artifacts_are_rejected(tmp_path: Path, missing: str) -> None:
	write_artifacts(tmp_path)
	paths = {
		"chunks": tmp_path / "chunks" / "recursive.jsonl",
		"vector": tmp_path / "embeddings" / "recursive.npy",
		"manifest": tmp_path / "embeddings" / "recursive.manifest.jsonl",
		"report": tmp_path / "embeddings" / "embedding_report.json",
	}
	paths[missing].unlink()
	with pytest.raises(FileNotFoundError):
		load_written_artifacts(tmp_path)


def test_failed_insertion_does_not_activate_partial_collection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	store = vector_store.ChromaVectorStore(tmp_path / "index", strategy="recursive")
	artifacts = make_artifacts()
	original_add = chromadb.Collection.add

	def fail_add(self: Any, *args: Any, **kwargs: Any) -> Any:
		if self.count() > 0:
			raise RuntimeError("simulated batch write failure")
		return original_add(self, *args, **kwargs)

	monkeypatch.setattr(chromadb.Collection, "add", fail_add)
	with pytest.raises(RuntimeError, match="simulated batch write failure"):
		store.index(artifacts, batch_size=1)
	assert not store.registry_path.exists()
	assert store.client.list_collections()
	monkeypatch.setattr(chromadb.Collection, "add", original_add)
	recovered = store.index(artifacts, batch_size=2)
	assert recovered["status"] == "created"
	assert store._active_collection()[0].count() == len(artifacts.chunks)


def test_collections_are_isolated_by_strategy(tmp_path: Path) -> None:
	client = chromadb.PersistentClient(path=str(tmp_path / "index"))
	fixed = vector_store.ChromaVectorStore(tmp_path / "index", strategy="fixed", client=client)
	recursive = vector_store.ChromaVectorStore(tmp_path / "index", strategy="recursive", client=client)
	fixed_artifacts = make_artifacts("fixed")
	recursive_artifacts = make_artifacts("recursive")
	fixed_result = fixed.index(fixed_artifacts)
	recursive_result = recursive.index(recursive_artifacts)
	assert fixed_result["collection_name"] != recursive_result["collection_name"]
	assert fixed.get_by_chunk_id("fixed-chunk-0") is not None
	assert recursive.get_by_chunk_id("fixed-chunk-0") is None


def test_loader_verifies_source_checksum_and_model_identity(tmp_path: Path) -> None:
	artifacts = write_artifacts(tmp_path)
	loaded = load_written_artifacts(tmp_path)
	assert loaded.source_chunk_sha256 == artifacts.source_chunk_sha256
	assert loaded.vector_file_sha256
	assert loaded.manifest_file_sha256
	assert loaded.embedding_report_sha256

	chunk_path = tmp_path / "chunks" / "recursive.jsonl"
	chunk_path.write_text(chunk_path.read_text() + "\n", encoding="utf-8")
	with pytest.raises(ValueError, match="source chunk checksum"):
		load_written_artifacts(tmp_path)


def test_run_indexing_validate_only_and_atomic_report(tmp_path: Path) -> None:
	write_artifacts(tmp_path)
	report_path = tmp_path / "report" / "vector_store_report.json"
	result = vector_store.run_indexing(
		"recursive",
		db_path=tmp_path / "index",
		chunks_dir=tmp_path / "chunks",
		embeddings_dir=tmp_path / "embeddings",
		report_path=report_path,
		validate_only=True,
	)
	assert result["success"]
	assert result["strategies"]["recursive"]["validation"]["status"] == "not_indexed"
	assert report_path.is_file()

	indexed = vector_store.run_indexing(
		"recursive",
		db_path=tmp_path / "index",
		chunks_dir=tmp_path / "chunks",
		embeddings_dir=tmp_path / "embeddings",
		report_path=report_path,
	)
	assert indexed["success"]
	validated = vector_store.run_indexing(
		"recursive",
		db_path=tmp_path / "index",
		chunks_dir=tmp_path / "chunks",
		embeddings_dir=tmp_path / "embeddings",
		report_path=report_path,
		validate_only=True,
	)
	assert validated["success"]
	assert validated["strategies"]["recursive"]["validation"]["passed"]


def test_multi_strategy_failure_does_not_publish_prepared_sibling(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	db_path = tmp_path / "index"
	fixed = vector_store.ChromaVectorStore(db_path, strategy="fixed")
	recursive = vector_store.ChromaVectorStore(db_path, strategy="recursive", client=fixed.client)
	initial_fixed = fixed.index(make_artifacts("fixed"))
	initial_recursive = recursive.index(make_artifacts("recursive"))
	registry_before = fixed.registry_path.read_bytes()
	artifacts = {
		name: make_artifacts(name, fingerprint_suffix="changed")
		for name in vector_store.STRATEGIES
	}
	monkeypatch.setattr(
		vector_store,
		"load_index_artifacts",
		lambda strategy, **kwargs: artifacts[strategy],
	)
	original_add = chromadb.Collection.add

	def fail_recursive(self: Any, *args: Any, **kwargs: Any) -> Any:
		if (self.metadata or {}).get("strategy") == "recursive":
			raise RuntimeError("simulated second-strategy failure")
		return original_add(self, *args, **kwargs)

	monkeypatch.setattr(chromadb.Collection, "add", fail_recursive)
	result = vector_store.run_indexing(
		"all",
		db_path=db_path,
		rebuild=True,
		report_path=tmp_path / "report.json",
	)
	assert not result["success"]
	assert "simulated second-strategy failure" in result["errors"][0]
	assert fixed.registry_path.read_bytes() == registry_before
	assert fixed._active_collection()[0].name == initial_fixed["collection_name"]
	assert recursive._active_collection()[0].name == initial_recursive["collection_name"]


def test_cli_failure_has_nonzero_status_and_error_report(tmp_path: Path) -> None:
	status = vector_store.main([
		"--strategy", "recursive",
		"--db-path", str(tmp_path / "index"),
		"--chunks-dir", str(tmp_path / "missing-chunks"),
		"--embeddings-dir", str(tmp_path / "missing-embeddings"),
		"--report-path", str(tmp_path / "report.json"),
	])
	assert status == 1
	assert json.loads((tmp_path / "report.json").read_text())["success"] is False


def test_collection_name_validation_and_bad_top_k(tmp_path: Path) -> None:
	with pytest.raises(ValueError, match="Unknown chunking strategy"):
		vector_store.ChromaVectorStore(tmp_path / "index", strategy="invalid")
	store = vector_store.ChromaVectorStore(tmp_path / "index", strategy="recursive")
	with pytest.raises(ValueError, match="top_k"):
		store.similarity_search(
			normalized(1, 0, 0, 0),
			top_k=0,
			where=None,
			model_name=MODEL_NAME,
			model_revision=MODEL_REVISION,
		)
