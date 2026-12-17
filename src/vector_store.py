"""Persistent, versioned ChromaDB storage for precomputed TravelIQ embeddings.

This module never invokes an embedding function. It validates existing chunk,
manifest, report, and NumPy artifacts before writing immutable collections;
retrieval only resolves collections published in the active registry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import chromadb
import numpy as np

LOGGER = logging.getLogger(__name__)
STRATEGIES = ("fixed", "recursive", "section_aware", "section_aware_v2")
DEFAULT_DB_PATH = Path("data/vector_store/index")
DEFAULT_CHUNKS_DIR = Path("data/chunks")
DEFAULT_EMBEDDINGS_DIR = Path("data/embeddings")
DEFAULT_REPORT_PATH = Path("data/vector_store/vector_store_report.json")
SCHEMA_VERSION = "1"
HNSW_CONFIGURATION = {"hnsw": {"space": "cosine"}}


class VectorStoreError(RuntimeError):
	"""Base error for artifact validation, indexing, or retrieval failures."""


class IncompatibleIndexError(VectorStoreError):
	"""An active collection is stale or incompatible and requires explicit rebuild."""


@dataclass(frozen=True, slots=True)
class RetrievalResult:
	"""A retrieved chunk and its source metadata and cosine distance score."""

	chunk_id: str
	document: str
	metadata: dict[str, Any]
	distance: float | None
	cosine_similarity: float | None


@dataclass(frozen=True, slots=True)
class IndexArtifacts:
	"""Validated source data and provenance required to build one collection."""

	strategy: str
	chunks: tuple[dict[str, Any], ...]
	manifest: tuple[dict[str, Any], ...]
	vectors: np.ndarray
	model_name: str
	model_revision: str
	embedding_artifact_fingerprint: str
	source_chunk_sha256: str
	vector_file_sha256: str
	manifest_file_sha256: str
	embedding_report_sha256: str
	index_fingerprint: str


class VectorStore(Protocol):
	"""Provider-neutral contract for persistent vector indexes."""

	def index(
		self, artifacts: IndexArtifacts, *, batch_size: int = 100, rebuild: bool = False
	) -> dict[str, Any]: ...

	def similarity_search(
		self,
		query_embedding: np.ndarray,
		*,
		top_k: int,
		where: dict[str, Any] | None,
		model_name: str,
		model_revision: str,
	) -> list[RetrievalResult]: ...

	def get_by_chunk_id(self, chunk_id: str) -> RetrievalResult | None: ...

	def collection_stats(self) -> dict[str, Any]: ...

	def validate_collection(self, artifacts: IndexArtifacts | None = None) -> dict[str, Any]: ...


def _sha256_file(path: Path) -> str:
	"""Compute a streaming SHA-256 digest for an artifact file."""

	digest = hashlib.sha256()
	with path.open("rb") as source:
		for block in iter(lambda: source.read(1024 * 1024), b""):
			digest.update(block)
	return digest.hexdigest()


def _sha256_bytes(value: bytes) -> str:
	"""Compute SHA-256 over an in-memory canonical value."""

	return hashlib.sha256(value).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
	"""Read JSON object records from JSONL with line-specific diagnostics."""

	if not path.is_file():
		raise FileNotFoundError(f"Required artifact not found: {path}")
	rows: list[dict[str, Any]] = []
	for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
		if not line.strip():
			continue
		try:
			row = json.loads(line)
		except json.JSONDecodeError as exc:
			raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
		if not isinstance(row, dict):
			raise ValueError(f"Expected a JSON object at {path}:{line_number}")
		rows.append(row)
	if not rows:
		raise ValueError(f"JSONL artifact contains no records: {path}")
	return rows


def _embedding_checksum(text: str) -> str:
	"""Hash the exact UTF-8 embedding input, matching Phase 3.2 manifests."""

	return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _expected_manifest_row(index: int, chunk: Mapping[str, Any]) -> dict[str, Any]:
	"""Build the exact manifest schema emitted by ``src.embeddings``."""

	return {
		"row_index": index,
		"chunk_id": chunk["chunk_id"],
		"document_id": chunk["document_id"],
		"title": chunk["title"],
		"source_url": chunk["source_url"],
		"section_path": chunk["section_path"],
		"content_hash": chunk["content_hash"],
		"embedding_input_checksum": _embedding_checksum(chunk["embedding_text"]),
	}


def _canonical_index_fingerprint(payload: Mapping[str, Any]) -> str:
	"""Fingerprint every artifact and model identity that affects stored rows."""

	serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
	return _sha256_bytes(serialized.encode("utf-8"))


def load_index_artifacts(
	strategy: str,
	*,
	chunks_dir: Path | str = DEFAULT_CHUNKS_DIR,
	embeddings_dir: Path | str = DEFAULT_EMBEDDINGS_DIR,
	embedding_report_path: Path | str | None = None,
) -> IndexArtifacts:
	"""Load and validate all source artifacts for one named chunking strategy."""

	if strategy not in STRATEGIES:
		raise ValueError(f"Unknown chunking strategy: {strategy}")
	chunks_path = Path(chunks_dir) / f"{strategy}.jsonl"
	vectors_path = Path(embeddings_dir) / f"{strategy}.npy"
	manifest_path = Path(embeddings_dir) / f"{strategy}.manifest.jsonl"
	report_path = Path(embedding_report_path) if embedding_report_path else Path(embeddings_dir) / "embedding_report.json"
	for required in (chunks_path, vectors_path, manifest_path, report_path):
		if not required.is_file():
			raise FileNotFoundError(f"Required vector-store input is missing: {required}")

	chunks = _read_jsonl(chunks_path)
	manifest = _read_jsonl(manifest_path)
	try:
		report = json.loads(report_path.read_text(encoding="utf-8"))
	except json.JSONDecodeError as exc:
		raise ValueError(f"Invalid embedding report JSON: {report_path}") from exc
	if not isinstance(report, dict):
		raise ValueError("Embedding report must be a JSON object")
	strategy_report = report.get("strategies", {}).get(strategy)
	if not isinstance(strategy_report, dict):
		raise ValueError(f"Embedding report has no strategy entry for {strategy}")
	if not strategy_report.get("validation", {}).get("passed"):
		raise VectorStoreError(f"Embedding report validation failed for {strategy}")

	required_chunk_fields = ("chunk_id", "document_id", "title", "source_url", "text", "embedding_text", "content_hash")
	chunk_ids: list[str] = []
	for row_index, chunk in enumerate(chunks):
		missing = [field for field in required_chunk_fields if field not in chunk]
		if missing:
			raise ValueError(f"Chunk row {row_index} is missing required fields: {', '.join(missing)}")
		if not isinstance(chunk["text"], str) or not chunk["text"].strip():
			raise ValueError(f"Chunk row {row_index} has no document text")
		if hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest() != chunk["content_hash"]:
			raise ValueError(f"Chunk row {row_index} content hash does not match document text")
		if not isinstance(chunk["embedding_text"], str) or not chunk["embedding_text"].strip():
			raise ValueError(f"Chunk row {row_index} has no embedding input")
		chunk_id = chunk["chunk_id"]
		if not isinstance(chunk_id, str) or not chunk_id:
			raise ValueError(f"Chunk row {row_index} has an invalid chunk ID")
		chunk_ids.append(chunk_id)
	if len(chunk_ids) != len(set(chunk_ids)):
		raise ValueError("Source chunk IDs contain duplicates")
	if len(manifest) != len(chunks):
		raise ValueError("Manifest row count does not equal source chunk count")
	for row_index, (chunk, entry) in enumerate(zip(chunks, manifest, strict=True)):
		expected = _expected_manifest_row(row_index, chunk)
		if entry != expected:
			raise ValueError(f"Manifest row {row_index} is misaligned or has invalid provenance/checksum")

	vectors = np.load(vectors_path, allow_pickle=False)
	if not isinstance(vectors, np.ndarray) or vectors.ndim != 2:
		raise ValueError("Embedding array must be a two-dimensional NumPy array")
	dimension = int(strategy_report.get("dimensions", -1))
	if vectors.shape != (len(chunks), dimension):
		raise ValueError(
			f"Embedding shape {vectors.shape} does not match ({len(chunks)}, {dimension})"
		)
	if strategy_report.get("vector_count") != len(chunks):
		raise ValueError("Embedding report vector count does not match chunks")
	if vectors.dtype != np.float32:
		raise ValueError(f"Embedding array dtype must be float32; got {vectors.dtype}")
	if not np.isfinite(vectors).all():
		raise ValueError("Embedding array contains non-finite values")
	norms = np.linalg.norm(vectors, axis=1)
	if not np.allclose(norms, 1.0, atol=1e-5, rtol=0.0):
		raise ValueError("Embedding vectors are not L2-normalized")

	source_sha256 = _sha256_file(chunks_path)
	if strategy_report.get("source_chunk_file_sha256") != source_sha256:
		raise ValueError("Embedding report source chunk checksum does not match chunk JSONL")
	model_name = report.get("model")
	model_revision = report.get("resolved_revision")
	artifact_fingerprint = strategy_report.get("artifact_fingerprint")
	if not isinstance(model_name, str) or not model_name.strip():
		raise ValueError("Embedding report is missing model identity")
	if not isinstance(model_revision, str) or not model_revision.strip():
		raise ValueError("Embedding report is missing the resolved immutable model revision")
	if not isinstance(artifact_fingerprint, str) or not artifact_fingerprint.strip():
		raise ValueError("Embedding report is missing the embedding artifact fingerprint")
	if report.get("all_validations_passed") is not True:
		raise ValueError("Embedding report does not declare all validations passed")

	vector_sha256 = _sha256_file(vectors_path)
	manifest_sha256 = _sha256_file(manifest_path)
	report_sha256 = _sha256_file(report_path)
	fingerprint_payload = {
		"strategy": strategy,
		"model_name": model_name,
		"model_revision": model_revision,
		"embedding_artifact_fingerprint": artifact_fingerprint,
		"source_chunk_sha256": source_sha256,
		"vector_file_sha256": vector_sha256,
		"manifest_file_sha256": manifest_sha256,
		"embedding_report_sha256": report_sha256,
		"embedding_dimension": dimension,
	}
	index_fingerprint = _canonical_index_fingerprint(fingerprint_payload)
	return IndexArtifacts(
		strategy=strategy,
		chunks=tuple(chunks),
		manifest=tuple(manifest),
		vectors=vectors,
		model_name=model_name,
		model_revision=model_revision,
		embedding_artifact_fingerprint=artifact_fingerprint,
		source_chunk_sha256=source_sha256,
		vector_file_sha256=vector_sha256,
		manifest_file_sha256=manifest_sha256,
		embedding_report_sha256=report_sha256,
		index_fingerprint=index_fingerprint,
	)


def _metadata_for_chunk(chunk: Mapping[str, Any], manifest: Mapping[str, Any], strategy: str) -> dict[str, str | int | float | bool]:
	"""Convert existing chunk provenance into Chroma-supported scalar metadata."""

	metadata: dict[str, str | int | float | bool] = {
		"document_id": str(chunk["document_id"]),
		"title": str(chunk["title"]),
		"source_url": str(chunk["source_url"]),
		"strategy": strategy,
		"content_hash": str(chunk["content_hash"]),
		"embedding_input_checksum": str(manifest["embedding_input_checksum"]),
	}
	for field in ("category", "retrieval_timestamp", "source_content_hash"):
		if chunk.get(field) is not None:
			metadata[field] = str(chunk[field])
	for field in ("chunk_index", "token_count", "embedding_token_count"):
		value = chunk.get(field)
		if isinstance(value, (int, float)) and not isinstance(value, bool):
			metadata[field] = value
	for field in ("section_path", "section_paths"):
		if field in chunk:
			metadata[field] = json.dumps(chunk[field], ensure_ascii=False, separators=(",", ":"))
	return metadata


def _collection_metadata(artifacts: IndexArtifacts) -> dict[str, str | int]:
	"""Encode immutable collection identity and input artifact checksums."""

	return {
		"traveliq_schema_version": SCHEMA_VERSION,
		"strategy": artifacts.strategy,
		"model_name": artifacts.model_name,
		"model_revision": artifacts.model_revision,
		"embedding_dimension": int(artifacts.vectors.shape[1]),
		"embedding_artifact_fingerprint": artifacts.embedding_artifact_fingerprint,
		"source_chunk_sha256": artifacts.source_chunk_sha256,
		"vector_file_sha256": artifacts.vector_file_sha256,
		"manifest_file_sha256": artifacts.manifest_file_sha256,
		"embedding_report_sha256": artifacts.embedding_report_sha256,
		"index_fingerprint": artifacts.index_fingerprint,
		"expected_count": len(artifacts.chunks),
	}


class ChromaVectorStore:
	"""Persistent ChromaDB implementation with versioned active collections."""

	def __init__(
		self,
		db_path: Path | str = DEFAULT_DB_PATH,
		*,
		strategy: str = "recursive",
		client: Any | None = None,
	) -> None:
		if strategy not in STRATEGIES:
			raise ValueError(f"Unknown chunking strategy: {strategy}")
		self.db_path = Path(db_path)
		self.db_path.mkdir(parents=True, exist_ok=True)
		self.strategy = strategy
		self.client = client if client is not None else chromadb.PersistentClient(path=str(self.db_path))
		self.registry_path = self.db_path / "traveliq_active_collections.json"

	def _read_registry(self) -> dict[str, Any]:
		"""Read active collection pointers; absent registry means no indexes."""

		if not self.registry_path.exists():
			return {"schema_version": SCHEMA_VERSION, "collections": {}}
		try:
			registry = json.loads(self.registry_path.read_text(encoding="utf-8"))
		except (OSError, json.JSONDecodeError) as exc:
			raise VectorStoreError(f"Unable to read active collection registry: {exc}") from exc
		if not isinstance(registry, dict) or not isinstance(registry.get("collections"), dict):
			raise VectorStoreError("Active collection registry has an invalid structure")
		return registry

	def _write_registry(self, registry: dict[str, Any]) -> None:
		"""Publish active pointers atomically with a same-directory rename."""

		self.registry_path.parent.mkdir(parents=True, exist_ok=True)
		fd, temp_name = tempfile.mkstemp(prefix=".traveliq-registry-", dir=self.registry_path.parent)
		try:
			with os.fdopen(fd, "w", encoding="utf-8") as output:
				json.dump(registry, output, ensure_ascii=False, indent=2)
				output.write("\n")
				output.flush()
				os.fsync(output.fileno())
			os.replace(temp_name, self.registry_path)
		except OSError:
			Path(temp_name).unlink(missing_ok=True)
			raise

	def _active_collection(self, strategy: str | None = None) -> tuple[Any, dict[str, Any]]:
		"""Resolve one active collection pointer without falling back to demos."""

		selected = strategy or self.strategy
		entry = self._read_registry()["collections"].get(selected)
		if not isinstance(entry, dict) or not entry.get("collection_name"):
			raise VectorStoreError(f"No active production collection for strategy {selected}")
		try:
			collection = self.client.get_collection(
				name=entry["collection_name"], embedding_function=None
			)
		except Exception as exc:
			raise VectorStoreError(
				f"Active collection {entry['collection_name']} is unavailable"
			) from exc
		return collection, entry

	@staticmethod
	def _assert_model_compatible(
		collection_metadata: Mapping[str, Any], model_name: str, model_revision: str
	) -> None:
		"""Refuse query vectors from a different model or immutable revision."""

		if collection_metadata.get("model_name") != model_name:
			raise IncompatibleIndexError("Query embedding model does not match collection model")
		if collection_metadata.get("model_revision") != model_revision:
			raise IncompatibleIndexError("Query embedding revision does not match collection revision")

	def _validate_query_embedding(self, query_embedding: np.ndarray, dimension: int) -> np.ndarray:
		"""Validate an explicit normalized query vector before Chroma search."""

		query = np.asarray(query_embedding)
		if query.ndim != 1 or query.shape != (dimension,):
			raise ValueError(f"Query embedding must have shape ({dimension},)")
		if query.dtype != np.float32:
			raise ValueError(f"Query embedding dtype must be float32; got {query.dtype}")
		if not np.isfinite(query).all():
			raise ValueError("Query embedding contains non-finite values")
		if not np.isclose(np.linalg.norm(query), 1.0, atol=1e-5, rtol=0.0):
			raise ValueError("Query embedding must be L2-normalized")
		return query

	@staticmethod
	def _validate_index_artifacts(artifacts: IndexArtifacts) -> None:
		"""Validate index inputs even when callers bypass the JSONL loader."""

		if artifacts.strategy not in STRATEGIES:
			raise ValueError(f"Unknown chunking strategy: {artifacts.strategy}")
		if not artifacts.model_name.strip() or not artifacts.model_revision.strip():
			raise ValueError("Index model name and immutable revision are required")
		if not artifacts.embedding_artifact_fingerprint.strip():
			raise ValueError("Embedding artifact fingerprint is required")
		if not artifacts.chunks:
			raise ValueError("Cannot index an empty chunk collection")
		vectors = np.asarray(artifacts.vectors)
		if vectors.ndim != 2 or vectors.shape[0] != len(artifacts.chunks):
			raise ValueError("Vector count/shape does not match chunk records")
		if vectors.shape[1] < 1:
			raise ValueError("Embedding dimension must be greater than zero")
		if artifacts.model_name == "BAAI/bge-small-en-v1.5" and vectors.shape[1] != 384:
			raise ValueError("BAAI/bge-small-en-v1.5 vectors must have 384 dimensions")
		if vectors.dtype != np.float32:
			raise ValueError(f"Embedding vectors must be float32; got {vectors.dtype}")
		if not np.isfinite(vectors).all():
			raise ValueError("Embedding vectors contain non-finite values")
		if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5, rtol=0.0):
			raise ValueError("Embedding vectors must be L2-normalized")
		if len(artifacts.manifest) != len(artifacts.chunks):
			raise ValueError("Manifest row count does not equal chunk count")
		chunk_ids = [chunk.get("chunk_id") for chunk in artifacts.chunks]
		if any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in chunk_ids):
			raise ValueError("Chunk IDs must be non-empty strings")
		if len(chunk_ids) != len(set(chunk_ids)):
			raise ValueError("Source chunk IDs contain duplicates")
		for index, (chunk, manifest) in enumerate(zip(artifacts.chunks, artifacts.manifest, strict=True)):
			if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
				raise ValueError(f"Chunk row {index} has no document text")
			if hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest() != chunk.get("content_hash"):
				raise ValueError(f"Chunk row {index} content hash does not match document text")
			if not isinstance(chunk.get("embedding_text"), str) or not chunk["embedding_text"].strip():
				raise ValueError(f"Chunk row {index} has no embedding input")
			if manifest != _expected_manifest_row(index, chunk):
				raise ValueError(f"Manifest row {index} is misaligned or invalid")

	@staticmethod
	def _to_result(
		chunk_id: str,
		document: str | None,
		metadata: dict[str, Any] | None,
		distance: float | None,
	) -> RetrievalResult:
		"""Create the common retrieval DTO from Chroma results."""

		return RetrievalResult(
			chunk_id=chunk_id,
			document=document or "",
			metadata=metadata or {},
			distance=distance,
			cosine_similarity=1.0 - distance if distance is not None else None,
		)

	def similarity_search(
		self,
		query_embedding: np.ndarray,
		*,
		top_k: int = 5,
		where: dict[str, Any] | None = None,
		model_name: str,
		model_revision: str,
	) -> list[RetrievalResult]:
		"""Search the active collection with a caller-provided query vector."""

		if top_k < 1:
			raise ValueError("top_k must be greater than zero")
		collection, _ = self._active_collection()
		metadata = collection.metadata or {}
		self._assert_model_compatible(metadata, model_name, model_revision)
		dimension = int(metadata.get("embedding_dimension", 0))
		query = self._validate_query_embedding(query_embedding, dimension)
		result = collection.query(
			query_embeddings=[query.tolist()],
			n_results=min(top_k, collection.count()),
			where=where,
			include=["documents", "metadatas", "distances"],
		)
		ids = result["ids"][0]
		documents = result["documents"][0]
		metadatas = result["metadatas"][0]
		distances = result["distances"][0]
		return [
			self._to_result(chunk_id, documents[index], metadatas[index], float(distances[index]))
			for index, chunk_id in enumerate(ids)
		]

	def get_by_chunk_id(self, chunk_id: str) -> RetrievalResult | None:
		"""Retrieve one active collection record by stable chunk ID."""

		collection, _ = self._active_collection()
		result = collection.get(ids=[chunk_id], include=["documents", "metadatas"])
		if not result["ids"]:
			return None
		return self._to_result(result["ids"][0], result["documents"][0], result["metadatas"][0], None)

	def collection_stats(self) -> dict[str, Any]:
		"""Return current count, identity, and HNSW configuration."""

		collection, entry = self._active_collection()
		return {
			"strategy": self.strategy,
			"collection_name": collection.name,
			"count": collection.count(),
			"index_fingerprint": entry.get("index_fingerprint"),
			"model_name": (collection.metadata or {}).get("model_name"),
			"model_revision": (collection.metadata or {}).get("model_revision"),
			"configuration": collection.configuration,
		}

	def validate_collection(self, artifacts: IndexArtifacts | None = None) -> dict[str, Any]:
		"""Validate an active collection against expected input or its registry."""

		collection, entry = self._active_collection(artifacts.strategy if artifacts else None)
		metadata = collection.metadata or {}
		expected_count = len(artifacts.chunks) if artifacts else int(metadata.get("expected_count", -1))
		errors: list[str] = []
		if collection.count() != expected_count:
			errors.append(f"Collection count {collection.count()} != expected {expected_count}")
		if artifacts is not None:
			if metadata.get("index_fingerprint") != artifacts.index_fingerprint:
				errors.append("Collection index fingerprint does not match current artifacts")
			if metadata.get("model_name") != artifacts.model_name:
				errors.append("Collection model name does not match embedding report")
			if metadata.get("model_revision") != artifacts.model_revision:
				errors.append("Collection model revision does not match embedding report")
			if metadata.get("embedding_dimension") != artifacts.vectors.shape[1]:
				errors.append("Collection embedding dimension does not match source array")
			if entry.get("index_fingerprint") != artifacts.index_fingerprint:
				errors.append("Active registry fingerprint does not match current artifacts")
		configuration = collection.configuration or {}
		space = configuration.get("hnsw", {}).get("space")
		if space != "cosine":
			errors.append(f"Collection HNSW space is {space!r}, expected 'cosine'")
		checked = 0
		if collection.count() > 0:
			actual: dict[str, dict[str, Any]] = {}
			for offset in range(0, collection.count(), 500):
				batch = collection.get(
					limit=500,
					offset=offset,
					include=["documents", "metadatas", "embeddings"],
				)
				for index, chunk_id in enumerate(batch["ids"]):
					actual[chunk_id] = {
						"document": batch["documents"][index],
						"metadata": batch["metadatas"][index],
						"embedding": np.asarray(batch["embeddings"][index], dtype=np.float32),
					}
			if artifacts is not None:
				for row_index, chunk in enumerate(artifacts.chunks):
					chunk_id = chunk["chunk_id"]
					stored = actual.get(chunk_id)
					if stored is None:
						errors.append(f"Missing collection record for chunk ID {chunk_id}")
						continue
					checked += 1
					if stored["document"] != chunk["text"]:
						errors.append(f"Stored document content mismatch for chunk ID {chunk_id}")
					expected_metadata = _metadata_for_chunk(
						chunk, artifacts.manifest[row_index], artifacts.strategy
					)
					if stored["metadata"] != expected_metadata:
						errors.append(f"Stored metadata mismatch for chunk ID {chunk_id}")
					if not np.allclose(
						stored["embedding"], artifacts.vectors[row_index], atol=1e-6, rtol=0.0
					):
						errors.append(f"Stored embedding mismatch for chunk ID {chunk_id}")
				if set(actual) != {chunk["chunk_id"] for chunk in artifacts.chunks}:
					errors.append("Collection contains missing or stale chunk IDs")
		else:
			if artifacts is not None:
				errors.append("Collection is empty but source artifacts contain records")
		return {
			"passed": not errors,
			"errors": errors,
			"collection_name": collection.name,
			"expected_count": expected_count,
			"actual_count": collection.count(),
			"records_checked": checked,
			"index_fingerprint": metadata.get("index_fingerprint"),
		}

	def _validate_collection_directly(
		self, collection: Any, artifacts: IndexArtifacts, metadata_expected: Mapping[str, Any]
	) -> dict[str, Any]:
		"""Validate a not-yet-active collection before it can be published."""

		metadata = collection.metadata or {}
		errors: list[str] = []
		for key, value in metadata_expected.items():
			if metadata.get(key) != value:
				errors.append(f"Collection metadata {key} mismatch")
		if collection.count() != len(artifacts.chunks):
			errors.append("Collection record count mismatch")
		if collection.count() > 0:
			stored: dict[str, dict[str, Any]] = {}
			for offset in range(0, collection.count(), 500):
				batch = collection.get(
					limit=500,
					offset=offset,
					include=["documents", "metadatas", "embeddings"],
				)
				for index, chunk_id in enumerate(batch["ids"]):
					stored[chunk_id] = {
						"document": batch["documents"][index],
						"metadata": batch["metadatas"][index],
						"embedding": np.asarray(batch["embeddings"][index], dtype=np.float32),
					}
			for row_index, chunk in enumerate(artifacts.chunks):
				row = stored.get(chunk["chunk_id"])
				if row is None:
					errors.append(f"Missing chunk ID {chunk['chunk_id']}")
					continue
				if row["document"] != chunk["text"]:
					errors.append(f"Document content mismatch for {chunk['chunk_id']}")
				if row["metadata"] != _metadata_for_chunk(chunk, artifacts.manifest[row_index], artifacts.strategy):
					errors.append(f"Metadata mismatch for {chunk['chunk_id']}")
				if not np.allclose(row["embedding"], artifacts.vectors[row_index], atol=1e-6, rtol=0.0):
					errors.append(f"Embedding mismatch for {chunk['chunk_id']}")
			if set(stored) != {chunk["chunk_id"] for chunk in artifacts.chunks}:
				errors.append("Collection contains missing or stale chunk IDs")
		if (collection.configuration or {}).get("hnsw", {}).get("space") != "cosine":
			errors.append("Collection is not configured for cosine distance")
		return {
			"passed": not errors,
			"errors": errors,
			"actual_count": collection.count(),
			"expected_count": len(artifacts.chunks),
			"records_checked": len(artifacts.chunks) if not errors else 0,
		}

	def prepare_index(
		self, artifacts: IndexArtifacts, *, batch_size: int = 100, rebuild: bool = False
	) -> dict[str, Any]:
		"""Create and validate an inactive versioned collection, or reuse a valid one."""

		if batch_size < 1:
			raise ValueError("batch_size must be greater than zero")
		self._validate_index_artifacts(artifacts)
		registry = self._read_registry()
		active = registry["collections"].get(artifacts.strategy)
		if active and not rebuild:
			try:
				active_collection = self.client.get_collection(
					name=active["collection_name"], embedding_function=None
				)
			except Exception as exc:
				raise IncompatibleIndexError(
					"Active collection is unavailable; pass --rebuild to recover"
				) from exc
			active_metadata = active_collection.metadata or {}
			if active_metadata.get("index_fingerprint") != artifacts.index_fingerprint:
				raise IncompatibleIndexError(
					"Active index is stale or incompatible; pass --rebuild to publish a new version"
				)
			validation = self._validate_collection_directly(
				active_collection, artifacts, _collection_metadata(artifacts)
			)
			if not validation["passed"]:
				raise IncompatibleIndexError(
					"Active collection failed integrity checks; pass --rebuild to recover: "
					+ "; ".join(validation["errors"][:5])
				)
			return {
				"strategy": artifacts.strategy,
				"collection_name": active_collection.name,
				"index_fingerprint": artifacts.index_fingerprint,
				"status": "skipped_unchanged",
				"count": active_collection.count(),
				"validation": validation,
			}

		name = f"tiq_{artifacts.strategy}_{artifacts.index_fingerprint[:12]}_{uuid.uuid4().hex[:8]}"
		metadata = _collection_metadata(artifacts)
		collection = self.client.create_collection(
			name=name,
			embedding_function=None,
			configuration=HNSW_CONFIGURATION,
			metadata=metadata,
		)
		started = time.perf_counter()
		for start in range(0, len(artifacts.chunks), batch_size):
			stop = min(start + batch_size, len(artifacts.chunks))
			chunks = artifacts.chunks[start:stop]
			manifest = artifacts.manifest[start:stop]
			collection.add(
				ids=[chunk["chunk_id"] for chunk in chunks],
				embeddings=artifacts.vectors[start:stop].tolist(),
				documents=[chunk["text"] for chunk in chunks],
				metadatas=[
					_metadata_for_chunk(chunk, manifest[index], artifacts.strategy)
					for index, chunk in enumerate(chunks)
				],
			)
		indexing_seconds = time.perf_counter() - started
		validation = self._validate_collection_directly(collection, artifacts, metadata)
		if not validation["passed"]:
			raise VectorStoreError(
				"Staged Chroma collection failed validation: " + "; ".join(validation["errors"][:10])
			)
		return {
			"strategy": artifacts.strategy,
			"collection_name": collection.name,
			"index_fingerprint": artifacts.index_fingerprint,
			"status": "rebuilt" if active or rebuild else "created",
			"count": collection.count(),
			"indexing_seconds": indexing_seconds,
			"validation": validation,
		}

	def publish_prepared(self, prepared: Sequence[Mapping[str, Any]]) -> None:
		"""Atomically switch active pointers after every selected index is ready."""

		registry = self._read_registry()
		entries = dict(registry["collections"])
		for item in prepared:
			if not item.get("validation", {}).get("passed"):
				raise VectorStoreError(
					f"Refusing to publish unvalidated collection for {item.get('strategy', 'unknown')}"
				)
			if item["status"] == "skipped_unchanged":
				continue
			entries[str(item["strategy"])] = {
				"collection_name": item["collection_name"],
				"index_fingerprint": item["index_fingerprint"],
			}
		self._write_registry({"schema_version": SCHEMA_VERSION, "collections": entries})

	def index(
		self, artifacts: IndexArtifacts, *, batch_size: int = 100, rebuild: bool = False
	) -> dict[str, Any]:
		"""Prepare, validate, and publish one strategy's collection."""

		prepared = self.prepare_index(artifacts, batch_size=batch_size, rebuild=rebuild)
		self.publish_prepared([prepared])
		return prepared


def _load_active_validation(
	store: ChromaVectorStore, artifacts: IndexArtifacts
) -> dict[str, Any]:
	"""Validate current active collection or mark an unindexed strategy clearly."""

	try:
		return store.validate_collection(artifacts)
	except VectorStoreError as exc:
		registry = store._read_registry()
		if artifacts.strategy not in registry["collections"]:
			return {"passed": True, "status": "not_indexed", "errors": [], "actual_count": 0}
		return {"passed": False, "status": "invalid", "errors": [str(exc)]}


def run_indexing(
	strategy: str = "all",
	*,
	db_path: Path | str = DEFAULT_DB_PATH,
	batch_size: int = 100,
	validate_only: bool = False,
	rebuild: bool = False,
	chunks_dir: Path | str = DEFAULT_CHUNKS_DIR,
	embeddings_dir: Path | str = DEFAULT_EMBEDDINGS_DIR,
	embedding_report_path: Path | str | None = None,
	report_path: Path | str = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
	"""Validate or index selected strategies and emit a machine-readable run report."""

	if strategy != "all" and strategy not in STRATEGIES:
		raise ValueError(f"Unknown chunking strategy: {strategy}")
	if batch_size < 1:
		raise ValueError("batch_size must be greater than zero")
	selected = STRATEGIES if strategy == "all" else (strategy,)
	started = time.perf_counter()
	report: dict[str, Any] = {
		"schema_version": SCHEMA_VERSION,
		"database_path": str(db_path),
		"batch_size": batch_size,
		"validate_only": validate_only,
		"rebuild_requested": rebuild,
		"strategies": {},
		"errors": [],
		"success": False,
	}
	try:
		all_artifacts = {
			name: load_index_artifacts(
				name,
				chunks_dir=chunks_dir,
				embeddings_dir=embeddings_dir,
				embedding_report_path=embedding_report_path,
			)
			for name in selected
		}
	except Exception as exc:
		report["errors"].append(str(exc))
		report["validation"] = {"passed": False, "errors": [str(exc)]}
	else:
		store = ChromaVectorStore(db_path, strategy=selected[0])
		identities = {
			name: {
				"model_name": artifacts.model_name,
				"model_revision": artifacts.model_revision,
				"embedding_artifact_fingerprint": artifacts.embedding_artifact_fingerprint,
				"index_fingerprint": artifacts.index_fingerprint,
				"source_chunk_sha256": artifacts.source_chunk_sha256,
				"vector_file_sha256": artifacts.vector_file_sha256,
				"manifest_file_sha256": artifacts.manifest_file_sha256,
				"embedding_report_sha256": artifacts.embedding_report_sha256,
			}
			for name, artifacts in all_artifacts.items()
		}
		report["model_identity"] = identities
		if validate_only:
			for name, artifacts in all_artifacts.items():
				try:
					active_validation = _load_active_validation(store, artifacts)
				except Exception as exc:
					active_validation = {"passed": False, "errors": [str(exc)]}
				report["strategies"][name] = {
					"expected_count": len(artifacts.chunks),
					"validation": active_validation,
					"index_fingerprint": artifacts.index_fingerprint,
				}
				if not active_validation["passed"]:
					report["errors"].extend(active_validation.get("errors", []))
			report["validation"] = {
				"passed": not report["errors"],
				"source_artifacts_validated": len(all_artifacts),
			}
		else:
			prepared: list[dict[str, Any]] = []
			try:
				for name in selected:
					strategy_store = ChromaVectorStore(db_path, strategy=name, client=store.client)
					item = strategy_store.prepare_index(
						all_artifacts[name], batch_size=batch_size, rebuild=rebuild
					)
					prepared.append(item)
					report["strategies"][name] = {
						**item,
						"expected_count": len(all_artifacts[name].chunks),
						"validation": item["validation"],
					}
					if item["status"] not in {"created", "rebuilt", "skipped_unchanged"}:
						raise VectorStoreError(f"Unexpected index state for {name}: {item['status']}")
				store.publish_prepared(prepared)
			except Exception as exc:
				report["errors"].append(str(exc))
				report["validation"] = {"passed": False, "errors": [str(exc)]}
			else:
				report["validation"] = {
					"passed": True,
					"source_artifacts_validated": len(all_artifacts),
					"collections_prepared": len(prepared),
				}
		report["success"] = not report["errors"] and bool(report.get("validation", {}).get("passed"))
	report["total_seconds"] = time.perf_counter() - started
	output_path = Path(report_path)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	fd, temp_name = tempfile.mkstemp(prefix=f".{output_path.name}.", dir=output_path.parent)
	try:
		with os.fdopen(fd, "w", encoding="utf-8") as output:
			json.dump(report, output, ensure_ascii=False, indent=2)
			output.write("\n")
			output.flush()
			os.fsync(output.fileno())
		os.replace(temp_name, output_path)
	except OSError:
		Path(temp_name).unlink(missing_ok=True)
		raise
	return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--strategy", choices=("all", *STRATEGIES), default="all")
	parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
	parser.add_argument("--chunks-dir", type=Path, default=DEFAULT_CHUNKS_DIR)
	parser.add_argument("--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR)
	parser.add_argument("--embedding-report", type=Path, default=None)
	parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
	parser.add_argument("--batch-size", type=int, default=100)
	parser.add_argument("--validate-only", action="store_true")
	parser.add_argument("--rebuild", action="store_true")
	parser.add_argument("--log-level", default="INFO")
	return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
	"""CLI entry point; errors are persisted and reflected in the exit status."""

	args = _parse_args(argv)
	logging.basicConfig(
		level=getattr(logging, args.log_level.upper(), logging.INFO),
		format="%(asctime)s %(levelname)s %(name)s: %(message)s",
	)
	try:
		report = run_indexing(
			args.strategy,
			db_path=args.db_path,
			batch_size=args.batch_size,
			validate_only=args.validate_only,
			rebuild=args.rebuild,
			chunks_dir=args.chunks_dir,
			embeddings_dir=args.embeddings_dir,
			embedding_report_path=args.embedding_report,
			report_path=args.report_path,
		)
	except Exception:
		LOGGER.exception("Vector-store operation failed")
		return 1
	if not report["success"]:
		for error in report.get("errors", []):
			LOGGER.error("%s", error)
		return 1
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
