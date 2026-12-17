"""Offline embedding generation for TravelIQ chunk artifacts.

Model loading is lazy and scoped to one provider instance. The batch pipeline
always computes fresh vectors, validates staged NumPy/JSONL artifacts, and only
then publishes them to the destination directory.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

LOGGER = logging.getLogger(__name__)
DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
DEFAULT_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
DEFAULT_BATCH_SIZE = 16
DEFAULT_MAX_INPUT_TOKENS = 512
EXPECTED_BGE_DIMENSION = 384
STRATEGIES = ("fixed", "recursive", "section_aware", "section_aware_v2")


@dataclass(frozen=True, slots=True)
class EmbeddingIdentity:
	"""Immutable identity of the model that produced embedding vectors."""

	model_name: str
	model_revision: str
	dimension: int

	def __post_init__(self) -> None:
		if not isinstance(self.model_name, str) or not self.model_name.strip():
			raise ValueError("model_name must not be empty")
		if not isinstance(self.model_revision, str) or not self.model_revision.strip():
			raise ValueError("model_revision must be a resolved immutable revision")
		if isinstance(self.dimension, bool) or not isinstance(self.dimension, int) or self.dimension < 1:
			raise ValueError("dimension must be greater than zero")


class EmbeddingProvider(Protocol):
	"""Minimal provider API consumed by the indexing and query pipelines."""

	@property
	def identity(self) -> EmbeddingIdentity: ...

	@property
	def embedding_dimension(self) -> int: ...

	def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

	def embed_query(self, text: str) -> np.ndarray: ...


class EmbeddingError(RuntimeError):
	"""Raised when input, inference, or artifact validation fails."""


def _available_mps() -> bool:
	"""Return whether the installed PyTorch build can use Apple MPS."""

	try:
		import torch
	except ImportError as exc:
		raise RuntimeError("PyTorch is required to resolve the embedding device") from exc
	return bool(torch.backends.mps.is_available())


def resolve_device(device: str, *, mps_available: bool | None = None) -> str:
	"""Resolve ``auto``, ``cpu`` or ``mps`` to a supported execution device."""

	if device not in {"auto", "cpu", "mps"}:
		raise ValueError("device must be one of: auto, cpu, mps")
	if device == "cpu":
		return "cpu"
	available = _available_mps() if mps_available is None else mps_available
	if device == "mps":
		if not available:
			raise RuntimeError("MPS was explicitly requested but is unavailable")
		return "mps"
	return "mps" if available else "cpu"


def _package_version(package: str) -> str | None:
	"""Return an installed distribution version, or ``None`` if absent."""

	try:
		return importlib.metadata.version(package)
	except importlib.metadata.PackageNotFoundError:
		return None


def _sha256_file(path: Path) -> str:
	"""Hash a file incrementally to avoid loading large inputs into memory."""

	digest = hashlib.sha256()
	with path.open("rb") as source:
		for block in iter(lambda: source.read(1024 * 1024), b""):
			digest.update(block)
	return digest.hexdigest()


def _checksum_text(text: str) -> str:
	"""Return the SHA-256 checksum for the exact UTF-8 embedding input."""

	return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
	"""Model and generation settings included in artifact provenance."""

	model_name: str = DEFAULT_MODEL_NAME
	model_revision: str | None = None
	device: str = "auto"
	batch_size: int = DEFAULT_BATCH_SIZE
	max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS
	query_instruction: str = DEFAULT_QUERY_INSTRUCTION

	def __post_init__(self) -> None:
		if not self.model_name.strip():
			raise ValueError("model_name must not be empty")
		if self.batch_size < 1:
			raise ValueError("batch_size must be greater than zero")
		if self.max_input_tokens < 1:
			raise ValueError("max_input_tokens must be greater than zero")
		if self.device not in {"auto", "cpu", "mps"}:
			raise ValueError("device must be one of: auto, cpu, mps")


class SentenceTransformerEmbeddingProvider:
	"""Sentence Transformers adapter with strict token and vector validation."""

	def __init__(
		self,
		model_name: str = DEFAULT_MODEL_NAME,
		*,
		revision: str | None = None,
		device: str = "auto",
		batch_size: int = DEFAULT_BATCH_SIZE,
		max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
		query_instruction: str = DEFAULT_QUERY_INSTRUCTION,
		model: Any | None = None,
		model_loader: Callable[..., Any] | None = None,
		mps_available: bool | None = None,
	) -> None:
		if not model_name.strip():
			raise ValueError("model_name must not be empty")
		if batch_size < 1 or max_input_tokens < 1:
			raise ValueError("batch_size and max_input_tokens must be greater than zero")
		self.model_name = model_name
		self.revision = revision
		self.device = resolve_device(device, mps_available=mps_available)
		self.batch_size = batch_size
		self.max_input_tokens = max_input_tokens
		self.query_instruction = query_instruction
		self.model_load_seconds = 0.0
		self._model_loader = model_loader
		self._model: Any | None = None
		self._tokenizer: Any | None = None
		self._embedding_dimension: int | None = None
		self._model_token_limit: int | None = None
		self.resolved_revision: str | None = None
		if model is not None:
			self._adopt_model(model)

	def _load_model(self) -> Any:
		"""Load and cache one SentenceTransformer model for this provider."""

		if self._model is not None:
			return self._model
		started = time.perf_counter()
		loader = self._model_loader
		if loader is None:
			try:
				from sentence_transformers import SentenceTransformer
			except ImportError as exc:
				raise RuntimeError(
					"sentence-transformers is required for model-backed embedding"
				) from exc
			loader = SentenceTransformer
		kwargs: dict[str, Any] = {
			"device": self.device,
			"trust_remote_code": False,
		}
		if self.revision is not None:
			kwargs["revision"] = self.revision
		model = loader(self.model_name, **kwargs)
		self.model_load_seconds = time.perf_counter() - started
		self._adopt_model(model)
		return model

	def _adopt_model(self, model: Any) -> None:
		"""Cache model interfaces and query its supported embedding dimension."""

		self._model = model
		self._tokenizer = model.tokenizer
		self._embedding_dimension = int(model.get_embedding_dimension())
		model_token_limit = getattr(model, "max_seq_length", None)
		self._model_token_limit = int(model_token_limit) if model_token_limit else None
		self.resolved_revision = self._resolve_model_revision(
			model, self.model_name, self.revision
		)

	@staticmethod
	def _resolve_model_revision(
		model: Any, model_name: str, revision: str | None
	) -> str | None:
		"""Read a Hub commit hash from model metadata or its local cache snapshot."""

		init_kwargs = getattr(getattr(model, "tokenizer", None), "init_kwargs", {})
		if not isinstance(init_kwargs, dict):
			init_kwargs = {}
		for candidate in (getattr(model, "_commit_hash", None), init_kwargs.get("_commit_hash")):
			if isinstance(candidate, str) and candidate:
				return candidate
		if not Path(model_name).exists():
			try:
				from huggingface_hub import snapshot_download
				from huggingface_hub.errors import LocalEntryNotFoundError
			except ImportError:
				return None
			try:
				snapshot_path = Path(
					snapshot_download(
						repo_id=model_name,
						revision=revision,
						local_files_only=True,
					)
				)
			except (LocalEntryNotFoundError, OSError, ValueError):
				LOGGER.debug("Resolved model revision is unavailable for %s", model_name)
			else:
				if snapshot_path.parent.name == "snapshots":
					return snapshot_path.name
		return None

	@property
	def embedding_dimension(self) -> int:
		"""Return the model's embedding vector width."""

		if self._embedding_dimension is None:
			self._load_model()
		assert self._embedding_dimension is not None
		return self._embedding_dimension

	@property
	def identity(self) -> EmbeddingIdentity:
		"""Return the loaded model identity with its resolved immutable revision."""

		self._load_model()
		if self.resolved_revision is None:
			raise EmbeddingError(
				f"Unable to establish an immutable revision for embedding model "
				f"{self.model_name!r}; model metadata or a local Hub snapshot did not "
				"provide a resolved commit revision"
			)
		assert self._embedding_dimension is not None
		return EmbeddingIdentity(
			model_name=self.model_name,
			model_revision=self.resolved_revision,
			dimension=self._embedding_dimension,
		)

	def _validate_texts(self, texts: Sequence[str], *, is_query: bool) -> list[str]:
		"""Reject blank or over-limit exact inputs before model inference."""

		if isinstance(texts, (str, bytes)):
			raise TypeError("texts must be a sequence of strings, not a single string")
		if not texts:
			raise ValueError("At least one embedding input is required")
		full_texts: list[str] = []
		for index, text in enumerate(texts):
			if not isinstance(text, str):
				raise TypeError(f"Embedding input at index {index} must be a string")
			if not text.strip():
				raise ValueError(f"Embedding input at index {index} is empty or whitespace-only")
			full_text = self.query_instruction + text if is_query else text
			if not full_text.strip():
				raise ValueError("Embedding input is empty after adding the query instruction")
			full_texts.append(full_text)
		self._load_model()
		for index, full_text in enumerate(full_texts):
			encoded = self._tokenizer(
				full_text,
				add_special_tokens=True,
				truncation=False,
			)
			input_ids = encoded["input_ids"]
			if input_ids and isinstance(input_ids[0], list):
				input_ids = input_ids[0]
			token_count = len(input_ids)
			limit = min(
				self.max_input_tokens,
				self._model_token_limit or self.max_input_tokens,
			)
			if token_count > limit:
				kind = "query" if is_query else "document"
				raise ValueError(
					f"{kind} input at index {index} has {token_count} tokens including "
					f"special tokens; limit is {limit}"
				)
		return full_texts

	def _encode(self, texts: Sequence[str], *, is_query: bool) -> np.ndarray:
		"""Encode strict inputs and verify normalized finite float32 outputs."""

		full_texts = self._validate_texts(texts, is_query=is_query)
		if not full_texts:
			return np.empty((0, self.embedding_dimension), dtype=np.float32)
		model = self._load_model()
		try:
			vectors = model.encode(
				full_texts,
				batch_size=self.batch_size,
				normalize_embeddings=True,
				convert_to_numpy=True,
				show_progress_bar=False,
			)
		except Exception:
			LOGGER.exception("SentenceTransformer inference failed")
			raise
		array = np.asarray(vectors, dtype=np.float32)
		if array.ndim == 1 and len(full_texts) == 1:
			array = array.reshape(1, -1)
		if array.shape != (len(full_texts), self.embedding_dimension):
			raise EmbeddingError(
				f"Model returned vector shape {array.shape}; expected "
				f"({len(full_texts)}, {self.embedding_dimension})"
			)
		if not np.isfinite(array).all():
			raise EmbeddingError("Model returned non-finite embedding values")
		norms = np.linalg.norm(array, axis=1)
		if not np.allclose(norms, 1.0, rtol=0.0, atol=1e-5):
			raise EmbeddingError("Model returned embeddings that are not L2-normalized")
		return np.ascontiguousarray(array, dtype=np.float32)

	def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
		"""Embed document inputs as provided; do not prepend query instructions."""

		return self._encode(texts, is_query=False)

	def embed_query(self, text: str) -> np.ndarray:
		"""Embed one query with the configured search instruction."""

		vectors = self._encode([text], is_query=True)
		return vectors[0]


def read_chunks(path: Path | str) -> list[dict[str, Any]]:
	"""Load JSONL chunks, retaining their file order and validating required data."""

	chunk_path = Path(path)
	if not chunk_path.is_file():
		raise FileNotFoundError(f"Chunk file not found: {chunk_path}")
	chunks: list[dict[str, Any]] = []
	for line_number, line in enumerate(chunk_path.read_text(encoding="utf-8").splitlines(), 1):
		if not line.strip():
			continue
		try:
			chunk = json.loads(line)
		except json.JSONDecodeError as exc:
			raise ValueError(f"Invalid JSON in {chunk_path}:{line_number}: {exc}") from exc
		if not isinstance(chunk, dict):
			raise ValueError(f"Chunk at {chunk_path}:{line_number} must be a JSON object")
		for field in ("chunk_id", "document_id", "title", "source_url", "section_path", "content_hash", "embedding_text"):
			if field not in chunk:
				raise ValueError(f"Chunk at {chunk_path}:{line_number} is missing {field}")
		if not isinstance(chunk["embedding_text"], str) or not chunk["embedding_text"].strip():
			raise ValueError(f"Chunk at {chunk_path}:{line_number} has empty embedding_text")
		chunks.append(chunk)
	if not chunks:
		raise ValueError(f"Chunk file contains no records: {chunk_path}")
	return chunks


def _manifest_row(index: int, chunk: dict[str, Any]) -> dict[str, Any]:
	"""Create the stable traceability record for one embedding row."""

	return {
		"row_index": index,
		"chunk_id": chunk["chunk_id"],
		"document_id": chunk["document_id"],
		"title": chunk["title"],
		"source_url": chunk["source_url"],
		"section_path": chunk["section_path"],
		"content_hash": chunk["content_hash"],
		"embedding_input_checksum": _checksum_text(chunk["embedding_text"]),
	}


def validate_artifacts(
	vectors: np.ndarray,
	manifest: Sequence[dict[str, Any]],
	expected_chunks: Sequence[dict[str, Any]],
	expected_dimension: int,
) -> dict[str, Any]:
	"""Validate array, manifest, and source row alignment before publication."""

	errors: list[str] = []
	array = np.asarray(vectors)
	if array.ndim != 2:
		errors.append(f"vectors must be 2-dimensional; got {array.ndim}")
	if array.ndim == 2 and array.shape != (len(expected_chunks), expected_dimension):
		errors.append(
			f"vector shape {array.shape} does not match "
			f"({len(expected_chunks)}, {expected_dimension})"
		)
	if array.dtype != np.float32:
		errors.append(f"vector dtype must be float32; got {array.dtype}")
	if array.ndim == 2 and not np.isfinite(array).all():
		errors.append("vectors contain non-finite values")
	if array.ndim == 2 and np.isfinite(array).all() and len(array):
		norms = np.linalg.norm(array, axis=1)
		if not np.allclose(norms, 1.0, rtol=0.0, atol=1e-5):
			errors.append("vector L2 norms are not approximately 1")
	else:
		norms = np.array([], dtype=np.float32)
	chunk_ids = [str(chunk.get("chunk_id", "")) for chunk in expected_chunks]
	manifest_ids = [str(row.get("chunk_id", "")) for row in manifest]
	if len(chunk_ids) != len(set(chunk_ids)):
		errors.append("source chunk IDs contain duplicates")
	if any(not chunk_id for chunk_id in chunk_ids):
		errors.append("source chunk IDs contain empty values")
	if len(manifest_ids) != len(set(manifest_ids)):
		errors.append("manifest chunk IDs contain duplicates")
	if manifest_ids != chunk_ids:
		errors.append("manifest chunk IDs are missing, extra, or out of source order")
	if len(manifest) != len(expected_chunks):
		errors.append("manifest row count does not equal source chunk count")
	for index, (row, chunk) in enumerate(zip(manifest, expected_chunks, strict=False)):
		if row.get("row_index") != index:
			errors.append(f"manifest row {index} has a misaligned row_index")
		expected = _manifest_row(index, chunk)
		if row != expected:
			errors.append(f"manifest row {index} does not match its source chunk")
	return {
		"passed": not errors,
		"errors": errors,
		"vector_count": int(array.shape[0]) if array.ndim == 2 else 0,
		"chunk_count": len(expected_chunks),
		"manifest_count": len(manifest),
		"dimensions": int(array.shape[1]) if array.ndim == 2 else None,
		"dtype": str(array.dtype),
		"finite_values": bool(np.isfinite(array).all()) if array.size else True,
		"norm_min": float(norms.min()) if norms.size else None,
		"norm_max": float(norms.max()) if norms.size else None,
		"norm_mean": float(norms.mean()) if norms.size else None,
		"chunk_ids_unique": len(chunk_ids) == len(set(chunk_ids)),
		"manifest_indexes_aligned": all(
			row.get("row_index") == index for index, row in enumerate(manifest)
		),
	}


def _atomic_publish(staged_path: Path, destination: Path) -> None:
	"""Atomically replace a single artifact after it has passed validation."""

	os.replace(staged_path, destination)


def _cleanup_staging(temp_dir: Path) -> None:
	"""Remove files and directory used to stage a generation."""

	for staged in temp_dir.glob("*"):
		staged.unlink(missing_ok=True)
	temp_dir.rmdir()


def run_embedding_pipeline(
	strategy: str = "all",
	*,
	chunks_dir: Path | str = Path("data/chunks"),
	output_dir: Path | str = Path("data/embeddings"),
	config: EmbeddingConfig | None = None,
	provider: EmbeddingProvider | None = None,
	provider_factory: Callable[..., SentenceTransformerEmbeddingProvider] | None = None,
) -> dict[str, Any]:
	"""Embed one or all strategies and publish validated arrays and manifests."""

	if strategy != "all" and strategy not in STRATEGIES:
		raise ValueError(f"Unknown chunking strategy: {strategy}")
	config = config or EmbeddingConfig()
	selected = STRATEGIES if strategy == "all" else (strategy,)
	chunk_root = Path(chunks_dir)
	destination = Path(output_dir)
	destination.mkdir(parents=True, exist_ok=True)
	provider_factory = provider_factory or SentenceTransformerEmbeddingProvider
	if provider is None:
		provider = provider_factory(
			config.model_name,
			revision=config.model_revision,
			device=config.device,
			batch_size=config.batch_size,
			max_input_tokens=config.max_input_tokens,
			query_instruction=config.query_instruction,
		)
	dimension = int(provider.embedding_dimension)
	if config.model_name == DEFAULT_MODEL_NAME and dimension != EXPECTED_BGE_DIMENSION:
		raise EmbeddingError(
			f"{DEFAULT_MODEL_NAME} must produce {EXPECTED_BGE_DIMENSION} dimensions; got {dimension}"
	)
	library_versions = {
		"sentence_transformers": _package_version("sentence-transformers"),
		"transformers": _package_version("transformers"),
		"torch": _package_version("torch"),
		"numpy": np.__version__,
	}
	started_all = time.perf_counter()
	strategies_report: dict[str, Any] = {}
	temp_dir = Path(tempfile.mkdtemp(prefix=".embedding-stage-", dir=destination))
	staged_publications: list[tuple[Path, Path]] = []
	try:
		for selected_strategy in selected:
			chunk_path = chunk_root / f"{selected_strategy}.jsonl"
			source_checksum = _sha256_file(chunk_path)
			chunks = read_chunks(chunk_path)
			texts = [chunk["embedding_text"] for chunk in chunks]
			chunk_ids = [chunk["chunk_id"] for chunk in chunks]
			if len(chunk_ids) != len(set(chunk_ids)):
				raise EmbeddingError(f"Duplicate chunk IDs in {chunk_path}")
			manifest = [_manifest_row(index, chunk) for index, chunk in enumerate(chunks)]
			started = time.perf_counter()
			batches: list[np.ndarray] = []
			for first in range(0, len(texts), config.batch_size):
				batch = np.asarray(provider.embed_documents(texts[first:first + config.batch_size]))
				if batch.dtype != np.float32:
					raise EmbeddingError(
						f"Provider returned {batch.dtype} vectors; expected float32"
					)
				batches.append(batch)
			vectors = np.concatenate(batches, axis=0)
			generation_seconds = time.perf_counter() - started
			validation = validate_artifacts(vectors, manifest, chunks, dimension)
			if not validation["passed"]:
				raise EmbeddingError("Artifact quality gates failed: " + "; ".join(validation["errors"]))
			array_stage = temp_dir / f"{selected_strategy}.npy"
			manifest_stage = temp_dir / f"{selected_strategy}.manifest.jsonl"
			with array_stage.open("wb") as output:
				np.save(output, vectors, allow_pickle=False)
			with manifest_stage.open("w", encoding="utf-8") as output:
				for row in manifest:
					output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
			loaded_vectors = np.load(array_stage, allow_pickle=False)
			loaded_manifest = [
				json.loads(line)
				for line in manifest_stage.read_text(encoding="utf-8").splitlines()
				if line.strip()
			]
			staged_validation = validate_artifacts(loaded_vectors, loaded_manifest, chunks, dimension)
			if not staged_validation["passed"]:
				raise EmbeddingError(
					"Staged artifact integrity check failed: "
					+ "; ".join(staged_validation["errors"])
				)
			generation_config = {
				**asdict(config),
				"resolved_device": getattr(provider, "device", config.device),
				"resolved_model_revision": getattr(provider, "resolved_revision", None)
				or config.model_revision,
				"embedding_dimension": dimension,
				"normalization": "L2",
				"truncation": False,
			}
			fingerprint_payload = {
				"model": generation_config,
				"library_versions": library_versions,
				"strategy": selected_strategy,
				"source_chunk_sha256": source_checksum,
			}
			if _sha256_file(chunk_path) != source_checksum:
				raise EmbeddingError(
					f"Chunk source changed during embedding generation: {chunk_path}"
				)
			fingerprint = _checksum_text(
				json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":"))
			)
			array_destination = destination / f"{selected_strategy}.npy"
			manifest_destination = destination / f"{selected_strategy}.manifest.jsonl"
			staged_publications.extend(
				[(array_stage, array_destination), (manifest_stage, manifest_destination)]
			)
			elapsed = max(generation_seconds, 1e-12)
			strategies_report[selected_strategy] = {
				"source_chunk_file": str(chunk_path),
				"source_chunk_file_sha256": fingerprint_payload["source_chunk_sha256"],
				"artifact_fingerprint": fingerprint,
				"vector_count": len(vectors),
				"dimensions": dimension,
				"generation_seconds": generation_seconds,
				"throughput_vectors_per_second": len(vectors) / elapsed,
				"array_file": str(array_destination),
				"manifest_file": str(manifest_destination),
				"array_file_size_bytes": array_stage.stat().st_size,
				"manifest_file_size_bytes": manifest_stage.stat().st_size,
				"validation": staged_validation,
			}
			LOGGER.info(
				"Embedded %d %s chunks in %.3fs on %s",
				len(vectors), selected_strategy, generation_seconds,
				generation_config["resolved_device"],
			)
	finally:
		if sys.exc_info()[0] is not None:
			_cleanup_staging(temp_dir)

	model_load_seconds = float(getattr(provider, "model_load_seconds", 0.0))
	if model_load_seconds == 0.0:
		model_load_seconds = float(getattr(provider, "load_time_seconds", 0.0))
	report = {
		"model": config.model_name,
		"requested_revision": config.model_revision,
		"resolved_revision": getattr(provider, "resolved_revision", None) or config.model_revision,
		"library_versions": library_versions,
		"device": getattr(provider, "device", config.device),
		"batch_size": config.batch_size,
		"embedding_configuration": {
			"max_input_tokens": config.max_input_tokens,
			"query_instruction": config.query_instruction,
			"document_input_field": "embedding_text",
			"normalization": "L2",
			"truncation": False,
		},
		"model_load_seconds": model_load_seconds,
		"total_generation_seconds": time.perf_counter() - started_all,
		"strategies": strategies_report,
		"all_validations_passed": all(
			item["validation"]["passed"] for item in strategies_report.values()
		),
	}
	if not report["all_validations_passed"]:
		raise EmbeddingError("One or more strategy quality gates failed")
	# Stage the report too; its publication is the marker that all artifacts are
	# from one successful generation. Previous outputs remain intact on generation
	# or validation failures.
	staged_report = temp_dir / "embedding_report.json"
	staged_report.write_text(
		json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
	)
	staged_publications.append((staged_report, destination / "embedding_report.json"))
	backups: list[tuple[Path, Path]] = []
	published: list[Path] = []
	try:
		for index, (staged_path, final_path) in enumerate(staged_publications):
			if final_path.exists():
				backup = temp_dir / f"previous-{index}-{final_path.name}"
				os.replace(final_path, backup)
				backups.append((backup, final_path))
			_atomic_publish(staged_path, final_path)
			published.append(final_path)
	except OSError:
		for final_path in reversed(published):
			final_path.unlink(missing_ok=True)
		for backup, final_path in reversed(backups):
			if backup.exists():
				os.replace(backup, final_path)
		_cleanup_staging(temp_dir)
		raise
	_cleanup_staging(temp_dir)
	return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--strategy", choices=("all", *STRATEGIES), default="all")
	parser.add_argument("--chunks-dir", type=Path, default=Path("data/chunks"))
	parser.add_argument("--output-dir", type=Path, default=Path("data/embeddings"))
	parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
	parser.add_argument("--revision", default=None)
	parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
	parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
	parser.add_argument("--max-input-tokens", type=int, default=DEFAULT_MAX_INPUT_TOKENS)
	parser.add_argument("--query-instruction", default=DEFAULT_QUERY_INSTRUCTION)
	parser.add_argument("--log-level", default="INFO")
	return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
	"""Run the embedding CLI and return a process status code."""

	args = _parse_args(argv)
	logging.basicConfig(
		level=getattr(logging, args.log_level.upper(), logging.INFO),
		format="%(asctime)s %(levelname)s %(name)s: %(message)s",
	)
	try:
		config = EmbeddingConfig(
			model_name=args.model_name,
			model_revision=args.revision,
			device=args.device,
			batch_size=args.batch_size,
			max_input_tokens=args.max_input_tokens,
			query_instruction=args.query_instruction,
		)
		report = run_embedding_pipeline(
			args.strategy,
			chunks_dir=args.chunks_dir,
			output_dir=args.output_dir,
			config=config,
		)
		LOGGER.info("Embedding report written with %d strategies", len(report["strategies"]))
		return 0
	except Exception as exc:
		LOGGER.exception("Embedding generation failed: %s", exc)
		return 1


if __name__ == "__main__":
	raise SystemExit(main())
