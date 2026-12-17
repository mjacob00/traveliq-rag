"""Offline unit coverage for embedding providers and artifact generation."""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pytest

from src import embeddings


class FakeTokenizer:
	"""Whitespace tokenizer that reports the requested special-token count."""

	_pattern = re.compile(r"\S+")
	init_kwargs: dict[str, str] = {}
	kwargs_seen: list[dict[str, object]] = []

	def __call__(self, text: str, **kwargs: object) -> dict[str, list[int]]:
		self.kwargs_seen.append(kwargs)
		ids = list(range(len(self._pattern.findall(text))))
		if kwargs.get("add_special_tokens"):
			ids = [-1, *ids, -2]
		return {"input_ids": ids}


class FakeModel:
	"""Deterministic model double with configurable invalid output modes."""

	def __init__(
		self,
		dimension: int = 4,
		mode: str = "valid",
		resolved_revision: str | None = "resolved-test-commit",
	) -> None:
		self.tokenizer = FakeTokenizer()
		self.max_seq_length = 512
		self.dimension = dimension
		self.mode = mode
		self._commit_hash = resolved_revision
		self.inputs: list[str] = []
		self.encode_calls = 0

	def get_embedding_dimension(self) -> int:
		return self.dimension

	def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
		self.encode_calls += 1
		self.inputs.extend(texts)
		if self.mode == "raise":
			raise OSError("inference device failed")
		rows = np.tile(np.arange(1, self.dimension + 1, dtype=np.float32), (len(texts), 1))
		if self.mode == "nan":
			rows[0, 0] = np.nan
		elif self.mode == "unnormalized":
			return rows
		elif self.mode == "wrong_dimension":
			return np.ones((len(texts), self.dimension + 1), dtype=np.float32)
		rows /= np.linalg.norm(rows, axis=1, keepdims=True)
		return rows


def make_chunk(index: int, text: str | None = None) -> dict[str, object]:
	"""Construct the public subset of the existing chunk schema."""

	text = text or f"embedding input for chunk {index}"
	return {
		"chunk_id": f"chunk-{index}",
		"document_id": "yellowstone-test",
		"title": "Test document",
		"source_url": "https://example.test/park",
		"section_path": ["# Test"],
		"content_hash": hashlib.sha256(f"content-{index}".encode()).hexdigest(),
		"embedding_text": text,
	}


def write_chunks(path, chunks: list[dict[str, object]]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text("".join(json.dumps(chunk) + "\n" for chunk in chunks), encoding="utf-8")


@pytest.mark.parametrize(
	("requested", "available", "expected"),
	[("auto", True, "mps"), ("auto", False, "cpu"), ("cpu", False, "cpu"), ("mps", True, "mps")],
)
def test_device_selection(requested: str, available: bool, expected: str) -> None:
	assert embeddings.resolve_device(requested, mps_available=available) == expected


def test_explicit_mps_fails_when_unavailable() -> None:
	with pytest.raises(RuntimeError, match="explicitly requested"):
		embeddings.resolve_device("mps", mps_available=False)


def test_invalid_device_is_rejected() -> None:
	with pytest.raises(ValueError, match="device"):
		embeddings.resolve_device("cuda", mps_available=False)


def test_provider_loads_model_once_and_uses_actual_dimension() -> None:
	model = FakeModel(dimension=4)
	loads: list[tuple[str, dict[str, object]]] = []

	def loader(name: str, **kwargs: object) -> FakeModel:
		loads.append((name, kwargs))
		return model

	provider = embeddings.SentenceTransformerEmbeddingProvider(
		"test/model", revision="commit-123", device="cpu", model_loader=loader
	)
	first = provider.embed_documents(["first passage"])
	second = provider.embed_query("search terms")

	assert len(loads) == 1
	assert loads[0][1] == {
		"device": "cpu", "trust_remote_code": False, "revision": "commit-123"
	}
	assert first.shape == (1, 4)
	assert second.shape == (4,)
	assert provider.embedding_dimension == 4
	assert provider.identity == embeddings.EmbeddingIdentity(
		model_name="test/model", model_revision="resolved-test-commit", dimension=4
	)


def test_identity_loads_model_lazily_and_uses_resolved_revision() -> None:
	model = FakeModel(dimension=6, resolved_revision="actual-commit-456")
	loads: list[str] = []

	def loader(name: str, **kwargs: object) -> FakeModel:
		loads.append(name)
		return model

	provider = embeddings.SentenceTransformerEmbeddingProvider(
		"test/model", revision="requested-tag", device="cpu", model_loader=loader
	)
	assert loads == []

	identity = provider.identity

	assert identity == embeddings.EmbeddingIdentity(
		model_name="test/model", model_revision="actual-commit-456", dimension=6
	)
	assert loads == ["test/model"]
	assert provider.identity is not identity
	assert loads == ["test/model"]


def test_identity_fails_when_resolved_revision_is_unavailable(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr(
		embeddings.SentenceTransformerEmbeddingProvider,
		"_resolve_model_revision",
		staticmethod(lambda model, model_name, revision: None),
	)
	provider = embeddings.SentenceTransformerEmbeddingProvider(
		"test/model", revision="requested-tag", device="cpu", model=FakeModel()
	)

	with pytest.raises(embeddings.EmbeddingError, match="immutable revision"):
		_ = provider.identity
	assert provider.resolved_revision is None


def test_documents_use_text_as_given_and_query_instruction_only() -> None:
	model = FakeModel()
	provider = embeddings.SentenceTransformerEmbeddingProvider(
		"test/model", device="cpu", model=model, query_instruction="Search: "
	)
	provider.embed_documents(["passage text"])
	provider.embed_query("query text")

	assert model.inputs == ["passage text", "Search: query text"]
	assert all(call.get("truncation") is False for call in model.tokenizer.kwargs_seen)


@pytest.mark.parametrize("text", ["", " \t\n"])
def test_blank_document_inputs_are_rejected(text: str) -> None:
	provider = embeddings.SentenceTransformerEmbeddingProvider(
		"test/model", device="cpu", model=FakeModel()
	)
	with pytest.raises(ValueError, match="empty or whitespace-only"):
		provider.embed_documents([text])


def test_query_instruction_is_included_in_token_limit() -> None:
	provider = embeddings.SentenceTransformerEmbeddingProvider(
		"test/model",
		device="cpu",
		model=FakeModel(),
		query_instruction="one two ",
		max_input_tokens=5,
	)
	with pytest.raises(ValueError, match="query input.*6 tokens"):
		provider.embed_query("three four")


def test_document_token_limit_includes_special_tokens() -> None:
	provider = embeddings.SentenceTransformerEmbeddingProvider(
		"test/model", device="cpu", model=FakeModel(), max_input_tokens=3
	)
	with pytest.raises(ValueError, match="document input.*4 tokens"):
		provider.embed_documents(["two words"])


def test_model_specific_token_limit_is_enforced() -> None:
	model = FakeModel()
	model.max_seq_length = 3
	provider = embeddings.SentenceTransformerEmbeddingProvider(
		"test/model", device="cpu", model=model, max_input_tokens=20
	)
	with pytest.raises(ValueError, match="limit is 3"):
		provider.embed_documents(["two words"])


@pytest.mark.parametrize(
	("mode", "message"),
	[("nan", "non-finite"), ("unnormalized", "not L2-normalized"), ("wrong_dimension", "shape")],
)
def test_invalid_model_outputs_are_rejected(mode: str, message: str) -> None:
	provider = embeddings.SentenceTransformerEmbeddingProvider(
		"test/model", device="cpu", model=FakeModel(mode=mode)
	)
	with pytest.raises(embeddings.EmbeddingError, match=message):
		provider.embed_documents(["passage"])


def test_unexpected_inference_exception_is_not_hidden() -> None:
	provider = embeddings.SentenceTransformerEmbeddingProvider(
		"test/model", device="cpu", model=FakeModel(mode="raise")
	)
	with pytest.raises(OSError, match="device failed"):
		provider.embed_documents(["passage"])


def test_embedding_config_rejects_nonpositive_batch_size() -> None:
	with pytest.raises(ValueError, match="batch_size"):
		embeddings.EmbeddingConfig(batch_size=0)


def test_artifact_validation_checks_array_and_manifest_alignment() -> None:
	chunks = [make_chunk(0), make_chunk(1)]
	manifest = [embeddings._manifest_row(index, chunk) for index, chunk in enumerate(chunks)]
	vectors = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (2, 1))

	result = embeddings.validate_artifacts(vectors, manifest, chunks, 4)
	assert result["passed"]
	assert result["vector_count"] == 2
	assert result["manifest_indexes_aligned"]

	misaligned = [dict(manifest[1], row_index=0), manifest[0]]
	failed = embeddings.validate_artifacts(vectors, misaligned, chunks, 4)
	assert not failed["passed"]
	assert any("out of source order" in error for error in failed["errors"])
	duplicate_ids = [make_chunk(0), make_chunk(0)]
	duplicate_manifest = [
		embeddings._manifest_row(index, chunk)
		for index, chunk in enumerate(duplicate_ids)
	]
	duplicate_result = embeddings.validate_artifacts(
		np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (2, 1)),
		duplicate_manifest,
		duplicate_ids,
		4,
	)
	assert not duplicate_result["passed"]
	assert any("IDs contain duplicates" in error for error in duplicate_result["errors"])


@pytest.mark.parametrize(
	"vectors",
	[
		np.ones((1, 4), dtype=np.float64),
		np.array([[np.nan, 0.0, 0.0, 0.0]], dtype=np.float32),
		np.array([[2.0, 0.0, 0.0, 0.0]], dtype=np.float32),
		np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
	],
)
def test_artifact_validation_rejects_invalid_vectors(vectors: np.ndarray) -> None:
	chunks = [make_chunk(0)]
	manifest = [embeddings._manifest_row(0, chunks[0])]
	assert not embeddings.validate_artifacts(vectors, manifest, chunks, 4)["passed"]


def test_pipeline_batches_in_order_writes_traceable_outputs_and_report(tmp_path) -> None:
	chunks_dir = tmp_path / "chunks"
	output_dir = tmp_path / "embeddings"
	chunks = [make_chunk(index) for index in range(5)]
	write_chunks(chunks_dir / "recursive.jsonl", chunks)
	model = FakeModel()
	provider = embeddings.SentenceTransformerEmbeddingProvider(
		"test/model", device="cpu", model=model, batch_size=2
	)
	report = embeddings.run_embedding_pipeline(
		"recursive",
		chunks_dir=chunks_dir,
		output_dir=output_dir,
		config=embeddings.EmbeddingConfig(
			model_name="test/model", device="cpu", batch_size=2
		),
		provider=provider,
	)

	array = np.load(output_dir / "recursive.npy", allow_pickle=False)
	manifest = [
		json.loads(line)
		for line in (output_dir / "recursive.manifest.jsonl").read_text().splitlines()
	]
	assert model.inputs == [chunk["embedding_text"] for chunk in chunks]
	assert array.shape == (5, 4)
	assert array.dtype == np.float32
	assert [row["row_index"] for row in manifest] == list(range(5))
	assert [row["chunk_id"] for row in manifest] == [chunk["chunk_id"] for chunk in chunks]
	assert manifest[0]["embedding_input_checksum"] == hashlib.sha256(
		chunks[0]["embedding_text"].encode()
	).hexdigest()
	assert report["all_validations_passed"]
	assert report["strategies"]["recursive"]["validation"]["passed"]
	assert report["strategies"]["recursive"]["array_file_size_bytes"] > 0
	assert (output_dir / "embedding_report.json").is_file()


def test_pipeline_all_strategies_publishes_separate_outputs(tmp_path) -> None:
	chunks_dir = tmp_path / "chunks"
	output_dir = tmp_path / "embeddings"
	for strategy in embeddings.STRATEGIES:
		write_chunks(chunks_dir / f"{strategy}.jsonl", [make_chunk(0, f"{strategy} content")])
	provider = embeddings.SentenceTransformerEmbeddingProvider(
		"test/model", device="cpu", model=FakeModel()
	)
	report = embeddings.run_embedding_pipeline(
		"all",
		chunks_dir=chunks_dir,
		output_dir=output_dir,
		config=embeddings.EmbeddingConfig(model_name="test/model", device="cpu"),
		provider=provider,
	)
	assert set(report["strategies"]) == set(embeddings.STRATEGIES)
	assert all((output_dir / f"{strategy}.npy").is_file() for strategy in embeddings.STRATEGIES)
	assert all(
		(output_dir / f"{strategy}.manifest.jsonl").is_file()
		for strategy in embeddings.STRATEGIES
	)


def test_pipeline_regenerates_when_source_chunks_change(tmp_path) -> None:
	chunks_dir = tmp_path / "chunks"
	output_dir = tmp_path / "embeddings"
	chunk_path = chunks_dir / "recursive.jsonl"
	write_chunks(chunk_path, [make_chunk(0)])
	config = embeddings.EmbeddingConfig(model_name="test/model", device="cpu")
	provider = embeddings.SentenceTransformerEmbeddingProvider(
		"test/model", device="cpu", model=FakeModel()
	)
	first = embeddings.run_embedding_pipeline(
		"recursive", chunks_dir=chunks_dir, output_dir=output_dir, config=config, provider=provider
	)
	first_fingerprint = first["strategies"]["recursive"]["artifact_fingerprint"]
	write_chunks(chunk_path, [make_chunk(0, "changed input")])
	second = embeddings.run_embedding_pipeline(
		"recursive", chunks_dir=chunks_dir, output_dir=output_dir, config=config, provider=provider
	)
	assert second["strategies"]["recursive"]["artifact_fingerprint"] != first_fingerprint
	config_changed = embeddings.EmbeddingConfig(
		model_name="test/model", device="cpu", max_input_tokens=511
	)
	third = embeddings.run_embedding_pipeline(
		"recursive",
		chunks_dir=chunks_dir,
		output_dir=output_dir,
		config=config_changed,
		provider=provider,
	)
	assert (
		third["strategies"]["recursive"]["artifact_fingerprint"]
		!= second["strategies"]["recursive"]["artifact_fingerprint"]
	)


def test_pipeline_does_not_publish_when_generation_fails(tmp_path) -> None:
	chunks_dir = tmp_path / "chunks"
	output_dir = tmp_path / "embeddings"
	write_chunks(chunks_dir / "recursive.jsonl", [make_chunk(0)])
	(output_dir).mkdir()
	old_vector = output_dir / "recursive.npy"
	old_vector.write_bytes(b"previous-artifact")
	provider = embeddings.SentenceTransformerEmbeddingProvider(
		"test/model", device="cpu", model=FakeModel(mode="raise")
	)

	with pytest.raises(OSError, match="device failed"):
		embeddings.run_embedding_pipeline(
			"recursive",
			chunks_dir=chunks_dir,
			output_dir=output_dir,
			config=embeddings.EmbeddingConfig(model_name="test/model", device="cpu"),
			provider=provider,
		)
	assert old_vector.read_bytes() == b"previous-artifact"
	assert not (output_dir / "embedding_report.json").exists()


def test_cli_passes_options_and_returns_success(monkeypatch, tmp_path) -> None:
	calls: list[tuple[str, dict[str, object], embeddings.EmbeddingConfig]] = []

	def fake_pipeline(strategy: str, **kwargs: object) -> dict[str, object]:
		calls.append((strategy, kwargs, kwargs["config"]))
		return {"strategies": {strategy: {}}, "all_validations_passed": True}

	monkeypatch.setattr(embeddings, "run_embedding_pipeline", fake_pipeline)
	status = embeddings.main([
		"--strategy", "recursive",
		"--device", "cpu",
		"--batch-size", "16",
		"--chunks-dir", str(tmp_path / "chunks"),
		"--output-dir", str(tmp_path / "out"),
	])
	assert status == 0
	assert calls[0][0] == "recursive"
	assert calls[0][2].batch_size == 16
	assert calls[0][2].device == "cpu"


def test_cli_returns_nonzero_on_pipeline_failure(monkeypatch) -> None:
	def fail(*args: object, **kwargs: object) -> dict[str, object]:
		raise ValueError("bad chunk file")

	monkeypatch.setattr(embeddings, "run_embedding_pipeline", fail)
	assert embeddings.main(["--strategy", "recursive"]) == 1
