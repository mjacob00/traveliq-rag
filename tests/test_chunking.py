"""Offline unit tests for TravelIQ document chunking."""

from __future__ import annotations

import hashlib
import json
import re

import pytest

from src.chunking import (
	ChunkingConfig,
	DOCUMENT_FIELDS,
	OUTPUT_FIELDS,
	chunk_document,
	run_chunking,
)


class FakeTokenizer:
	"""Whitespace tokenizer with stable offset mappings and two special tokens."""

	_pattern = re.compile(r"\S+")

	def __call__(self, text: str, **kwargs):
		return {"offset_mapping": [match.span() for match in self._pattern.finditer(text)]}

	def encode(self, text: str, *, add_special_tokens: bool = False):
		tokens = [match.group(0) for match in self._pattern.finditer(text)]
		return ([0, *range(1, len(tokens) + 1), 99] if add_special_tokens else list(range(len(tokens))))


@pytest.fixture
def tokenizer() -> FakeTokenizer:
	return FakeTokenizer()


def document(text: str = "one two three four five six seven eight nine ten"):
	return {
		"document_id": "yellowstone-test",
		"title": "Test page",
		"source_url": "https://www.nps.gov/yell/test.htm",
		"category": "test",
		"retrieval_timestamp": "2026-01-01T00:00:00Z",
		"content_hash": hashlib.sha256(text.encode()).hexdigest(),
		"text": text,
	}


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "section_aware"])
def test_strategies_preserve_metadata_limits_and_nonempty_content(strategy, tokenizer):
	source = document()
	config = ChunkingConfig(chunk_size=4, chunk_overlap=1, preferred_min_chunk_size=3, max_embedding_tokens=9)

	chunks = chunk_document(source, strategy, tokenizer, config)

	assert chunks
	assert all(
		{key for key in chunk if not key.startswith("_")} == set(OUTPUT_FIELDS)
		for chunk in chunks
	)
	assert {chunk["document_id"] for chunk in chunks} == {source["document_id"]}
	for chunk in chunks:
		for field in DOCUMENT_FIELDS[:-2]:
			assert chunk[field] == source[field]
		assert chunk["source_content_hash"] == source["content_hash"]
		assert chunk["text"].strip()
		assert chunk["token_count"] <= config.chunk_size
		assert chunk["embedding_token_count"] <= config.max_embedding_tokens
		assert chunk["embedding_token_count"] == len(tokenizer.encode(chunk["embedding_text"], add_special_tokens=True))


def test_fixed_sliding_window_has_configured_overlap(tokenizer):
	source = document()
	chunks = chunk_document(
		source, "fixed", tokenizer, ChunkingConfig(chunk_size=4, chunk_overlap=1, preferred_min_chunk_size=3, max_embedding_tokens=10)
	)

	assert chunks[0]["text"].split()[-1] == chunks[1]["text"].split()[0]
	assert chunks[0]["chunk_index"] == 0


def test_recursive_keeps_paragraph_boundaries(tokenizer):
	source = document("alpha beta gamma delta\n\nepsilon zeta eta theta\n\niota kappa lambda mu")
	chunks = chunk_document(
		source, "recursive", tokenizer, ChunkingConfig(chunk_size=5, chunk_overlap=0, preferred_min_chunk_size=3, max_embedding_tokens=10)
	)

	assert len(chunks) == 3
	assert [chunk["text"].strip() for chunk in chunks] == [
		"alpha beta gamma delta",
		"epsilon zeta eta theta",
		"iota kappa lambda mu",
	]


def test_section_aware_preserves_hierarchy_and_long_content(tokenizer):
	content = " ".join(f"detail{i}" for i in range(18))
	source_text = f"# Park\n\n## Winter\n\n### Safety\n\n{content}\n\n## Roads\n\nRoads are seasonal."
	source = document(source_text)
	config = ChunkingConfig(chunk_size=5, chunk_overlap=0, preferred_min_chunk_size=3, max_embedding_tokens=12)

	chunks = chunk_document(source, "section_aware", tokenizer, config)
	safety_chunks = [chunk for chunk in chunks if "### Safety" in chunk["section_path"]]
	assert safety_chunks
	assert all(chunk["section_path"] == ["# Park", "## Winter", "### Safety"] for chunk in safety_chunks)
	assert all("# Park > ## Winter > ### Safety" in chunk["embedding_text"] for chunk in safety_chunks)
	content_tokens = [
		token
		for chunk in safety_chunks
		for token in chunk["text"].split()
		if token.startswith("detail")
	]
	assert content_tokens == [f"detail{index}" for index in range(18)]


def test_ids_are_deterministic_and_configuration_sensitive(tokenizer):
	source = document()
	config = ChunkingConfig(chunk_size=4, chunk_overlap=1, preferred_min_chunk_size=3, max_embedding_tokens=10)
	first = chunk_document(source, "fixed", tokenizer, config)
	again = chunk_document(source, "fixed", tokenizer, config)
	changed = chunk_document(
		source, "fixed", tokenizer, ChunkingConfig(chunk_size=5, chunk_overlap=1, preferred_min_chunk_size=3, max_embedding_tokens=10)
	)

	assert [chunk["chunk_id"] for chunk in first] == [chunk["chunk_id"] for chunk in again]
	assert first[0]["chunk_id"] != changed[0]["chunk_id"]
	assert len({chunk["chunk_id"] for chunk in first}) == len(first)


@pytest.mark.parametrize(
	"kwargs", [
		{"chunk_size": 0},
		{"chunk_size": 4, "chunk_overlap": 4},
		{"chunk_size": 4, "chunk_overlap": -1},
		{"chunk_size": 4, "max_embedding_tokens": 0},
	],
)
def test_invalid_configuration_is_rejected(kwargs):
	with pytest.raises(ValueError):
		ChunkingConfig(**kwargs)


def test_missing_document_fields_are_rejected(tokenizer):
	source = document()
	del source["category"]
	with pytest.raises(ValueError, match="category"):
		chunk_document(source, "fixed", tokenizer)


def test_pipeline_writes_jsonl_and_metrics_for_each_strategy(tmp_path, tokenizer):
	input_dir = tmp_path / "processed"
	input_dir.mkdir()
	docs = [document(f"# Doc {index}\n\n" + "content " * 11) for index in range(2)]
	for index, source in enumerate(docs):
		source["document_id"] = f"yellowstone-{index}"
		(input_dir / f"{index}.json").write_text(json.dumps(source), encoding="utf-8")
	output_dir = tmp_path / "chunks"

	report = run_chunking(
		input_dir,
		output_dir,
		tokenizer=tokenizer,
		config=ChunkingConfig(chunk_size=4, chunk_overlap=1, preferred_min_chunk_size=3, max_embedding_tokens=12),
	)

	assert set(report["strategies"]) == {"fixed", "recursive", "section_aware", "section_aware_v2"}
	assert report["documents_loaded"] == 2
	for strategy in ("fixed", "recursive", "section_aware", "section_aware_v2"):
		rows = [json.loads(line) for line in (output_dir / f"{strategy}.jsonl").read_text().splitlines()]
		metrics = report["strategies"][strategy]
		assert {row["document_id"] for row in rows} == {doc["document_id"] for doc in docs}
		assert metrics["documents_represented"] == 2
		assert metrics["empty_chunks"] == 0
		assert metrics["duplicate_ids"] == 0
		assert metrics["embedding_limit_overruns"] == 0
	assert (output_dir / "chunking_report.json").is_file()


def test_v2_merges_adjacent_small_sections_with_shared_parent(tokenizer):
	text = (
		"## Park Areas\n\n"
		"### Canyon\n\nCanyon has accessible paths.\n\n"
		"### Madison\n\nMadison has seasonal services.\n\n"
		"### Norris\n\nNorris has a visitor center."
	)
	source = document(text)
	config = ChunkingConfig(
		chunk_size=100, chunk_overlap=0, preferred_min_chunk_size=30, max_embedding_tokens=120
	)

	chunks = chunk_document(source, "section_aware_v2", tokenizer, config)
	merged = [chunk for chunk in chunks if len(chunk["section_paths"]) > 1]

	assert merged
	assert all(path[0] == "## Park Areas" for chunk in merged for path in chunk["section_paths"])
	assert "### Canyon" in merged[0]["text"] and "### Madison" in merged[0]["text"]
	assert merged[0]["embedding_token_count"] <= config.max_embedding_tokens
	assert merged[0]["token_count"] <= config.chunk_size
	assert merged[0]["source_url"] == source["source_url"]
	assert merged[0]["source_content_hash"] == source["content_hash"]
	assert all(
		left["_source_end"] <= right["_source_start"]
		for left, right in zip(chunks, chunks[1:])
	)


def test_v2_keeps_sections_from_different_parents_separate(tokenizer):
	text = (
		"## Canyon\n\n### Facilities\n\nRestrooms and exhibits.\n\n"
		"## Madison\n\n### Facilities\n\nA seasonal visitor center."
	)
	chunks = chunk_document(
		document(text),
		"section_aware_v2",
		tokenizer,
		ChunkingConfig(chunk_size=100, chunk_overlap=0, preferred_min_chunk_size=40, max_embedding_tokens=120),
	)

	assert all(
		not ({"## Canyon", "## Madison"}.issubset(set(path)))
		for chunk in chunks
		for path in chunk["section_paths"]
	)
	assert any("## Canyon" in chunk["section_path"] for chunk in chunks)
	assert any("## Madison" in chunk["section_path"] for chunk in chunks)


def test_v2_preserves_short_sections_and_reports_source_coverage(tokenizer, tmp_path):
	text = "## Important Exception\n\nRemain open overnight."
	source = document(text)
	input_dir = tmp_path / "processed"
	input_dir.mkdir()
	(input_dir / "source.json").write_text(json.dumps(source), encoding="utf-8")
	config = ChunkingConfig(
		chunk_size=30, chunk_overlap=0, preferred_min_chunk_size=20, max_embedding_tokens=50
	)

	chunks = chunk_document(source, "section_aware_v2", tokenizer, config)
	assert len(chunks) == 1
	assert "Remain open overnight." in chunks[0]["text"]
	assert chunks[0]["title"] == source["title"]

	report = run_chunking(
		input_dir, tmp_path / "output", strategy="section_aware_v2", config=config, tokenizer=tokenizer
	)
	coverage = report["strategies"]["section_aware_v2"]["source_token_coverage"][source["document_id"]]
	assert coverage["missing_source_tokens"] == 0
	assert coverage["coverage_ratio"] == 1.0
	assert coverage["heading_prefix_tokens_excluded"] is True
	assert report["strategies"]["section_aware_v2"]["chunk_size_distribution"]["under_25"] == 1


def test_v2_ids_are_deterministic_and_use_new_strategy_name(tokenizer):
	source = document("## Parent\n\n### Child\n\nshort but meaningful content")
	config = ChunkingConfig(
		chunk_size=100, chunk_overlap=0, preferred_min_chunk_size=30, max_embedding_tokens=120
	)
	first = chunk_document(source, "section_aware_v2", tokenizer, config)
	second = chunk_document(source, "section_aware_v2", tokenizer, config)

	assert [chunk["chunk_id"] for chunk in first] == [chunk["chunk_id"] for chunk in second]
	assert all(chunk["chunking_strategy"] == "section_aware_v2" for chunk in first)
	changed = chunk_document(
		source,
		"section_aware_v2",
		tokenizer,
		ChunkingConfig(chunk_size=100, chunk_overlap=0, preferred_min_chunk_size=20, max_embedding_tokens=120),
	)
	assert first[0]["chunk_id"] != changed[0]["chunk_id"]


def test_v2_splits_oversized_sections_without_losing_content(tokenizer):
	body = " ".join(f"fact{index}" for index in range(47))
	source = document(f"## Parent\n\n### Long topic\n\n{body}")
	config = ChunkingConfig(
		chunk_size=12, chunk_overlap=0, preferred_min_chunk_size=8, max_embedding_tokens=30
	)
	chunks = chunk_document(source, "section_aware_v2", tokenizer, config)

	assert len(chunks) > 1
	assert all(chunk["token_count"] <= config.chunk_size for chunk in chunks)
	assert all(chunk["embedding_token_count"] <= config.max_embedding_tokens for chunk in chunks)
	assert [
		token for chunk in chunks for token in chunk["text"].split() if token.startswith("fact")
	] == [f"fact{index}" for index in range(47)]
	assert all(chunk["title"] == source["title"] for chunk in chunks)
