"""Offline tests for reusable BM25 lexical retrieval and its CLI."""

from __future__ import annotations

import hashlib
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest

from src import bm25_retriever as bm25


def make_chunk(
	text: str,
	chunk_id: str = "chunk-1",
	*,
	strategy: str = "recursive",
	category: str = "safety",
	chunk_index: int = 0,
) -> dict[str, Any]:
	return {
		"chunk_id": chunk_id,
		"document_id": f"document-{chunk_id}",
		"title": f"Title {chunk_id}",
		"source_url": f"https://example.test/{chunk_id}",
		"category": category,
		"retrieval_timestamp": "2026-12-16T00:00:00Z",
		"source_content_hash": "source-hash",
		"chunk_index": chunk_index,
		"chunking_strategy": strategy,
		"section_path": ["Safety", "Wildlife"],
		"section_paths": [["Safety", "Wildlife"]],
		"text": text,
		"embedding_text": f"Safety\n{text}",
		"token_count": len(text.split()),
		"embedding_token_count": len(text.split()) + 1,
		"content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
	}


def make_retriever(texts: list[str], **kwargs: Any) -> bm25.BM25Retriever:
	strategy = kwargs.get("strategy", "recursive")
	return bm25.BM25Retriever(
		[
			make_chunk(text, f"chunk-{index}", strategy=strategy, chunk_index=index)
			for index, text in enumerate(texts)
		],
		**kwargs,
	)


@pytest.mark.parametrize(
	("value", "expected"),
	[
		("Dogs, DOGS!", ["dogs", "dogs"]),
		("Dogs leashes pets areas temperatures", ["dogs", "leashes", "pets", "areas", "temperatures"]),
	],
)
def test_baseline_tokenizer_lowercases_without_normalization(value: str, expected: list[str]) -> None:
	assert bm25.tokenize(value, "baseline") == expected


def test_stopword_and_normalized_tokenizers_match_experimental_policy() -> None:
	text = "Where can I take my Dogs? Pets, leashes, areas, temperatures."
	assert bm25.tokenize(text, "stopwords") == [
		"take", "dogs", "pets", "leashes", "areas", "temperatures",
	]
	assert bm25.tokenize(text, "normalized") == [
		"take", "dog", "pet", "leash", "area", "temperature",
	]


def test_negation_and_regulatory_words_are_not_stopwords() -> None:
	tokens = bm25.tokenize("No pets are not allowed without a permit; must shall", "normalized")
	assert tokens == ["no", "pet", "not", "allowed", "without", "permit", "must", "shall"]


@pytest.mark.parametrize("strategy", ["unknown", None, 1])
def test_tokenizer_rejects_unknown_strategies(strategy: Any) -> None:
	with pytest.raises(ValueError, match="tokenizer"):
		bm25.tokenize("text", strategy)


def test_tokenizer_requires_text_string() -> None:
	with pytest.raises(ValueError, match="string"):
		bm25.tokenize(None)  # type: ignore[arg-type]


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "section_aware", "section_aware_v2"])
def test_all_chunking_strategies_are_supported(strategy: str) -> None:
	retriever = make_retriever(["Dogs wear a leash."], strategy=strategy)
	assert retriever.retrieve("Dogs leash").strategy == strategy


def test_programmatic_retriever_defaults_to_stopwords_and_allows_baseline() -> None:
	chunks = [make_chunk("Where dogs are allowed")]
	default_retriever = bm25.BM25Retriever(chunks)
	baseline_retriever = bm25.BM25Retriever(chunks, tokenizer_strategy="baseline")
	assert default_retriever.tokenizer_strategy == "stopwords"
	assert default_retriever.retrieve("where dogs").results[0].matched_terms == ("dogs",)
	assert baseline_retriever.tokenizer_strategy == "baseline"
	assert baseline_retriever.retrieve("where dogs").results[0].matched_terms == ("dogs", "where")


def test_exact_match_returns_original_text_and_provenance() -> None:
	chunk = make_chunk("Dogs must be restrained on a leash.", "source-chunk")
	response = bm25.BM25Retriever([chunk]).retrieve("Dogs leash")
	result = response.results[0]
	assert result.chunk_id == "source-chunk"
	assert result.text == chunk["text"]
	assert result.metadata["document_id"] == chunk["document_id"]
	assert result.metadata["source_url"] == chunk["source_url"]
	assert result.metadata["section_path"] == ("Safety", "Wildlife")
	assert "embedding_text" not in result.metadata
	assert result.matched_terms == ("dogs", "leash")
	assert result.rank == 1
	assert result.bm25_score != getattr(result, "cosine_similarity", None)
	with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
		result.rank = 4  # type: ignore[misc]
	with pytest.raises(TypeError):
		result.metadata["category"] = "planning"  # type: ignore[index]


def test_no_matches_and_all_stop_word_queries_return_empty_results() -> None:
	retriever = make_retriever(["Dogs wear a leash."], tokenizer_strategy="stopwords")
	assert retriever.retrieve("quantum computing").results == ()
	response = retriever.retrieve("where can I")
	assert response.results == ()
	assert response.telemetry.candidate_count == 0


def test_empty_tokenized_documents_are_retained_without_bm25_failure() -> None:
	chunks = [make_chunk("the and is", "empty"), make_chunk("Dogs wear leash", "usable")]
	retriever = bm25.BM25Retriever(chunks, tokenizer_strategy="stopwords")
	assert len(retriever._chunks) == 2
	assert retriever.retrieve("dogs").results[0].chunk_id == "usable"


def test_entirely_empty_tokenized_corpus_is_safe() -> None:
	retriever = bm25.BM25Retriever(
		[make_chunk("the and is", "empty")], tokenizer_strategy="stopwords"
	)
	assert retriever.retrieve("where can I").results == ()


@pytest.mark.parametrize("chunks", [[], (), None])
def test_empty_or_invalid_corpus_is_rejected(chunks: Any) -> None:
	with pytest.raises(ValueError, match="non-empty"):
		bm25.BM25Retriever(chunks)


def test_missing_metadata_duplicate_ids_and_strategy_mismatch_are_rejected() -> None:
	chunk = make_chunk("Dogs wear leash")
	missing = dict(chunk)
	del missing["source_url"]
	with pytest.raises(ValueError, match="source_url"):
		bm25.BM25Retriever([missing])
	with pytest.raises(ValueError, match="Duplicate chunk ID"):
		bm25.BM25Retriever([chunk, dict(chunk)])
	with pytest.raises(ValueError, match="does not match"):
		bm25.BM25Retriever([make_chunk("Dogs", strategy="fixed")], strategy="recursive")


@pytest.mark.parametrize(
	("field", "value"),
	[
		("text", "  "),
		("chunk_id", " "),
		("chunk_index", True),
		("section_path", "not-a-list"),
		("section_paths", ["not-a-path"]),
		("content_hash", "bad-hash"),
	],
)
def test_invalid_chunk_data_and_integrity_are_rejected(field: str, value: Any) -> None:
	chunk = make_chunk("Dogs wear leash")
	chunk[field] = value
	with pytest.raises(ValueError):
		bm25.BM25Retriever([chunk])


@pytest.mark.parametrize("strategy", ["other", ""])
def test_unknown_chunk_strategy_is_rejected(strategy: str) -> None:
	with pytest.raises(ValueError, match="Unknown chunking"):
		bm25.BM25Retriever([make_chunk("Dogs", strategy="recursive")], strategy=strategy)


@pytest.mark.parametrize("value", [0, -1, True, float("nan"), float("inf"), "1"])
def test_invalid_k1_is_rejected(value: Any) -> None:
	with pytest.raises(ValueError, match="k1"):
		make_retriever(["Dogs"], k1=value)


@pytest.mark.parametrize("value", [-0.1, 1.1, True, float("nan"), "0.5"])
def test_invalid_b_is_rejected(value: Any) -> None:
	with pytest.raises(ValueError, match="b must"):
		make_retriever(["Dogs"], b=value)


@pytest.mark.parametrize("value", [0, -1, 51, True, 2.5])
def test_invalid_max_top_k_is_rejected(value: Any) -> None:
	with pytest.raises(ValueError, match="max_top_k"):
		make_retriever(["Dogs"], max_top_k=value)


@pytest.mark.parametrize("value", [0, -1, 51, True, 1.5, "2"])
def test_invalid_request_top_k_is_rejected(value: Any) -> None:
	with pytest.raises(ValueError, match="top_k"):
		make_retriever(["Dogs"]).retrieve("Dogs", top_k=value)


@pytest.mark.parametrize("query", ["", "  ", None, 12])
def test_invalid_query_is_rejected(query: Any) -> None:
	with pytest.raises(ValueError, match="query"):
		make_retriever(["Dogs"]).retrieve(query)


def test_metadata_filters_run_before_top_k_using_global_bm25_statistics() -> None:
	chunks = [
		make_chunk("Dogs leash", "planning", category="planning"),
		make_chunk("Dogs leash leash leash", "safety", category="safety"),
		make_chunk("Dogs", "other", category="safety"),
	]
	retriever = bm25.BM25Retriever(chunks)
	response = retriever.retrieve("dogs leash", top_k=1, where={"category": "safety"})
	assert response.results[0].metadata["category"] == "safety"
	assert response.telemetry.candidate_count == 2
	filtered_first = retriever.retrieve("dogs leash", top_k=1, where={"category": "planning"})
	assert [result.chunk_id for result in filtered_first.results] == ["planning"]


def test_metadata_filter_logical_and_comparison_operators() -> None:
	chunks = [
		make_chunk("Dogs leash", "first", category="safety", chunk_index=1),
		make_chunk("Dogs leash", "second", category="planning", chunk_index=2),
	]
	retriever = bm25.BM25Retriever(chunks)
	response = retriever.retrieve(
		"dogs leash",
		where={"$and": [{"chunk_index": {"$gte": 2}}, {"category": {"$in": ["planning"]}}]},
	)
	assert [result.chunk_id for result in response.results] == ["second"]
	assert retriever.retrieve("dogs leash", where={"$or": [{"category": "absent"}, {"chunk_index": {"$gt": 1}}]}).results[0].chunk_id == "second"
	assert retriever.retrieve("dogs leash", where={"category": {"$ne": "safety"}}).results[0].chunk_id == "second"
	assert retriever.retrieve("dogs leash", where={"category": {"$eq": "safety"}}).results[0].chunk_id == "first"
	assert retriever.retrieve("dogs leash", where={"category": {"$nin": ["safety"]}}).results[0].chunk_id == "second"
	assert retriever.retrieve("dogs leash", where={"chunk_index": {"$lt": 2}}).results[0].chunk_id == "first"
	assert retriever.retrieve("dogs leash", where={"chunk_index": {"$lte": 1}}).results[0].chunk_id == "first"


@pytest.mark.parametrize(
	"where",
	[
		{},
		{"unknown": "x"},
		{"$not": {"category": "safety"}},
		{"category": {"$contains": "safe"}},
		{"category": {"$eq": "safety", "$ne": "planning"}},
		{"category": ["safety"]},
		{"$and": []},
		{"$or": ["bad"]},
		{"category": {"$in": []}},
		{"category": {"$eq": {"nested": "value"}}},
		{"category": {"$in": ["safety", {"nested": "value"}]}},
	],
)
def test_unsupported_or_malformed_filters_are_rejected(where: Any) -> None:
	with pytest.raises(ValueError):
		make_retriever(["Dogs leash"]).retrieve("dogs", where=where)


def test_non_numeric_comparison_fails_closed() -> None:
	with pytest.raises(ValueError, match="Invalid comparison"):
		make_retriever(["Dogs leash"]).retrieve("dogs", where={"title": {"$gt": "A"}})


def test_equal_scores_have_stable_source_order_tie_breaking() -> None:
	retriever = make_retriever(["Dogs leash", "Dogs leash", "Dogs leash"])
	assert [result.chunk_id for result in retriever.retrieve("dogs leash", top_k=3).results] == [
		"chunk-0", "chunk-1", "chunk-2",
	]


def test_documents_with_lexical_overlap_are_retained_for_nonpositive_scores() -> None:
	retriever = make_retriever(["dogs leash", "dogs leash", "dogs leash"])
	response = retriever.retrieve("dogs", top_k=3)
	assert len(response.results) == 3
	assert all("dogs" in result.matched_terms for result in response.results)
	assert all(result.bm25_score <= 0 for result in response.results)


def test_repeated_queries_reuse_single_index(monkeypatch: pytest.MonkeyPatch) -> None:
	original = bm25.BM25Okapi
	calls = 0

	def counting_index(*args: Any, **kwargs: Any) -> Any:
		nonlocal calls
		calls += 1
		return original(*args, **kwargs)

	monkeypatch.setattr(bm25, "BM25Okapi", counting_index)
	retriever = make_retriever(["Dogs leash", "Pets are allowed"])
	assert calls == 1
	retriever.retrieve("dogs")
	retriever.retrieve("leash")
	assert calls == 1


def test_telemetry_reports_all_latencies_and_counts() -> None:
	response = make_retriever(["Dogs leash", "Dogs collar"]).retrieve("dogs", top_k=1)
	telemetry = response.telemetry
	assert telemetry.initialization_ms >= 0
	assert telemetry.tokenization_ms >= 0
	assert telemetry.search_ms >= 0
	assert telemetry.total_ms >= 0
	assert telemetry.candidate_count == 2
	assert telemetry.requested_top_k == 1
	assert telemetry.returned_count == 1


def test_jsonl_loader_validates_records_and_json_errors(tmp_path: Path) -> None:
	path = tmp_path / "chunks.jsonl"
	path.write_text(json.dumps(make_chunk("Dogs leash")) + "\n", encoding="utf-8")
	assert bm25.BM25Retriever.from_jsonl(path).retrieve("dogs").results
	path.write_text("{bad json}\n", encoding="utf-8")
	with pytest.raises(ValueError, match="Invalid JSON"):
		bm25.BM25Retriever.from_jsonl(path)
	path.write_text("[]\n", encoding="utf-8")
	with pytest.raises(ValueError, match="must be a JSON object"):
		bm25.BM25Retriever.from_jsonl(path)
	path.write_text("", encoding="utf-8")
	with pytest.raises(ValueError, match="non-empty"):
		bm25.BM25Retriever.from_jsonl(path)


def test_json_output_is_serializable_and_contains_lexical_fields() -> None:
	response = make_retriever(["Dogs wear leash"]).retrieve("dogs")
	payload = bm25._response_to_json(response)
	encoded = json.dumps(payload)
	decoded = json.loads(encoded)
	assert decoded["results"][0]["bm25_score"] == response.results[0].bm25_score
	assert decoded["results"][0]["matched_terms"] == ["dogs"]
	assert "cosine_similarity" not in decoded["results"][0]


def test_cli_json_stdout_and_stderr_separation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
	chunks_dir = tmp_path / "chunks"
	chunks_dir.mkdir()
	(chunks_dir / "recursive.jsonl").write_text(
		json.dumps(make_chunk("Dogs must be restrained on a leash.")) + "\n",
		encoding="utf-8",
	)
	monkeypatch.setattr(bm25, "DEFAULT_CHUNKS_DIR", chunks_dir)
	assert bm25.main(["--query", "Dogs leash", "--tokenizer", "normalized", "--json"]) == 0
	captured = capsys.readouterr()
	payload = json.loads(captured.out)
	assert payload["results"][0]["chunk_id"] == "chunk-1"
	assert payload["tokenizer_strategy"] == "normalized"
	assert captured.err == ""


def test_cli_defaults_to_stopwords(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
	chunks_dir = tmp_path / "chunks"
	chunks_dir.mkdir()
	(chunks_dir / "recursive.jsonl").write_text(
		json.dumps(make_chunk("Where dogs are allowed")) + "\n",
		encoding="utf-8",
	)
	monkeypatch.setattr(bm25, "DEFAULT_CHUNKS_DIR", chunks_dir)
	assert bm25.main(["--query", "where dogs", "--json"]) == 0
	payload = json.loads(capsys.readouterr().out)
	assert payload["tokenizer_strategy"] == "stopwords"
	assert payload["results"][0]["matched_terms"] == ["dogs"]


def test_cli_nonzero_runtime_error_uses_stderr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
	monkeypatch.setattr(bm25, "DEFAULT_CHUNKS_DIR", tmp_path)
	assert bm25.main(["--query", "Dogs", "--json"]) == 1
	captured = capsys.readouterr()
	assert captured.out == ""
	assert "BM25 retrieval error" in captured.err


@pytest.mark.parametrize(
	"args",
	[
		["--query", " ", "--json"],
		["--query", "Dogs", "--top-k", "0"],
		["--query", "Dogs", "--top-k", "51"],
		["--query", "Dogs", "--k1", "nan"],
		["--query", "Dogs", "--b", "1.1"],
		["--query", "Dogs", "--where-json", "[]"],
	],
)
def test_cli_invalid_input_exits_nonzero(args: list[str]) -> None:
	with pytest.raises(SystemExit) as exc_info:
		bm25.main(args)
	assert exc_info.value.code == 2


def test_cli_rejects_unsupported_filter_expression(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	chunks_dir = tmp_path / "chunks"
	chunks_dir.mkdir()
	(chunks_dir / "recursive.jsonl").write_text(
		json.dumps(make_chunk("Dogs leash")) + "\n", encoding="utf-8"
	)
	monkeypatch.setattr(bm25, "DEFAULT_CHUNKS_DIR", chunks_dir)
	with pytest.raises(SystemExit) as exc_info:
		bm25.main(["--query", "Dogs", "--where-json", '{"$not":{"category":"safety"}}'])
	assert exc_info.value.code == 2
