"""Token-aware chunking for validated TravelIQ processed documents.

The module is intentionally independent of ingestion and embedding. Chunk text
is sliced from the original document using tokenizer offsets, while Markdown
heading context is added only to the embedding input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from transformers import AutoTokenizer


LOGGER = logging.getLogger(__name__)
TOKENIZER_NAME = "BAAI/bge-small-en-v1.5"
STRATEGIES = ("fixed", "recursive", "section_aware", "section_aware_v2")
DOCUMENT_FIELDS = (
	"document_id",
	"title",
	"source_url",
	"category",
	"retrieval_timestamp",
	"content_hash",
	"text",
)
OUTPUT_FIELDS = (
	"chunk_id",
	"document_id",
	"title",
	"source_url",
	"category",
	"retrieval_timestamp",
	"source_content_hash",
	"chunk_index",
	"chunking_strategy",
	"section_path",
	"section_paths",
	"text",
	"embedding_text",
	"token_count",
	"embedding_token_count",
	"content_hash",
)
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


class Tokenizer(Protocol):
	"""Minimal tokenizer interface required by the chunker."""

	def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]: ...

	def encode(self, text: str, **kwargs: Any) -> list[int]: ...


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
	"""Configuration shared by all chunking strategies."""

	chunk_size: int = 400
	chunk_overlap: int = 60
	preferred_min_chunk_size: int = 100
	max_embedding_tokens: int = 512
	tokenizer_name: str = TOKENIZER_NAME

	def __post_init__(self) -> None:
		if self.chunk_size < 1:
			raise ValueError("chunk_size must be greater than zero")
		if self.chunk_overlap < 0:
			raise ValueError("chunk_overlap cannot be negative")
		if self.chunk_overlap >= self.chunk_size:
			raise ValueError("chunk_overlap must be smaller than chunk_size")
		if self.preferred_min_chunk_size < 1:
			raise ValueError("preferred_min_chunk_size must be greater than zero")
		if self.preferred_min_chunk_size > self.chunk_size:
			raise ValueError("preferred_min_chunk_size cannot exceed chunk_size")
		if self.max_embedding_tokens < 1:
			raise ValueError("max_embedding_tokens must be greater than zero")


@dataclass(frozen=True, slots=True)
class TextSpan:
	"""A half-open character range in a source document."""

	start: int
	end: int
	section_path: tuple[str, ...] = ()
	section_paths: tuple[tuple[str, ...], ...] = ()
	preserved_ranges: tuple[tuple[int, int], ...] = ()


def load_tokenizer(model_name: str = TOKENIZER_NAME) -> Tokenizer:
	"""Load a Hugging Face tokenizer without importing a model framework."""

	return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def _token_offsets(tokenizer: Tokenizer, text: str) -> list[tuple[int, int]]:
	"""Return source character offsets for tokens, excluding special tokens."""

	if not text:
		return []
	encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
	offsets = encoded.get("offset_mapping")
	if offsets is None:
		raise ValueError("The configured tokenizer must return offset_mapping")
	return [(int(start), int(end)) for start, end in offsets if end > start]


def _token_count(tokenizer: Tokenizer, text: str, *, special_tokens: bool = False) -> int:
	"""Count tokenizer IDs, explicitly including special tokens when requested."""

	return len(tokenizer.encode(text, add_special_tokens=special_tokens))


def _span_from_tokens(
	text: str,
	offsets: list[tuple[int, int]],
	first: int,
	stop: int,
	section_path: tuple[str, ...] = (),
) -> TextSpan:
	"""Map a non-empty token interval to a lossless character span."""

	start = 0 if first == 0 else offsets[first][0]
	end = len(text) if stop == len(offsets) else offsets[stop][0]
	return TextSpan(start, end, section_path)


def _fixed_spans(
	text: str, tokenizer: Tokenizer, config: ChunkingConfig
) -> list[TextSpan]:
	"""Create fixed-size sliding windows from tokenizer offsets."""

	offsets = _token_offsets(tokenizer, text)
	if not offsets:
		return []
	step = config.chunk_size - config.chunk_overlap
	spans: list[TextSpan] = []
	for first in range(0, len(offsets), step):
		stop = min(first + config.chunk_size, len(offsets))
		spans.append(_span_from_tokens(text, offsets, first, stop))
		if stop == len(offsets):
			break
	return spans


def _recursive_spans(
	text: str,
	tokenizer: Tokenizer,
	config: ChunkingConfig,
	section_path: tuple[str, ...] = (),
) -> list[TextSpan]:
	"""Prefer paragraph/line/sentence boundaries, falling back to token cuts.

	Token offsets are the hard limit; separator selection only moves a cut
	earlier within the current token budget and therefore cannot overrun it.
	"""

	offsets = _token_offsets(tokenizer, text)
	if not offsets:
		return []

	spans: list[TextSpan] = []
	cursor = 0
	overlap = config.chunk_overlap
	separators = ("\n\n", "\n", ". ", "? ", "! ", "; ", " ")
	while cursor < len(offsets):
		hard_stop = min(cursor + config.chunk_size, len(offsets))
		stop = hard_stop
		if hard_stop < len(offsets):
			hard_char = offsets[hard_stop][0]
			earliest = cursor + max(1, config.chunk_size // 2)
			for separator in separators:
				boundary = text.rfind(separator, offsets[earliest - 1][0], hard_char)
				if boundary >= 0:
					boundary += len(separator)
					candidates = [
						index
						for index in range(earliest, hard_stop + 1)
						if offsets[index - 1][1] <= boundary
					]
					candidate = max(candidates, default=None)
					if candidate is not None and candidate > cursor:
						stop = candidate
						break
		spans.append(_span_from_tokens(text, offsets, cursor, stop, section_path))
		if stop == len(offsets):
			break
		cursor = max(cursor + 1, stop - overlap)
	return spans


def _section_spans(text: str, tokenizer: Tokenizer, config: ChunkingConfig) -> list[TextSpan]:
	"""Split Markdown into ordered heading scopes and recursively sized spans."""

	lines = text.splitlines(keepends=True)
	if not lines:
		return []

	sections: list[TextSpan] = []
	headings: list[tuple[int, str]] = []
	char_offset = 0
	section_start = 0
	path: tuple[str, ...] = ()
	for line in lines:
		match = _HEADING.match(line.rstrip("\r\n"))
		if match:
			if char_offset > section_start:
				sections.append(TextSpan(section_start, char_offset, path))
			level = len(match.group(1))
			heading = match.group(0).strip()
			while headings and headings[-1][0] >= level:
				headings.pop()
			headings.append((level, heading))
			path = tuple(item[1] for item in headings)
			section_start = char_offset
		char_offset += len(line)
	if section_start < len(text):
		sections.append(TextSpan(section_start, len(text), path))

	result: list[TextSpan] = []
	for section in sections:
		section_text = text[section.start:section.end]
		for relative in _recursive_spans(section_text, tokenizer, config, section.section_path):
			result.append(
				TextSpan(section.start + relative.start, section.start + relative.end,
						 section.section_path)
			)
	return result


def _markdown_sections(text: str) -> list[TextSpan]:
	"""Return contiguous Markdown heading scopes with their full hierarchy."""

	sections: list[TextSpan] = []
	headings: list[tuple[int, str]] = []
	char_offset = 0
	section_start = 0
	path: tuple[str, ...] = ()
	for line in text.splitlines(keepends=True):
		match = _HEADING.match(line.rstrip("\r\n"))
		if match:
			if char_offset > section_start:
				sections.append(TextSpan(section_start, char_offset, path))
			level = len(match.group(1))
			heading = match.group(0).strip()
			while headings and headings[-1][0] >= level:
				headings.pop()
			headings.append((level, heading))
			path = tuple(item[1] for item in headings)
			section_start = char_offset
		char_offset += len(line)
	if section_start < len(text):
		sections.append(TextSpan(section_start, len(text), path))
	return sections


def _section_aware_v2_spans(
	text: str,
	title: str,
	tokenizer: Tokenizer,
	config: ChunkingConfig,
) -> list[TextSpan]:
	"""Merge small adjacent sibling sections, then split oversized scopes.

	Root-level headings use the document title as their implicit shared parent.
	An explicit Markdown parent takes precedence. Candidate sections must be
	adjacent siblings, individually below the soft minimum, and fit both hard
	content and complete embedding budgets when grouped. Short or otherwise
	unmergeable sections are retained as-is.
	"""

	sections = _markdown_sections(text)
	if not sections:
		return []

	def parent_for(section: TextSpan) -> tuple[str, ...]:
		if len(section.section_path) > 1:
			return section.section_path[:-1]
		if section.section_path:
			return (f"# {title}",)
		return ()

	groups: list[list[TextSpan]] = []
	index = 0
	while index < len(sections):
		first = sections[index]
		first_text = text[first.start:first.end]
		first_tokens = _token_count(tokenizer, first_text)
		group = [first]
		group_parent = parent_for(first)
		if group_parent and first_tokens < config.preferred_min_chunk_size:
			while index + 1 < len(sections):
				candidate = sections[index + 1]
				if parent_for(candidate) != group_parent:
					break
				trial = [*group, candidate]
				start, end = trial[0].start, trial[-1].end
				combined = text[start:end]
				paths = tuple(dict.fromkeys(item.section_path for item in trial if item.section_path))
				trial_span = TextSpan(start, end, group_parent, paths)
				if _token_count(tokenizer, combined) > config.chunk_size:
					break
				if _token_count(
					tokenizer,
					_embedding_text_for_span(trial_span, combined),
					special_tokens=True,
				) > config.max_embedding_tokens:
					break
				group.append(candidate)
				index += 1
				if _token_count(tokenizer, combined) >= config.preferred_min_chunk_size:
					break
		groups.append(group)
		index += 1

	result: list[TextSpan] = []
	no_overlap_config = ChunkingConfig(
		chunk_size=config.chunk_size,
		chunk_overlap=0,
		preferred_min_chunk_size=config.preferred_min_chunk_size,
		max_embedding_tokens=config.max_embedding_tokens,
		tokenizer_name=config.tokenizer_name,
	)
	for group in groups:
		start, end = group[0].start, group[-1].end
		paths = tuple(dict.fromkeys(item.section_path for item in group if item.section_path))
		parent = parent_for(group[0]) if len(group) > 1 else group[0].section_path
		group_text = text[start:end]
		if _token_count(tokenizer, group_text) <= config.chunk_size:
			spans = [TextSpan(start, end, parent, paths)]
		else:
			spans = [
				TextSpan(start + span.start, start + span.end, parent, paths)
				for span in _recursive_spans(group_text, tokenizer, no_overlap_config, parent)
			]
		result.extend(spans)
	return result


def _embedding_text(section_path: tuple[str, ...], text: str) -> str:
	"""Prefix chunk content with its complete Markdown heading hierarchy."""

	if not section_path:
		return text
	return f"{' > '.join(section_path)}\n\n{text}"


def _embedding_text_for_span(span: TextSpan, text: str) -> str:
	"""Build contextual input without losing any merged section headings."""

	if not span.section_paths:
		return _embedding_text(span.section_path, text)
	paths = span.section_paths
	context = "\n".join(" > ".join(path) for path in paths)
	if span.section_path and all(path[:len(span.section_path)] != span.section_path for path in paths):
		context = f"{' > '.join(span.section_path)}\n{context}"
	return f"{context}\n\n{text}" if context else text


def _fit_embedding_budget(
	source_text: str,
	spans: list[TextSpan],
	tokenizer: Tokenizer,
	config: ChunkingConfig,
) -> list[TextSpan]:
	"""Subdivide spans until full embedding inputs (including specials) fit."""

	fitted: list[TextSpan] = []
	pending = list(spans)
	while pending:
		span = pending.pop(0)
		content = source_text[span.start:span.end]
		full_input = _embedding_text_for_span(span, content)
		if (
			_token_count(tokenizer, content) <= config.chunk_size
			and _token_count(tokenizer, full_input, special_tokens=True)
			<= config.max_embedding_tokens
		):
			fitted.append(span)
			continue

		offsets = _token_offsets(tokenizer, content)
		if len(offsets) < 2:
			raise ValueError(
				"Heading context and special tokens exceed max_embedding_tokens; "
				"increase the limit or shorten the document heading"
			)
		midpoint = max(1, min(len(offsets) - 1, config.chunk_size // 2))
		cut = offsets[midpoint][0]
		if cut <= 0 or cut >= len(content):
			cut = offsets[len(offsets) // 2][0]
		if cut <= 0 or cut >= len(content):
			raise ValueError("Unable to subdivide an over-limit chunk without losing text")
		left = TextSpan(
			span.start, span.start + cut, span.section_path, span.section_paths,
			span.preserved_ranges,
		)
		right = TextSpan(
			span.start + cut, span.end, span.section_path, span.section_paths,
			span.preserved_ranges,
		)
		pending[0:0] = [left, right]
	return fitted


def _chunk_id(
	document: dict[str, Any], strategy: str, config: ChunkingConfig, index: int
) -> str:
	"""Build a stable content-addressed ID from identity, config, and position."""

	identity = {
		"document_id": document["document_id"],
		"source_content_hash": document["content_hash"],
		"strategy": strategy,
		"chunk_size": config.chunk_size,
		"chunk_overlap": config.chunk_overlap,
		"preferred_min_chunk_size": config.preferred_min_chunk_size,
		"max_embedding_tokens": config.max_embedding_tokens,
		"tokenizer_name": config.tokenizer_name,
		"chunk_index": index,
	}
	serialized = json.dumps(identity, sort_keys=True, separators=(",", ":"))
	return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def chunk_document(
	document: dict[str, Any],
	strategy: str,
	tokenizer: Tokenizer,
	config: ChunkingConfig | None = None,
) -> list[dict[str, Any]]:
	"""Chunk one processed document using the selected strategy."""

	config = config or ChunkingConfig()
	if strategy not in STRATEGIES:
		raise ValueError(f"Unknown chunking strategy: {strategy}")
	missing = [field for field in DOCUMENT_FIELDS if field not in document]
	if missing:
		raise ValueError(f"Processed document is missing fields: {', '.join(missing)}")
	if not isinstance(document["text"], str) or not document["text"]:
		raise ValueError(f"Document {document['document_id']} has empty text")

	text = document["text"]
	if strategy == "fixed":
		spans = _fixed_spans(text, tokenizer, config)
	elif strategy == "recursive":
		spans = _recursive_spans(text, tokenizer, config)
	elif strategy == "section_aware":
		spans = _section_spans(text, tokenizer, config)
	else:
		spans = _section_aware_v2_spans(text, document["title"], tokenizer, config)
	spans = _fit_embedding_budget(text, spans, tokenizer, config)

	chunks: list[dict[str, Any]] = []
	for index, span in enumerate(spans):
		content = text[span.start:span.end]
		embedding_text = _embedding_text_for_span(span, content)
		token_count = _token_count(tokenizer, content)
		embedding_token_count = _token_count(tokenizer, embedding_text, special_tokens=True)
		if not content.strip():
			continue
		if token_count > config.chunk_size:
			raise ValueError(f"Chunk content exceeds chunk_size for {document['document_id']}")
		if embedding_token_count > config.max_embedding_tokens:
			raise ValueError(f"Embedding input exceeds limit for {document['document_id']}")
		chunk: dict[str, Any] = {
			"chunk_id": _chunk_id(document, strategy, config, index),
			"document_id": document["document_id"],
			"title": document["title"],
			"source_url": document["source_url"],
			"category": document["category"],
			"retrieval_timestamp": document["retrieval_timestamp"],
			"source_content_hash": document["content_hash"],
			"chunk_index": index,
			"chunking_strategy": strategy,
			"section_path": list(span.section_path),
			"section_paths": [list(path) for path in span.section_paths]
			if span.section_paths
			else ([list(span.section_path)] if span.section_path else []),
			"text": content,
			"embedding_text": embedding_text,
			"token_count": token_count,
			"embedding_token_count": embedding_token_count,
			"content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest(),
			"_source_start": span.start,
			"_source_end": span.end,
		}
		chunks.append(chunk)
	return chunks


def load_documents(input_dir: Path | str) -> list[dict[str, Any]]:
	"""Load and validate JSON processed documents from a directory."""

	directory = Path(input_dir)
	if not directory.is_dir():
		raise FileNotFoundError(f"Processed document directory not found: {directory}")
	documents: list[dict[str, Any]] = []
	seen_ids: set[str] = set()
	for path in sorted(directory.glob("*.json")):
		try:
			document = json.loads(path.read_text(encoding="utf-8"))
		except (OSError, json.JSONDecodeError) as exc:
			raise ValueError(f"Unable to read processed document {path}: {exc}") from exc
		if not isinstance(document, dict):
			raise ValueError(f"Processed document must be a JSON object: {path}")
		missing = [field for field in DOCUMENT_FIELDS if field not in document]
		if missing:
			raise ValueError(f"{path.name} is missing required fields: {', '.join(missing)}")
		document_id = document["document_id"]
		if document_id in seen_ids:
			raise ValueError(f"Duplicate processed document_id: {document_id}")
		seen_ids.add(document_id)
		documents.append(document)
	if not documents:
		raise ValueError(f"No processed JSON documents found in {directory}")
	return documents


def _strategy_metrics(
	chunks: list[dict[str, Any]],
	documents: list[dict[str, Any]],
	duration_seconds: float,
	max_embedding_tokens: int,
	tokenizer: Tokenizer,
) -> dict[str, Any]:
	"""Summarize chunk quality and size for one strategy."""

	token_counts = [chunk["token_count"] for chunk in chunks]
	chunks_per_source = {
		document["document_id"]: sum(
			chunk["document_id"] == document["document_id"] for chunk in chunks
		)
		for document in documents
	}
	ids = [chunk["chunk_id"] for chunk in chunks]
	content_hashes = [chunk["content_hash"] for chunk in chunks]
	duplicates: dict[str, list[dict[str, Any]]] = {}
	for chunk in chunks:
		duplicates.setdefault(chunk["content_hash"], []).append(chunk)
	duplicate_groups: list[dict[str, Any]] = []
	doc_by_id = {document["document_id"]: document for document in documents}
	for content_hash, group in duplicates.items():
		if len(group) < 2:
			continue
		text = group[0]["text"]
		document_ids = sorted({chunk["document_id"] for chunk in group})
		source_occurrences = max(
			(doc_by_id[document_id]["text"].count(text) for document_id in document_ids),
			default=0,
		)
		if not text.strip() or not re.sub(r"(?m)^\s*#{1,6}\s+.*$", "", text).strip():
			classification = "repeated_heading_template"
		elif len(document_ids) > 1:
			classification = "shared_cross_document_source_text"
		elif source_occurrences > 1:
			classification = "verbatim_repetition_in_source"
		else:
			classification = "duplicate_chunk_generation_artifact"
		duplicate_groups.append({
			"content_hash": content_hash,
			"occurrences": len(group),
			"document_ids": document_ids,
			"source_occurrences": source_occurrences,
			"classification": classification,
			"text_sample": text[:240],
		})

	distribution = {
		"under_25": sum(count < 25 for count in token_counts),
		"25_to_49": sum(25 <= count < 50 for count in token_counts),
		"50_to_99": sum(50 <= count < 100 for count in token_counts),
		"100_to_199": sum(100 <= count < 200 for count in token_counts),
		"200_plus": sum(count >= 200 for count in token_counts),
	}
	coverage: dict[str, Any] = {}
	for document in documents:
		document_id = document["document_id"]
		offsets = _token_offsets(tokenizer, document["text"])
		document_chunks = [chunk for chunk in chunks if chunk["document_id"] == document_id]
		covered = {
			index
			for index, (start, end) in enumerate(offsets)
			if any(chunk["_source_start"] <= start and end <= chunk["_source_end"] for chunk in document_chunks)
		}
		with_overlap = sum(
			sum(
				chunk["_source_start"] <= start and end <= chunk["_source_end"]
				for chunk in document_chunks
			)
			for start, end in offsets
		)
		coverage[document_id] = {
			"source_token_count": len(offsets),
			"unique_source_tokens_covered": len(covered),
			"missing_source_tokens": len(offsets) - len(covered),
			"coverage_ratio": len(covered) / len(offsets) if offsets else 1.0,
			"overlap_token_occurrences": with_overlap - len(covered),
			"heading_prefix_tokens_excluded": True,
		}
	all_source_tokens = sum(row["source_token_count"] for row in coverage.values())
	all_covered = sum(row["unique_source_tokens_covered"] for row in coverage.values())
	return {
		"documents_represented": len({chunk["document_id"] for chunk in chunks}),
		"chunk_total": len(chunks),
		"min_token_count": min(token_counts, default=0),
		"max_token_count": max(token_counts, default=0),
		"mean_token_count": statistics.fmean(token_counts) if token_counts else 0,
		"median_token_count": statistics.median(token_counts) if token_counts else 0,
		"total_content_tokens": sum(token_counts),
		"empty_chunks": sum(not chunk["text"].strip() for chunk in chunks),
		"duplicate_ids": len(ids) - len(set(ids)),
		"duplicate_content_count": len(content_hashes) - len(set(content_hashes)),
		"duplicate_content_groups": duplicate_groups,
		"chunk_size_distribution": distribution,
		"source_token_coverage": coverage,
		"source_token_coverage_summary": {
			"source_tokens": all_source_tokens,
			"unique_source_tokens_covered": all_covered,
			"missing_source_tokens": all_source_tokens - all_covered,
			"coverage_ratio": all_covered / all_source_tokens if all_source_tokens else 1.0,
			"heading_prefixes_excluded_from_source_coverage": True,
		},
		"embedding_limit_overruns": sum(
			chunk["embedding_token_count"] > max_embedding_tokens for chunk in chunks
		),
		"chunks_per_source": chunks_per_source,
		"duration_seconds": round(duration_seconds, 6),
	}


def run_chunking(
	input_dir: Path | str = Path("data/processed"),
	output_dir: Path | str = Path("data/chunks"),
	*,
	strategy: str = "all",
	config: ChunkingConfig | None = None,
	tokenizer: Tokenizer | None = None,
) -> dict[str, Any]:
	"""Run one or all strategies and write JSONL chunks plus a report."""

	config = config or ChunkingConfig()
	selected = STRATEGIES if strategy == "all" else (strategy,)
	if strategy != "all" and strategy not in STRATEGIES:
		raise ValueError(f"Unknown chunking strategy: {strategy}")
	documents = load_documents(input_dir)
	tokenizer = tokenizer or load_tokenizer(config.tokenizer_name)
	destination = Path(output_dir)
	destination.mkdir(parents=True, exist_ok=True)
	report: dict[str, Any] = {
		"config": asdict(config),
		"documents_loaded": len(documents),
		"strategies": {},
	}

	for selected_strategy in selected:
		started = time.perf_counter()
		chunks = [
			chunk
			for document in documents
			for chunk in chunk_document(document, selected_strategy, tokenizer, config)
		]
		duration = time.perf_counter() - started
		output_path = destination / f"{selected_strategy}.jsonl"
		metrics = _strategy_metrics(
			chunks, documents, duration, config.max_embedding_tokens, tokenizer
		)
		metrics["output_file"] = output_path.name
		report["strategies"][selected_strategy] = metrics
		with output_path.open("w", encoding="utf-8") as output_file:
			for chunk in chunks:
				public_chunk = {key: value for key, value in chunk.items() if not key.startswith("_")}
				output_file.write(json.dumps(public_chunk, ensure_ascii=False) + "\n")
		LOGGER.info("Wrote %d %s chunks to %s", len(chunks), selected_strategy, output_path)

	report_path = destination / "chunking_report.json"
	report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
	LOGGER.info("Wrote chunking report to %s", report_path)
	return report


def _parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--input-dir", type=Path, default=Path("data/processed"))
	parser.add_argument("--output-dir", type=Path, default=Path("data/chunks"))
	parser.add_argument("--strategy", choices=("all", *STRATEGIES), default="all")
	parser.add_argument("--chunk-size", type=int, default=400)
	parser.add_argument("--chunk-overlap", type=int, default=60)
	parser.add_argument("--preferred-min-chunk-size", type=int, default=100)
	parser.add_argument("--max-embedding-tokens", type=int, default=512)
	parser.add_argument("--tokenizer", default=TOKENIZER_NAME)
	parser.add_argument("--log-level", default="INFO")
	return parser.parse_args()


def main() -> None:
	"""CLI entry point."""

	args = _parse_args()
	logging.basicConfig(
		level=getattr(logging, args.log_level.upper(), logging.INFO),
		format="%(asctime)s %(levelname)s %(name)s: %(message)s",
	)
	config = ChunkingConfig(
		chunk_size=args.chunk_size,
		chunk_overlap=args.chunk_overlap,
		preferred_min_chunk_size=args.preferred_min_chunk_size,
		max_embedding_tokens=args.max_embedding_tokens,
		tokenizer_name=args.tokenizer,
	)
	run_chunking(args.input_dir, args.output_dir, strategy=args.strategy, config=config)


if __name__ == "__main__":
	main()
