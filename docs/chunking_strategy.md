# TravelIQ document chunking

## Scope and design

This phase turns the validated JSON documents in `data/processed/` into
retrieval-ready chunks. It is an offline step and does not change ingestion,
call an LLM, generate embeddings, or write to a vector store. Each chunk keeps
the originating document metadata and a source-content hash so citations can
be traced back to the unchanged processed record.

`src/chunking.py` uses the fast Hugging Face tokenizer for
`BAAI/bge-small-en-v1.5`. Token offset mappings are used to slice the original
text, rather than decode token IDs back to text; this preserves punctuation,
Unicode, and whitespace and avoids silent content loss. The module loads only
the tokenizer and does not require PyTorch or sentence-transformers. Tests
inject an offline fake tokenizer and never access the model hub.

## Strategies

| Strategy | Behavior | Tradeoff |
| --- | --- | --- |
| `fixed` | Sliding windows of up to `chunk_size` tokenizer tokens, advancing by `chunk_size - chunk_overlap`. | Predictable size and overlap; may split a paragraph or sentence. |
| `recursive` | Splits at paragraph, line, sentence, and word boundaries where possible, falling back to token offsets for long runs. | Better semantic boundaries; sizes can vary below the configured maximum. |
| `section_aware` | Separates Markdown heading scopes, retains the complete heading path, and recursively splits each scope. | Preserves page structure and supplies heading context; may produce shorter chunks around headings. |
| `section_aware_v2` | Merges adjacent short sibling sections under a shared heading (or document title for root headings), then recursively splits only when required by hard limits. | Reduces tiny chunks; merged chunks can span sibling topics but carry all original heading paths. |

## Why section-aware v2 exists

The initial report showed 616 `section_aware` chunks versus 213 fixed and 231
recursive chunks. The smallest chunks were 3–4 tokens and consisted only of
Markdown headings such as `## Canyon` or `## More Information`. NPS content
often has runs of headings with little or no body text before the next heading.
The original strategy treated each heading scope independently and applied
overlap inside every scope, so a heading could become a standalone chunk and
boundary text could repeat.

The report identified five excess exact-content occurrences in four groups:
repeated `More Information` and `Embed Video` headings are heading-template
artifacts; the National Park Service App block is shared source content across
two pages; and the duplicated policy passage occurs verbatim three times in
its source. The report classifies these cases rather than interpreting every
matching hash as redundant content.

`section_aware_v2` uses a preferred minimum of 100 content tokens as a soft
target. It merges only adjacent small sections with the same explicit parent
heading; top-level headings share the document title as their implicit parent.
A small current section may attach to the next same-parent section even when
that next section is already substantial, as long as the combined hard limits
fit. Merging stops at a different parent, once the group reaches the preferred
size, or when either hard token budget would be exceeded. The merge retains
each constituent heading in `section_paths` and in embedding context. A short meaningful section with no
eligible sibling remains a valid short chunk: the minimum never deletes or
truncates content. V2 uses zero overlap between its source spans to avoid
repeating boundary text; the other three experimental strategies and their
original overlap behavior remain unchanged.

This favors lower fragmentation and unique source coverage over a strict
one-heading-per-chunk boundary. Retrieval may return a chunk containing several
sibling topics, but all paths remain inspectable. Sections under different
parents are never merged, and the 400-content-token/512-complete-embedding-token
limits remain hard constraints.

For all strategies, `text` is a source slice and `embedding_text` is the
embedding input. The latter prepends the heading hierarchy (when available).
The final embedding input is measured with tokenizer special tokens included.
If heading context or special tokens would exceed the embedding budget, the
source slice is subdivided; text is never truncated. A configuration that
cannot fit one token plus required context fails explicitly instead of dropping
content.

`langchain-text-splitters` is a declared standalone dependency for the RAG
application. This phase uses tokenizer offset mappings directly because that
allows reliable source-text recovery and exact model-token limits; using a
character-based splitter here would not provide the same guarantee.

## Defaults and invocation

Defaults are `chunk_size=400`, `chunk_overlap=60`,
`preferred_min_chunk_size=100`, and `max_embedding_tokens=512`. The preferred
minimum applies only to `section_aware_v2`. The 512-token ceiling includes the complete
`embedding_text` plus tokenizer-added special tokens. The input directory is
`data/processed/`, and all four strategies run by default:

```sh
python -m src.chunking
```

Select one strategy or adjust the token limits with CLI options:

```sh
python -m src.chunking --strategy section_aware_v2 --chunk-size 400 --chunk-overlap 60 --preferred-min-chunk-size 100 --max-embedding-tokens 512
```

Supported strategy choices are `all`, `fixed`, `recursive`, `section_aware`,
and `section_aware_v2`. `--tokenizer` can select another compatible fast tokenizer;
the recorded configuration and IDs include its name. Invalid sizes and
overlaps are rejected.

## Output schema and reproducibility

The command writes:

- `data/chunks/fixed.jsonl`
- `data/chunks/recursive.jsonl`
- `data/chunks/section_aware.jsonl`
- `data/chunks/section_aware_v2.jsonl`
- `data/chunks/chunking_report.json`

Each JSONL line contains `chunk_id`, the seven preserved document metadata
fields (with the original `content_hash` named `source_content_hash`),
`chunk_index`, `chunking_strategy`, `section_path`, `section_paths` (all paths
represented in merged v2 chunks), `text`, `embedding_text`, `token_count`,
`embedding_token_count`, and a SHA-256 `content_hash` of the
chunk text. `chunk_id` is a deterministic SHA-256 digest of document identity,
source hash, strategy, tokenizer/configuration, and chunk position. Re-running
with identical inputs/configuration produces the same chunk IDs and JSONL
content (the report duration is expected to vary).

Generated files under `data/chunks/` are excluded by `.gitignore`.

## Report and validation

The report records documents loaded and, for each selected strategy:

- represented document and chunk totals;
- minimum, maximum, mean, and median content-token counts;
- total content tokens, empty chunks, duplicate IDs, and duplicate-content count;
- embedding-limit overruns, chunks per source document, and execution duration.
- distribution bands `under_25`, `25_to_49`, `50_to_99`, `100_to_199`, and
	`200_plus` tokens;
- per-source token coverage, de-duplicated across overlapping chunk spans, with
	missing tokens, overlap occurrences, and coverage ratio;
- duplicate-content groups classified as heading templates, shared cross-page
	text, verbatim source repetition, or likely chunk-generation artifacts.

Coverage uses tokenizer offsets over each original source and the character
ranges represented by chunk `text`. Each source token counts once for unique
coverage even if baseline chunks overlap. Markdown headings in source spans
are counted as source content; synthetic heading prefixes added to
`embedding_text` are excluded, so embedding context cannot inflate coverage.

The pipeline validates input fields and document-ID uniqueness. Every emitted
chunk is checked for non-empty text, the configured content-token cap, and the
complete embedding-token cap. The test suite also checks metadata preservation,
deterministic/config-sensitive IDs, heading hierarchy, long-section coverage,
strategy coverage, and invalid configurations without downloading a tokenizer.

## Operational note

The first production invocation may download tokenizer files from the Hugging
Face model hub. This is a tokenizer-only download; no external LLM API is
called. If the tokenizer cannot be loaded or a heading leaves insufficient
space for content under the configured embedding limit, execution fails with
an actionable exception rather than falling back to a character estimate.
