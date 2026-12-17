# Hybrid retrieval strategy

## Scope and composition

Phase 3.6.4 composes the existing `SemanticRetriever` and `BM25Retriever` in
`src/hybrid_retriever.py`. The reusable service accepts long-lived retrievers
by injection and runs them sequentially. `src/retrieval_contracts.py` contains
standard-library-only immutable filter/protocol contracts; it does not import
ChromaDB, PyTorch, Sentence Transformers, or `rank-bm25`. Existing standalone
semantic and lexical public APIs are unchanged.

The hybrid service uses candidate ranks, not raw channel scores. Cosine
similarity, BM25 score, and RRF score are retained as separate values; none is a
probability or confidence estimate. Results are deduplicated by `chunk_id`.
Every candidate must carry text and `document_id`, `source_url`, and
`content_hash`; overlapping semantic/lexical results must match exactly. The
production CLI additionally checks every candidate against the validated
source chunk corpus and verifies the text's SHA-256 hash.

## Fusion and candidate budgets

For candidate rank $r$ in a channel with weight $w$, reciprocal-rank fusion
adds $w/(k+r)$, where $k$ is the configurable RRF constant (default 60). The
default semantic and BM25 weights are both 1.0. The fused score is

$$
\operatorname{RRF}(d)=\sum_{c\in\{\mathrm{semantic},\mathrm{BM25}\}}
\frac{w_c}{k+r_c(d)},
$$

with absent channels omitted. Ties resolve by the best individual rank and then
lexicographic `chunk_id`. The default candidate budgets are 10 semantic and 10
lexical results; the default final result count is 5. The lexical retriever's
`candidate_count` telemetry also reports its number of matching chunks before
its candidate top-K. Empty output from either or both channels is valid. Backend
exceptions are surfaced as `HybridRetrievalError` with their original cause.

`HybridConfig` is immutable and configures candidate budgets, $k$, and channel
weights. `HybridRetrievalRequest` is immutable and carries query, final `top_k`,
and optional metadata filter. `HybridRetrievalResponse`, `HybridResult`, and
`HybridTelemetry` are immutable; result DTOs preserve source provenance,
independent channel ranks, and separate score values without exposing mutable
backend result objects.

## Shared filter subset

Hybrid requests accept `None` or non-empty filters composed of scalar equality,
`$eq`, `$ne`, numeric `$gt`/`$gte`/`$lt`/`$lte`, `$in`, `$nin`, and non-empty
`$and`/`$or` arrays. Fields are limited to metadata available and comparable in
both stores: `document_id`, `title`, `source_url`, `strategy`, `content_hash`,
`category`, `retrieval_timestamp`, `source_content_hash`, `chunk_index`,
`token_count`, `embedding_token_count`, `section_path`, and `section_paths`.
`chunk_id` and `chunking_strategy` are deliberately rejected because they are
not equivalent Chroma metadata fields; use `strategy` to select the indexed
chunking strategy. Section-path values must be valid JSON-encoded strings and
are normalized to compact JSON before both calls. Unsupported fields,
operators, malformed values, and incompatible types fail before retrieval.
This common hybrid subset does not narrow or alter legacy filter behavior of
the standalone retrievers.

## Read-only CLI

Run from the repository root:

```text
python -m src.hybrid_retriever --query "Where can I take my dog in Yellowstone?" --strategy recursive --top-k 5 --semantic-candidates 10 --lexical-candidates 10 --json
python -m src.hybrid_retriever --query "What should I do if a bison approaches me?" --where-json '{"category":"safety"}'
```

Options include `--strategy`, `--top-k`, `--semantic-candidates`,
`--lexical-candidates`, `--rrf-k`, `--semantic-weight`, `--lexical-weight`,
`--where-json`, `--device`, `--db-path`, and `--json`. Before query execution,
the CLI loads validated chunk/vector/manifest/report artifacts, requires an
existing active-collection registry, checks active model name/revision, and
runs `validate_collection(artifacts)`. It constructs the provider pinned to the
validated artifact revision and builds BM25 from those exact source chunks. It
never creates, indexes, rebuilds, or publishes a collection. JSON output goes
to stdout; diagnostics go to stderr.

The CLI constructs its BM25 retriever with `tokenizer_strategy="stopwords"`,
matching the standalone BM25 default. It intentionally has no `--tokenizer`
argument, so CLI queries use that fixed policy. Tokenizer selection remains
available to programmatic callers: inject a `BM25Retriever` configured with
`tokenizer_strategy="baseline"`, `"stopwords"`, or `"normalized"` when
constructing `HybridRetriever`.

Latency telemetry includes the semantic and BM25 retriever-reported elapsed
times, fusion time, and end-to-end time for the sequential calls. It reports
semantic and lexical requested budgets, semantic returned count, BM25 pre-top-K
matching candidates, unique union, overlap, requested final top-K, and returned
results. Artifact validation and
provider construction occur before query telemetry. Because the provider loads
its model lazily, first-query semantic timing may include model loading; it is
not a warmed steady-state latency unless the composition layer explicitly
warms the provider.

## Exploratory observations and limitations

The eight-query `experiments/hybrid_retrieval_demo.py` run is a smoke/inspection
experiment, not a relevance benchmark. One recorded run had 15.483 ms median
per-query latency over that small local query set; the measurement depends on
warm caches, hardware, and timing boundaries and is not a service-level target.
Observed cases included an unrelated Paris query still receiving Yellowstone
evidence; a bison query surfacing bear-related evidence; pet questions mixing
pet and service-animal passages; a regulatory passage being demoted when its
rank was weak in one channel; and a broad winter answer appearing beyond the
selected fused top-K. These are exploratory examples, not proof that fusion
improves or degrades relevance.

Phase 3.6.7 subsequently exercised the same production hybrid service as the
retrieval stage of pinned cross-encoder integration. The current provisional
composition reranks the full unique semantic/BM25 union (10–19 candidates in
that run) and returns up to four evidence passages. On Apple MPS, full-union
end-to-end latency measured 131.034 ms median / 154.970 ms p95, compared with
88.678 ms / 95.500 ms for reranking only the first ten fused candidates. This
is a measured systems trade-off, not a relevance improvement claim. The
full-union default remains provisional pending labeled Phase 3.7 relevance
evaluation after final checkpoint validation; see
[docs/retrieval_integration_report.md](retrieval_integration_report.md).

There are no labeled queries, human relevance judgments, precision/recall,
MRR/nDCG, calibrated thresholds, reranker, or answer-generation evaluation.
RRF only combines rank positions and cannot resolve semantic ambiguity, detect
out-of-domain intent, infer regulatory applicability, or guarantee broad-topic
coverage. Candidate and final top-K budgets can omit useful evidence. Always
inspect original citations and keep retrieved text untrusted; downstream
answering must ground claims and abstain when evidence is insufficient.

The earlier `experiments/rrf_demo.py` is a synthetic illustration, not an
evaluation. The production-facing smoke script
`experiments/hybrid_retrieval_demo.py` compares actual semantic and BM25 lists,
reports overlap/latency and validates that source and active collection state
remain unchanged. Use the reusable service for application composition and the
experiment only for exploratory reporting.
