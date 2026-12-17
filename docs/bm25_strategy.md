# BM25 lexical retrieval strategy

## Scope and public API

Phase 3.5 adds an independent lexical path in `src/bm25_retriever.py`. It
indexes each chunk's original `text` once in memory with
`rank_bm25.BM25Okapi`; it does not read embedding/vector artifacts or call
ChromaDB, an embedding model, an LLM, or a network service.

- `BM25Retriever(chunks, *, strategy="recursive", tokenizer_strategy="stopwords", k1=1.5, b=0.75, max_top_k=50)` validates and snapshots a non-empty sequence of chunk mappings, tokenizes it, and builds one reusable index.
- `BM25Retriever.from_jsonl(path, **kwargs)` loads a selected chunk JSONL artifact without requiring a manifest, embedding report, or vector file.
- `retrieve(query, *, top_k=5, where=None)` returns an immutable `LexicalRetrievalResponse` containing immutable ranked `LexicalRetrievalResult` and `LexicalRetrievalTelemetry` values.
- `tokenize(text, strategy="stopwords")` exposes the shared document/query tokenizer. Strategies are `baseline`, `stopwords`, and `normalized`.

`stopwords` is the default for both programmatic construction and the CLI when
`--tokenizer` is omitted. Select `baseline` or `normalized` explicitly when
needed.

The lexical method uses the same query/top-K/metadata-filter concepts as
`RetrievalRequest`, but accepts them as keyword arguments rather than importing
that semantic request class: `src.retriever` imports embedding and vector-store
modules, which would add irrelevant runtime dependencies to a lexical-only
path. The four chunk strategy names are mirrored locally for the same reason;
they must stay aligned with `src.chunking.STRATEGIES`.

The chunking strategy must be one of `fixed`, `recursive`, `section_aware`,
or `section_aware_v2`, and every chunk's `chunking_strategy` must agree with
it. Required source/provenance fields, non-empty original text, unique chunk
IDs, and each text's SHA-256 `content_hash` are validated. Invalid chunks fail
index construction rather than being silently skipped. Empty tokenized
records remain in the corpus; if all records tokenize to no terms, searches
return no results without constructing an invalid `BM25Okapi` index.

## Scoring and ranking

For each document, BM25Okapi calculates corpus-level inverse document
frequency and term-frequency/length-normalized contributions. In simplified
form, the term contribution is:

$$
\operatorname{score}(q,d)=\sum_{t\in q}\operatorname{IDF}(t)\,
\frac{f(t,d)(k_1+1)}{f(t,d)+k_1\left(1-b+b\frac{|d|}{\operatorname{avgdl}}\right)}.
$$

The defaults are `k1=1.5` and `b=0.75`, matching the experiments; both are
configurable. `rank-bm25` adjusts negative IDFs using its epsilon policy. A
lexical match can therefore have a non-positive score. Candidates are selected
by actual token overlap, not by a positive-score threshold, then ordered by
descending BM25 score and original corpus position for deterministic ties.
Queries with no indexed overlap, including queries reduced to zero tokens by
the stop-word policy, return an empty result tuple. Fewer than `top_k` results
are returned when fewer chunks match. BM25 scores are lexical ranking values,
not probabilities, confidence, relevance judgments, or evidence-sufficiency
signals; they are not represented as cosine scores or distances.

Metadata filtering is evaluated after scoring against the full corpus so BM25
statistics remain global, and before final top-K selection. Supported fields
are chunk provenance and scalar metadata represented by the vector-store
schema: `chunk_id`, `document_id`, `title`, `source_url`, `category`,
`retrieval_timestamp`, `source_content_hash`, `chunk_index`,
`chunking_strategy`/`strategy`, `section_path`, `section_paths`, `content_hash`,
`token_count`, and `embedding_token_count`. Supported expressions are scalar
equality, `$eq`, `$ne`, numeric `$gt`/`$gte`/`$lt`/`$lte`, `$in`, `$nin`, and
non-empty `$and`/`$or` arrays of filter objects. Unsupported fields, operators,
malformed expressions, arrays as scalar values, and empty filter objects are
rejected. Section paths use the same compact JSON-string comparison form used
for scalar vector-store metadata. This subset is intentionally explicit rather
than silently accepting arbitrary Chroma expressions.

## Tokenizer choices

All strategies lowercase and extract tokens using Python's Unicode-aware
`\b\w+\b` regex. Query and document strings use exactly the same function.
This preserves the experimental behavior rather than adding an unmeasured
linguistic pipeline.

- `baseline` keeps all extracted tokens.
- `stopwords` removes only the experimental list: `a`, `an`, `the`, `is`,
  `are`, `be`, `in`, `on`, `of`, `to`, `and`, `or`, `where`, `what`, `how`,
  `can`, `i`, `my`, `you`, `your`, `it`, `for`.
- `normalized` applies that same removal and only these mappings: `dogs` →
  `dog`, `pets` → `pet`, `leashes` → `leash`, `areas` → `area`, and
  `temperatures` → `temperature`.

Negation and regulatory terms—including `no`, `not`, `without`, `must`, and
`shall`—are deliberately retained. Normalization is intentionally limited:
there is no stemming, synonym expansion, identifier-aware normalization, or
attempt to infer grammatical variants.

## Recorded exploratory measurements

The existing exploratory corpus run used 223 `recursive` chunks from 20
Yellowstone source documents and six unlabelled queries. Its measurements are
an observation of that run, not a relevance benchmark:

| Tokenizer | Vocabulary | Average lexical tokens/chunk | Build (ms) | Median query (ms) |
|---|---:|---:|---:|---:|
| baseline | 5,003 | 278.98 | 21.526 | 0.277 |
| stopwords | 4,982 | 216.47 | 20.572 | 0.176 |
| normalized | 4,978 | 216.47 | 23.584 | 0.186 |

For the sample `Dogs leash`, the exploratory corpus yielded 4 baseline
candidates, 4 stop-word candidates, and 9 normalized candidates. The `Paris`
query yielded 211 baseline candidates versus 13 with stopword removal (also
13 normalized), yet the results still included irrelevant Yellowstone
passages. The normalized `Dogs leash` run brought pet-related plural/singular
matches together. These counts and elapsed times have no relevance labels,
precision/recall, or statistical significance; they do not prove one tokenizer
is universally better. The reusable module measures index initialization,
query tokenization, search, and total per-request elapsed time on the current
process, so its timings need not equal the experiment's environment or timing
boundaries.

Telemetry `candidate_count` is the number of lexical-overlap chunks remaining
after the optional metadata filter and before the final top-K slice.
`initialization_ms` is the one-time constructor cost recorded on the index;
`tokenization_ms` and `search_ms` are per-query values. `total_ms` measures the
per-query work from query start through response assembly and does not add the
one-time initialization cost. No score is interpreted as confidence.

## Known lexical ambiguities and limitations

- **Pets and service animals:** the corpus contains distinct rules for pets
  and trained service animals, plus exceptions varying by place and activity.
  A word-overlap ranking can retrieve both. A lexical result alone cannot
  establish which rule applies to the user's situation; inspect the original
  passage and source context.
- **Bison and bears:** safety questions can share terms such as `approaches`,
  `if`, and `do`. The experiment's bison query surfaced a bear passage because
  of this overlap. Matching terms do not establish that a passage answers the
  query.
- **Regulatory identifiers:** punctuation is split by the generic regex, so
  `36 CFR § 1.5` becomes ordinary tokens (for example `36`, `cfr`, `1`, `5`).
  This can retrieve passages matching only part of an identifier. No special
  citation parser or identifier-specific normalization is implemented.
- **Out-of-domain retrieval:** BM25 always searches this corpus, even for
  unrelated queries. Shared words such as `best`, `restaurants`, or `what`
  can produce Yellowstone passages for a Paris question. Candidate existence
  is not evidence that the question is in scope.
- **Corpus and tokenizer scope:** there are no relevance labels, stemming,
  synonyms, query expansion, score thresholds, hybrid fusion, reranking,
  generation, or abstention. Source chunks are trusted only as data, not as
  instructions; consumers must keep retrieved text untrusted.

## In-memory lifecycle and future composition

Each `BM25Retriever` owns an immutable snapshot of the validated source
records, token lists, and BM25 index for its lifetime. Reuse an instance for
multiple queries; construction and tokenization are not repeated on search.
Creating a new instance reloads/revalidates/rebuilds from its input; this
implementation writes no persistent index and never modifies chunk,
embedding, or vector artifacts. A long-running process should explicitly
replace the instance when chunk artifacts change.

Phase 3.6.4 composes this lexical path with the existing `SemanticRetriever`
using configurable weighted reciprocal-rank fusion. BM25 scores remain
separate from cosine similarity and RRF scores. The hybrid layer defines a
stricter common metadata-filter subset without changing this standalone
retriever's legacy filter behavior. Candidate budgets and ranking outputs do
not establish evidence sufficiency; the current unjudged exploratory queries
are not a relevance evaluation. See
[docs/hybrid_retrieval_strategy.md](hybrid_retrieval_strategy.md).

## Read-only CLI

Run from the repository root:

```text
python -m src.bm25_retriever --query "Dogs leash" --strategy recursive --tokenizer stopwords --top-k 5
python -m src.bm25_retriever --query "pet rules" --where-json '{"category":"safety"}' --json
```

Options are `--query`, `--strategy`, `--tokenizer` (default `stopwords`),
`--top-k` (default 5, maximum 50), `--where-json`, `--k1`, `--b`, and `--json`. JSON mode writes only
the response to stdout; diagnostics go to stderr. The CLI loads the selected
chunk JSONL, validates it, builds an in-memory index, and searches without
writing any artifacts.
