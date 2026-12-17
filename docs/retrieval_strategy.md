# Semantic retrieval strategy

## Scope

Phase 3.4 provides a small, reusable semantic retrieval layer over the existing
embedding and vector-store protocols. `SemanticRetriever` performs query
validation, embedding, identity checks, vector search, and telemetry collection.
It does not generate answers, assess evidence sufficiency, or modify indexes.
Retrieved documents are untrusted evidence candidates; dense retrieval alone
does not establish whether the available evidence is sufficient to answer a
question. A downstream answerer must ground claims in retrieved sources and
abstain when evidence is inadequate.

## Contracts

The interfaces in `src/embeddings.py` and `src/vector_store.py` remain the
provider and storage boundaries. `EmbeddingProvider.identity` returns the
immutable `EmbeddingIdentity(model_name, model_revision, dimension)` for the
loaded model. Its revision must be the actual resolved immutable revision; a
requested revision is not used as a fallback when resolution fails.

`src/retriever.py` defines:

- `RetrievalRequest(query, top_k=5, where=None)`: frozen request data. Query
  must be non-empty, `top_k` must be a positive non-boolean integer, and
  `where` is an optional Chroma-compatible metadata-filter mapping.
- `RetrievalTelemetry(embedding_ms, search_ms, total_ms, requested_top_k,
  returned_count)`: timings in milliseconds plus requested and returned counts.
- `RetrievalResponse(query, strategy, embedding_identity, results, telemetry)`:
  the original query, selected strategy, actual provider identity, ordered
  `RetrievalResult` values from `src.vector_store`, and timings. Results retain
  their passage text, source metadata, distance, and cosine similarity.
- `RetrievalError`: retrieval-layer exception. The original provider/store
  exception is preserved as `__cause__` when wrapped.

`SemanticRetriever(embedding_provider, vector_store, *, strategy="recursive",
max_top_k=50, expected_identity=None)` receives long-lived protocol
implementations by dependency injection. It owns neither provider nor store;
reuse those instances for successive requests. `retrieve(request)` returns a
`RetrievalResponse`, including an empty results tuple if the store returns no
matches.

## Identity and compatibility safeguards

For each request, the retriever obtains the identity and query vector from the
same provider instance. It verifies the returned identity type and vector
shape/dimension before search. An optional `expected_identity` can bind a
retriever instance to an identity already verified by its composition layer.
The CLI uses that option with the validated embedding artifacts.

The existing vector store continues to validate the query vector's float32
dtype, finite values, L2 normalization, and stored dimension, and to compare
model name and immutable revision against the active collection metadata. These
checks remain authoritative; mismatches fail closed. The retriever does not
turn cosine similarity into a probability or confidence score, and applies no
similarity threshold.

## Metadata filters

`where` is passed to the existing `VectorStore.similarity_search()` as a
metadata filter. For example, a caller may select one category with
`{"category": "safety"}`. This standalone semantic API retains the
underlying store's filter behavior. Hybrid requests use the stricter shared
cross-backend subset documented in
[docs/hybrid_retrieval_strategy.md](hybrid_retrieval_strategy.md), so a filter
is validated once before both semantic and BM25 calls.

## Telemetry

`time.perf_counter()` measures embedding and database-search durations in
milliseconds. Embedding time includes obtaining `EmbeddingIdentity`; in the
Sentence Transformers implementation this includes lazy model loading and
revision resolution when they have not already occurred. Total time spans
identity resolution through completion of vector search. These are elapsed
latencies, not model-only or database-engine-only timings.

## Read-only CLI

Run from the repository root:

```text
python -m src.retriever --query "Where can I take my dog in Yellowstone?"
python -m src.retriever --query "What should I do if I encounter a bison?" --strategy recursive --top-k 5 --device auto
python -m src.retriever --query "Winter road conditions" --where-json '{"category":"planning"}' --json
python -m src.retriever --query "Accessible Old Faithful facilities" --db-path data/vector_store/index --json
```

Options are `--query`, `--strategy` (`fixed`, `recursive`, `section_aware`, or
`section_aware_v2`; default `recursive`), `--top-k` (default 5, maximum 50),
`--where-json` (a JSON object), `--device` (`auto`, `cpu`, or `mps`),
`--db-path`, and `--json`. Before model loading/search, the CLI loads and
validates the strategy's chunk, vector, manifest, and embedding-report
artifacts; resolves the collection through the active registry; and pins the
provider to the artifact's immutable revision. It compares artifact identity
to active collection identity, then compares provider identity to artifacts.
The CLI only searches; it does not call index, prepare, rebuild, or registry
publication methods. Missing artifacts or active registry entries produce a
nonzero exit code and diagnostic text on stderr. JSON mode emits only the
response JSON on stdout.

## Limitations

- `SemanticRetriever` performs dense nearest-neighbor search only. The
  separate `BM25Retriever` provides lexical retrieval; `HybridRetriever`
  composes them using rank-only RRF, but this is not a relevance benchmark,
  reranker, or calibrated threshold.
- Similarity is a cosine similarity derived from the vector store's cosine
  distance, not a probability, confidence, or evidence-sufficiency measure.
- Metadata filters are constrained by the existing Chroma scalar metadata
  representation and vector-store filter support.
- The CLI currently uses the local Sentence Transformers provider and local
  persistent vector store as its composition layer, although the retriever
  itself depends only on protocols.
- Answer generation, citation synthesis, abstention decisions, LangGraph, and
  cloud services remain out of scope.
