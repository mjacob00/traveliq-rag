# TravelIQ architecture

## Offline processing

The current data path is intentionally divided into reproducible offline
stages:

1. `src/ingestion.py` retrieves configured public pages, extracts source text,
	and preserves document-level metadata.
2. `src/chunking.py` creates token-aware chunk JSONL for fixed, recursive,
	section-aware, and section-aware-v2 strategies. Chunk identity, source
	content hashes, heading paths, and embedding-ready text are retained.
3. `src/embeddings.py` reads one or all chunk JSONL strategies, validates exact
	token limits before inference, computes normalized vectors in batches, and
	writes NumPy arrays plus row-aligned JSONL manifests and a report.

The embedding provider protocol separates model-backed inference from the
artifact pipeline, enabling isolated tests and future alternate implementations
without changing ingestion or chunking. The current embedding implementation
is local Sentence Transformers/PyTorch. Phase 3.3 adds a persistent local
ChromaDB index and vector retrieval interface. Phase 3.4 adds the
provider-neutral `SemanticRetriever` orchestration and a read-only retrieval
CLI. Phase 3.5 adds an independent `BM25Retriever` that tokenizes and indexes
the original chunk `text` in memory once per instance. It uses no embedding,
vector-store, or LLM service and writes no artifact. Lexical and semantic
retrieval remain separate paths; score fusion is not currently implemented.
LangGraph orchestration and LLM generation remain out of scope.

## Embedding artifacts

For each strategy, the NumPy array row order equals the source JSONL chunk
order. The adjacent manifest stores the row index and source identifiers,
metadata, content hash, and checksum of the exact embedding input. The report
captures source and model/configuration fingerprints, environment versions,
timings, vector statistics, output sizes, and quality-gate results. Staging and
validation precede publication, and each run recomputes rather than silently
reusing embeddings.

See [docs/embedding_strategy.md](embedding_strategy.md) for model selection,
benchmark measurements, query instructions, validation, and versioning.

## Vector storage and retrieval

`src/vector_store.py` loads and verifies the chunk JSONL, precomputed NumPy
vectors, row-aligned manifest, and embedding report before indexing. It passes
the explicit vectors to ChromaDB with `embedding_function=None`; index-time and
query-time model execution are not delegated to Chroma. Collections use cosine
HNSW and are isolated by chunking strategy. Retrieval requires the caller to
provide a normalized float32 query vector and matching model name and resolved
revision.

`src/retriever.py` composes the existing `EmbeddingProvider` and `VectorStore`
protocols through immutable request, telemetry, and response contracts. The
retriever validates query text and top-k, resolves the provider's actual
`EmbeddingIdentity`, checks query-vector dimensionality, and forwards the
identity and optional metadata filter to vector search. The CLI loads validated
artifacts and requires the provider identity to match their model, resolved
revision, and dimension before retrieval. See
[docs/retrieval_strategy.md](retrieval_strategy.md) for contracts and usage.

`src/bm25_retriever.py` provides immutable lexical result/response contracts,
corpus validation, explicit metadata filtering, and a read-only JSON-capable
CLI. A long-lived instance owns a snapshot of source text and a `BM25Okapi`
index; callers rebuild explicitly when source chunks change. Its BM25 score
and telemetry are separate from cosine distance/similarity. See
[docs/bm25_strategy.md](bm25_strategy.md) for tokenizer behavior, measured
experiments, filters, and lexical limitations.

New collection versions are fully populated and checked against their source
text, metadata, vector values, model identity, and expected count before the
active registry is atomically updated. The previous active collection remains
available if preparation fails. Retrieval only reads the registered active
collection; it does not create or rebuild indexes. Dense nearest-neighbor
results are evidence candidates, not a determination that evidence is
sufficient to answer a question. See
[docs/vector_store_strategy.md](vector_store_strategy.md) for lifecycle and
operational details.
