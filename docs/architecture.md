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
retrievers remain independently usable paths, with a separate layer for
composition.
Phase 3.6.4 adds reusable hybrid orchestration over these two retrievers using
weighted reciprocal-rank fusion (RRF) of chunk IDs. Shared filter and result
protocols live in the standard-library-only `src/retrieval_contracts.py`;
existing semantic and BM25 public APIs remain intact. Cosine similarity,
BM25 scores, and RRF scores stay distinct, and `src/hybrid_retriever.py`
validates overlapping provenance and, in its CLI, compares candidates to the
validated source chunks. LangGraph orchestration and LLM generation remain out
of scope.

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

`src/hybrid_retriever.py` injects the existing semantic and lexical services,
retrieves sequentially, deduplicates on chunk ID, and applies configurable
weighted RRF. Its read-only CLI validates the active collection and pins the
embedding provider to the validated immutable model revision. See
[docs/hybrid_retrieval_strategy.md](hybrid_retrieval_strategy.md) for the
common cross-backend filter subset and exploratory limitations; no relevance
benchmark or answer-generation capability is implied.

Phase 3.6.6 adds `src/reranker.py`, an injectable provider-neutral cross-encoder
service over existing `HybridResult` candidates. It validates complete pairs
with the cross-encoder tokenizer, supports strict or explicit passage-only
truncation, keeps raw logits separate from channel scores, and preserves original
text and metadata. The read-only reranking CLI composes validated hybrid
retrieval, pins an optional cross-encoder revision, and writes machine-readable
telemetry and evidence. It does not rebuild collections or provide abstention,
confidence calibration, or answer generation. See
[docs/reranking_strategy.md](reranking_strategy.md).

New collection versions are fully populated and checked against their source
text, metadata, vector values, model identity, and expected count before the
active registry is atomically updated. The previous active collection remains
available if preparation fails. Retrieval only reads the registered active
collection; it does not create or rebuild indexes. Dense nearest-neighbor
results are evidence candidates, not a determination that evidence is
sufficient to answer a question. See
[docs/vector_store_strategy.md](vector_store_strategy.md) for lifecycle and
operational details.

## Phase 3.6 retrieval composition and current provisional default

The production query path is: (1) embed the question with
`BAAI/bge-small-en-v1.5` pinned to
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`; (2) retrieve semantic candidates
from the validated active Chroma collection and lexical candidates from the
reused in-memory BM25 index (`stopwords`); (3) deduplicate and combine ranked
chunk IDs with equal-weight RRF ($k=60$); (4) score the full unique hybrid
candidate union with `cross-encoder/ms-marco-MiniLM-L6-v2` pinned to
`233902d25c440f23af6f7d6e94d2946bac0bee0a`; and (5) select up to four
evidence passages while preserving original passage text, metadata, citation,
channel ranks, and separate semantic, BM25, RRF, and cross-encoder scores.

The currently documented default is full-unique-union reranking (10–19
candidates in the Phase 3.6.7 corpus experiment), provisionally pending Phase
3.7 relevance evaluation. On the measured Apple MPS environment, full union
had 131.034 ms median / 154.970 ms p95 end-to-end latency versus 88.678 ms /
95.500 ms for first-10 reranking over 24 warm executions. The additional
candidate coverage and latency trade-off are measurements, not a relevance
improvement claim or a hardware-independent target. Phase 3.7 is next only
after final checkpoint validation and requires labeled judgments before
formal ranking metrics or quality targets are set. See
[docs/retrieval_integration_report.md](retrieval_integration_report.md).

Phase 3.6 validation observed entity/topic confusion (for example, Accessibility
passages above Pet Regulations for “Dogs leash”), out-of-domain Yellowstone
results for a Paris query, malformed-query retrieval, and remaining fragment
or corpus noise. There is no abstention threshold. The test run also emitted
31 non-blocking ChromaDB legacy embedding-function configuration deprecation
warnings. These are documented limitations, not silently treated as resolved.
