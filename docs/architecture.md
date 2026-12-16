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
without changing ingestion or chunking. The current implementation is local
Sentence Transformers/PyTorch; there is no vector database, online retrieval,
LangGraph orchestration, or LLM generation in this phase.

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
