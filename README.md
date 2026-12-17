# TravelIQ RAG

TravelIQ is a local-first retrieval-augmented generation project grounded in
official Yellowstone National Park documentation. Processing is separated into
offline ingestion, chunking, and embedding phases; online retrieval and
generation are intentionally not part of the current implementation.

## Current milestones

- Phase 1: ingest and validate 20 Yellowstone source documents.
- Phase 2 (`v0.2.0`): produce fixed, recursive, section-aware, and
	section-aware-v2 chunk JSONL artifacts.
- Phase 3.2: create validated local embeddings and provenance manifests.
- Phase 3.3: persist precomputed vectors in versioned local ChromaDB
	collections and expose a provider-neutral retrieval contract.

## Environment

Use Python 3.12 and install project dependencies from `requirements.txt`.
Sentence Transformers uses PyTorch; Apple Silicon MPS is selected automatically
when available, with CPU as the fallback. No API credentials or paid embedding
service are needed.

## Generate embeddings

Run from the repository root after chunk JSONL files exist in `data/chunks/`:

```text
python -m src.embeddings --strategy recursive --device auto --batch-size 16
python -m src.embeddings --strategy all --device auto --batch-size 16
```

Optional arguments include `--model-name`, `--revision`, `--max-input-tokens`,
`--chunks-dir`, and `--output-dir`. The default model is
`BAAI/bge-small-en-v1.5`; a model revision can be pinned for reproducible
re-indexing. First use may download model weights to the local Hugging Face
cache. Outputs are NumPy arrays, JSONL manifests, and an embedding report under
`data/embeddings/`; generated embeddings and model weights are excluded from
Git. See [docs/embedding_strategy.md](docs/embedding_strategy.md) for design,
benchmarks, validations, and re-indexing guidance.

## Index and validate vectors

After the chunk and embedding artifacts exist, build all four local indexes
using the already-computed vectors (no embedding model is run during indexing):

```text
python -m src.vector_store --strategy all
python -m src.vector_store --strategy all --validate-only
```

The persistent database defaults to `data/vector_store/index`, separate from
the experimental Chroma database. Each strategy has its own cosine-distance
collection. A changed or incompatible active index is preserved until an
explicit rebuild is requested with `--rebuild`; older collection versions are
retained for recovery. A machine-readable run report is written under
`data/vector_store/`. See [docs/vector_store_strategy.md](docs/vector_store_strategy.md)
for the collection lifecycle, validation guarantees, experiment observations,
and future portability considerations.

## Tests

Run the unit and regression suite with `pytest`. Vector-store tests use
temporary databases and synthetic vectors; they do not download models or
access paid services. Embedding unit tests use fake tokenizers/models and do
not download or load a real model. Real-model integration checks remain
optional.
