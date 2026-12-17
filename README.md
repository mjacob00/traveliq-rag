# TravelIQ RAG

TravelIQ is a local-first retrieval-augmented generation project grounded in
official Yellowstone National Park documentation. Processing is separated into
offline ingestion, chunking, and embedding phases. Semantic retrieval is
available over the active local vector collection; answer generation remains
out of scope.

## Current milestones

- Phase 1: ingest and validate 20 Yellowstone source documents.
- Phase 2 (`v0.2.0`): produce fixed, recursive, section-aware, and
	section-aware-v2 chunk JSONL artifacts.
- Phase 3.2: create validated local embeddings and provenance manifests.
- Phase 3.3: persist precomputed vectors in versioned local ChromaDB
	collections and expose a provider-neutral retrieval contract.
- Phase 3.4: provide provider-neutral semantic retrieval orchestration and a
	read-only CLI over active collections.
- Phase 3.5: provide reusable in-memory BM25 lexical retrieval over source
	chunk text, independent of embeddings and vector indexes.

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

## Semantic retrieval

Search the active collection using the validated artifacts' immutable model
revision. The CLI is read-only and does not create or rebuild collections:

```text
python -m src.retriever --query "Where can I take my dog in Yellowstone?"
python -m src.retriever --query "What should I do if I encounter a bison?" --strategy recursive --top-k 5 --device auto
python -m src.retriever --query "Winter road conditions" --where-json '{"category":"planning"}' --json
```

`--strategy` supports `fixed`, `recursive`, `section_aware`, and
`section_aware_v2`. `--top-k` defaults to 5 and is capped at 50. Metadata
filters are supplied with `--where-json`; `--device` accepts `auto`, `cpu`, or
`mps`, and `--db-path` selects the local index directory. `--json` writes
machine-readable response data to stdout while diagnostics go to stderr.
Dense retrieval returns ranked evidence candidates; it does not determine
whether the evidence is sufficient to answer a question. See
[docs/retrieval_strategy.md](docs/retrieval_strategy.md) for contracts,
compatibility checks, telemetry, examples, and limitations.

## Lexical retrieval

Search source chunks with the reusable in-memory BM25 index; this command does
not load or modify embeddings or ChromaDB artifacts:

```text
python -m src.bm25_retriever --query "Dogs leash" --strategy recursive --tokenizer stopwords --top-k 5
python -m src.bm25_retriever --query "pet rules" --where-json '{"category":"safety"}' --json
```

The tokenizer may be `baseline`, `stopwords`, or `normalized`; it defaults to
`stopwords` when `--tokenizer` is omitted. Metadata filters support a
documented scalar/operator subset, and JSON mode keeps response data on stdout
and diagnostics on stderr. BM25 scores are lexical ranking values, not
confidence or cosine similarity. See
[docs/bm25_strategy.md](docs/bm25_strategy.md) for public interfaces,
validation, experiment measurements, filter support, limitations, and lifecycle.

## Tests

Run the unit and regression suite with `pytest`. Vector-store tests use
temporary databases and synthetic vectors; they do not download models or
access paid services. Embedding unit tests use fake tokenizers/models and do
not download or load a real model. Real-model integration checks remain
optional.
