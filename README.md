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

## Tests

Run the unit and regression suite with `pytest`. Embedding unit tests use fake
tokenizers/models and do not download or load a real model. Real-model
integration checks remain optional.
