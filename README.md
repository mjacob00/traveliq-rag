# TravelIQ RAG

TravelIQ is a local-first retrieval-augmented generation project grounded in
official Yellowstone National Park documentation. Processing is separated into
offline ingestion, chunking, and embedding phases. Semantic retrieval is
available over the active local vector collection; answer generation remains
available through a minimal end-to-end CLI that grounds answers in retrieved
evidence and validates source citations.

## Project progress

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
- **Phase 3.6 — Hybrid Retrieval and Cross-Encoder Reranking: complete.** This
	phase added weighted RRF over semantic and BM25 retrieval, reusable
	cross-encoder reranking, and end-to-end offline/corpus integration validation.
	The current unjudged-corpus default is full-unique-union reranking (10–19
	candidates in the measured run), provisionally: it remains subject to Phase
	3.7 relevance evaluation.
- Phase 4: minimal end-to-end RAG CLI using the validated retrieval and
  reranking stack with OpenAI Responses API answer generation.
- **Next: Phase 3.7 — relevance evaluation**, conditional on final checkpoint
	validation. It requires labeled relevance judgments before formal retrieval
	quality metrics or quality-improvement claims are reported.

## Environment

Use Python 3.12 and install project dependencies from `requirements.txt`.
Sentence Transformers uses PyTorch; Apple Silicon MPS is selected automatically
when available, with CPU as the fallback. Retrieval and embedding are local;
the RAG CLI and chat UI additionally require OpenAI API credentials for answer
generation.

## TravelIQ chat UI

From the repository root, install the dependencies, prepare the existing
recursive vector index and embedding artifacts as described below, and create
a private `.env` from `.env.example` with the required OpenAI settings. Then
launch the app:

```text
python -m streamlit run app.py
```

The UI uses the same retrieval configuration and citation validation as the
CLI. Each question is answered independently; chat history is for display only.
Models are cached per session and may need to download on first use. Answers
are based on a snapshot of official NPS documentation, so verify current
conditions with the National Park Service before visiting.

## Generate embeddings

Run from the repository root after chunk JSONL files exist in `data/chunks/`:

```text
python -m src.embeddings --strategy recursive --revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a --device auto --batch-size 16
python -m src.embeddings --strategy all --revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a --device auto --batch-size 16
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
revision (`BAAI/bge-small-en-v1.5` at
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` for the current indexes). The CLI
is read-only and does not create or rebuild collections:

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

## Hybrid retrieval

Search the validated active semantic collection and the same source corpus with
BM25, then fuse their ranked chunk IDs. The command is read-only and requires
an existing active collection:

```text
python -m src.hybrid_retriever --query "Where can I take my dog in Yellowstone?" --strategy recursive --top-k 5 --semantic-candidates 10 --lexical-candidates 10 --json
python -m src.hybrid_retriever --query "What should I do if a bison approaches me?" --where-json '{"category":"safety"}'
```

Weights, RRF constant, and per-channel candidate budgets are configurable.
The hybrid CLI uses the BM25 `stopwords` tokenizer and does not expose a
`--tokenizer` option. Cosine similarity, BM25 score, and RRF score remain
separate. The observed
eight-query outcomes are exploratory only; the tiny unjudged sample does not
establish a relevance improvement. See
[docs/hybrid_retrieval_strategy.md](docs/hybrid_retrieval_strategy.md) for
contracts, common filters, provenance safeguards, measurements, and known
ambiguities.

## Cross-encoder reranking

Rerank the full unique hybrid candidate union or an explicitly limited fused pool
with the local cross-encoder:

```text
python -m src.reranker --query "Where can I take my dog in Yellowstone?" --strategy recursive --semantic-candidates 10 --lexical-candidates 10 --model-revision 233902d25c440f23af6f7d6e94d2946bac0bee0a --device auto --json
python -m src.reranker --query "Winter road conditions" --candidate-limit 10 --top-k 4 --model-revision 233902d25c440f23af6f7d6e94d2946bac0bee0a --device auto --truncation-policy passage-only
python -m src.reranker --query "Where can I take my dog in Yellowstone?" --strategy recursive --semantic-candidates 10 --lexical-candidates 10 --rrf-k 60 --semantic-weight 1 --lexical-weight 1 --candidate-limit 20 --top-k 4 --model-name cross-encoder/ms-marco-MiniLM-L6-v2 --model-revision 233902d25c440f23af6f7d6e94d2946bac0bee0a --device auto --truncation-policy strict --json
```

The reranker loads lazily, uses MPS when available or CPU as fallback, and
preserves the original passage text, provenance, semantic/lexical ranks, cosine
similarity, BM25 score, and RRF score. Cross-encoder raw logits remain separate
from calibrated confidence. The verified cross-encoder revision is
`233902d25c440f23af6f7d6e94d2946bac0bee0a`; the pinned command above uses the
full unique candidate union (up to 20 for 10+10 channel budgets). Strict
pair-limit rejection is the default;
`--truncation-policy passage-only` explicitly permits passage-only truncation.
The CLI is read-only and validates the existing active collection. It does not
rebuild indexes. See [docs/reranking_strategy.md](docs/reranking_strategy.md)
for revision handling, telemetry, and limitations, and
[docs/retrieval_integration_report.md](docs/retrieval_integration_report.md)
for Phase 3.6.7 integration tests and actual-corpus measurements.

## End-to-end RAG CLI

Create a local `.env` from `.env.example` and set `OPENAI_API_KEY`,
`OPENAI_BASE_URL`, and `OPENAI_MODEL` (the default model is `gpt-6-luna`).
Keep `.env` private; credentials are not displayed by the CLI. The command
uses the recursive chunk collection, retrieves 10 semantic and 10 lexical
candidates, fuses the full unique union with RRF $k=60$, reranks to four
passages with the pinned cross-encoder, and generates a cited answer from the
available evidence:

```text
python -m src.rag --query "Where can I take my dog in Yellowstone?"
```

The OpenAI Responses API request uses `store=false` and a 60-second timeout.
The CLI validates every numeric citation against the retrieved passages and
prints only corresponding source titles and URLs. If retrieval returns no
usable evidence, it abstains without making an API request. It also reports
retrieval, generation, and total latency. Optional `--device` accepts `auto`,
`cpu`, or `mps`; `--db-path` and `--env-file` can override the default paths.

## Tests

Run the unit and regression suite with `pytest`. The final Phase 3.6 baseline
is 331 passing tests at 87% overall coverage (95% hybrid retrieval, 91%
reranker); 31 ChromaDB legacy embedding-function configuration deprecation
warnings remain non-blocking. The full-union versus first-10 warm end-to-end
medians were 131.034 ms versus 88.678 ms (p95 154.970 ms versus 95.500 ms) on
Apple MPS, across 24 measured executions. These are machine-specific
integration measurements, not latency SLAs or formal relevance metrics. See
[docs/retrieval_integration_report.md](docs/retrieval_integration_report.md).

Vector-store tests use temporary databases and synthetic vectors; they do not
download models or access paid services. Embedding unit tests use fake
tokenizers/models and do not download or load a real model. Real-model
integration checks are separate from the offline regression suite.
