# Phase 3.6.7 — End-to-End Retrieval Integration Report

## Executive summary

Phase 3.6.7 validates composition of the existing semantic, BM25, weighted-RRF, and cross-encoder components. Offline tests use the production adapters with deterministic fake models and an isolated temporary Chroma database. The actual-corpus experiment uses the validated recursive collection and pinned model revisions; it performs no indexing, generation, abstention, or relevance labeling.

- Offline integration tests: **3 passed**; entire regression suite: **331 passed**.
- Coverage: **87% overall**, **95% hybrid retriever**, **91% reranker**.
- The regression run emitted **31 non-blocking ChromaDB deprecation warnings**
	about legacy embedding-function configuration; no test failures remain.
- Actual corpus: **24 measured retrieval executions** (eight questions repeated three times), plus filter and invalid-request probes.
- Both models loaded once and reused; actual execution device: **MPS**.
- All four collections passed pre- and post-run validation; active registry, chunk JSONL, embedding arrays, manifests, and report hashes remained unchanged.
- No question/passage pair exceeded the strict token limit; observed maximum: **413 tokens**.

This is integration and systems behavior evidence, **not Phase 3.7 relevance evaluation**. No judged labels or formal relevance metrics were used.

## Architecture and scope

Each request passes through the production `SentenceTransformerEmbeddingProvider` and `SemanticRetriever`, plus the in-memory `BM25Retriever` configured with stopwords. `HybridRetriever` fuses the two ranked result lists using equal-weight RRF with $k=60$, deduplicates by chunk ID, and retains per-channel ranks and scores. The production `SentenceTransformerCrossEncoderReranker` scores the full original question/passage pairs, preserves fused evidence and source citations, and returns top four results.

The offline tests use `SentenceTransformerEmbeddingProvider` and `SentenceTransformerCrossEncoderReranker` with injected deterministic fake models, `SemanticRetriever`, `BM25Retriever`, `HybridRetriever`, and a real `ChromaVectorStore` created under a pytest temporary directory. They verify:

- query, candidate-budget, and metadata-filter propagation through both retrieval channels;
- semantic/lexical overlap, unique-union composition, weighted RRF deduplication, separate similarity/BM25/RRF/cross-encoder values, and full-union versus first-ten candidate limits;
- filter-preserved source metadata and exact passage/citation/content-hash preservation after reranking;
- semantic-only and empty-both-channel cases, including empty rerank without model initialization;
- invalid request handling, underlying retrieval/model error causes, and duplicate candidate rejection;
- strict rejection, explicit passage-only truncation, non-truncated questions, deterministic ties, one-time model initialization, and repeated request handling;
- unchanged temporary registry/source fixture state. No model downloads, network access, or production index access occur in the offline test module.

## Corpus and model reproducibility

| Item | Observed value |
|---|---|
| Chunking strategy | `recursive` |
| Recursive chunks | 223 |
| Embedding model | `BAAI/bge-small-en-v1.5` |
| Embedding immutable revision | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` |
| Cross-encoder | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Cross-encoder immutable revision | `233902d25c440f23af6f7d6e94d2946bac0bee0a` |
| Actual device | MPS for both models (`auto` resolution) |
| BM25 | `stopwords`; top 10 returned; lexical match counts may exceed the returned budget |
| RRF | $k=60$, semantic weight 1.0, lexical weight 1.0 |
| Candidate comparison | Full unique union (10–19 candidates in these observations) versus first 10 fused results |
| Final limit / token policy | top 4 / strict; pair limit 512 |
| Model initialization counts | BGE: 1; cross-encoder: 1; both reused |
| Dependency versions | chromadb 1.5.9; huggingface-hub 2.7.0; numpy 2.5.5; rank-bm25 0.2.2; sentence-transformers 6.3.0; torch 2.15.0 |

The recursive index fingerprint is `cfea41560fcb99476d86fe01a9af29f3422b03432275d4770db01ed34fb04ece`. Its source chunk SHA-256 is `9fbd1b30807d52e2d7a5e84ddb612efb0d4d4414024fa61f2f468ca2fb32a4e6`; embedding array SHA-256 is `464e221f884f3876fda3dcb9c398fab64c0df2d9a17e66d90030e042a9dbed66`; manifest SHA-256 is `60e2799999937ef482089feb2d2b478a378b2f1bcfa8d840d402fedba3617307`; embedding report SHA-256 is `9b9810c8004f39127bfc1ab150380e6d55ba3debb220b546191bb8622b4bd3be`.

All four active collections were validated against their matching artifacts before and after the experiment:

| Strategy | Collection | Records | Index fingerprint | Source chunk SHA-256 |
|---|---|---:|---|---|
| `fixed` | `tiq_fixed_00fd7d3417e5_6b8dfec9` | 216 | `00fd7d3417e519c79051aac2936a0cab1ad183a037adee15681d80e08d1629c0` | `f1983247c9e6ebb38e4c05c903414ca49d08d650dd1d0aa3f958721bcbc0bd12` |
| `recursive` | `tiq_recursive_cfea41560fcb_9926190b` | 223 | `cfea41560fcb99476d86fe01a9af29f3422b03432275d4770db01ed34fb04ece` | `9fbd1b30807d52e2d7a5e84ddb612efb0d4d4414024fa61f2f468ca2fb32a4e6` |
| `section_aware` | `tiq_section_aware_a351f589f98a_390ade3f` | 223 | `a351f589f98a053458d3bc3276f4865aba1e0fce24c91dda3467479fc0de4e0e` | `72b3421bac97db89d32df5dda986768a1e6afa3a39aab125a0ea9b6cb80d58ba` |
| `section_aware_v2` | `tiq_section_aware_v2_fc1eb56d7497_4a329fe6` | 190 | `fc1eb56d749713cde2a599512a514255c4bd88b6113f0615dd9b180842eb0aba` | `24e643c5cb005ab6b77c81d3a9e12d927a8e8f0d26819512b14a8073b93fa483` |

Integrity checks hashed the active registry, all four chunk JSONL files, all four `.npy` vectors, all four manifests, and the embedding report before/after. The registry and every captured input digest were unchanged, and all four post-run collection validations passed. The experiment is read-only with respect to the production vector collections and checked-in retrieval artifacts.

## Controlled warm benchmark

The harness validates artifacts and collections first, constructs the reusable components once, loads both pinned models once, and performs an unmeasured warm-up through embedding/hybrid retrieval and both reranker candidate configurations. It then executes each of the eight benchmark questions three times. MPS synchronization is used around timed model inference. Values below summarize the 24 measured executions; the p95 uses NumPy's `percentile(method="linear")`, i.e. linear interpolation between adjacent order statistics.

| Stage or pipeline (ms) | Median | p95 | Min | Max |
|---|---:|---:|---:|---:|
| Semantic query embedding | 9.050 | 9.787 | 8.162 | 10.148 |
| Chroma semantic search | 2.092 | 4.387 | 1.817 | 10.551 |
| BM25 query tokenization | 0.006 | 0.009 | 0.003 | 0.015 |
| BM25 search | 0.798 | 1.100 | 0.481 | 1.195 |
| RRF fusion | 0.105 | 0.136 | 0.064 | 0.140 |
| Full-union cross-encoder tokenization | 8.572 | 10.210 | 4.455 | 10.569 |
| Full-union cross-encoder inference | 109.840 | 130.770 | 70.714 | 131.551 |
| First-10 cross-encoder tokenization | 5.200 | 6.529 | 4.431 | 7.585 |
| First-10 cross-encoder inference | 70.671 | 72.241 | 66.427 | 75.258 |
| Complete retrieval + full-union reranking | 131.034 | 154.970 | 87.491 | 162.391 |
| Complete retrieval + first-10 reranking | 88.678 | 95.500 | 83.499 | 97.395 |

The complete pipeline measures hybrid-retrieval wall time plus the relevant reranker's measured total time. The comparison uses the same retrieval result for both pools within each request. The additional full-union pass raised median pipeline time by about 41 ms on this machine; this is a local systems measurement, not a latency guarantee.

Initialization was measured separately: four-collection/artifact validation 246.230 ms; BGE model initialization 4,620.067 ms; BM25 construction 23.428 ms; cross-encoder initialization 641.240 ms. Warm-up query time is excluded from all 24 reported measurements.

The full unique unions contained 10–19 candidates across the eight questions; each first-ten configuration scored 10. Across all repeated runs there were zero truncated pairs; both original and scored maximum pair length were 413. The actual per-query semantic, BM25, overlap, union, token length, latency, full-union ranking, and first-ten ranking data are emitted by the experiment JSON output.

## Observed rankings and limitations

The following are observations from this unjudged sample. Document labels describe the retrieved source, not a human relevance grade.

| Query | Semantic / BM25 returned / unique union | Observed full-union top-four source pattern | Pool comparison |
|---|---:|---|---|
| “Where can I take my dog in Yellowstone?” | 10 / 10 / 18 | Pet Regulations first, then Accessibility and Winter Backcountry Camping material; the Pet Regulations passage began at fused rank 3 and became reranked rank 1. | Same top-four ordering as first ten. |
| “Dogs leash” | 10 / 4 / 12 | Accessibility passages appeared above Pet Regulations; Pet Regulations was rank 3. | Same top-four ordering. This is a concrete entity/topic confusion limitation. |
| “What should I do if a bison approaches me?” | 10 / 10 / 13 | All four top results came from Park Safety. | Same top-four ordering. |
| “Is Old Faithful wheelchair accessible?” | 10 / 10 / 14 | All four top results came from Accessibility. | Same top-four ordering. |
| “What should I know about visiting Yellowstone in winter?” | 10 / 10 / 19 | Visiting Yellowstone in Winter moved from fused rank 13 to reranked rank 1; it was outside the first-ten pool. | Full union recovered one top-four candidate unavailable to first ten. |
| “36CFR Section 1.5” | 10 / 10 / 19 | Laws and Policies appeared at rank 1 (fused rank 9), with another policies passage originally at rank 17. | Full union changed the ordering and recovered one top-four passage from outside the first ten. |
| “What are the best restaurants in Paris?” | 10 / 10 / 19 | Yellowstone Lodging and Places to Go were returned for this out-of-domain request. | Full union's top four were all outside first ten; first ten produced a different, also Yellowstone-only set. |
| “zzzxqv987654” | 10 / 0 / 10 | Generic Operating Dates and Laws and Policies passages were still returned by semantic retrieval. | Same top-four ordering; no lexical candidates. |

Negative cross-encoder logits are retained as ranking scores only. They are **not** classified as irrelevant by a threshold; likewise, a positive or high score is not a confidence or answerability estimate. Out-of-domain and nonsense queries still return corpus candidates because retrieval/reranking has no abstention stage. The Paris result demonstrates out-of-domain retrieval behavior, not evidence that the cross-encoder judged those passages relevant.

Other observed limitations include repeated or neighboring fragments from the same document, entity/topic confusion in “Dogs leash,” and residual corpus noise. Full-union scoring can recover a candidate ranked below the first ten (winter and the legal citation in this run), but costs more inference time and did not change every query's top four. There are no formal precision/recall, MRR, or nDCG claims because no labeled relevance judgments exist.

The metadata-filtered “Dogs leash” probe with `document_id=yellowstone-pets` returned two candidates, both retaining the requested document identity and source citations. A filter for a nonexistent document returned zero semantic candidates, zero lexical candidates, and zero fused results. An empty query request raised `ValueError` before retrieval. Repeated natural-language requests retained identical reranked chunk ordering across their three measured repetitions.

## Test and experiment commands

Run offline tests without model downloads/network access:

```text
python -m pytest -q tests/test_retrieval_integration.py
```

Run the actual corpus experiment after model snapshots are available locally (first use may require downloads):

```text
python -m experiments.retrieval_integration_demo --output /tmp/traveliq-retrieval-integration.json
```

The JSON output is deliberately directed outside the repository by default usage; it records per-execution latency, counts, pair lengths, and rankings in addition to the aggregate facts above.

## Phase boundary

Phase 3.6.7 establishes request propagation, structural invariants, evidence integrity, model identity, read-only corpus behavior, and measured runtime trade-offs. Full-union reranking is the current **provisional operating default**, not a relevance-validated production choice. This phase does **not** establish retrieval relevance, answer quality, confidence calibration, abstention behavior, or a quality-validated candidate pool. Phase 3.7 is the next formal relevance-evaluation phase, conditional on final checkpoint validation, and requires labeled judgments before formal relevance metrics or quality targets are reported.
