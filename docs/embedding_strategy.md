# TravelIQ embedding strategy

## Phase 3.2 scope

At Phase 3.2, embedding generation was an offline step between chunk JSONL and
the then-future retrieval store. The later Phase 3.3 added persistent ChromaDB
collections; embedding generation itself remains offline and does not modify
ingestion/chunking or call a hosted/paid embedding API. The input remains each
chunk's `embedding_text`, preserving heading context created by the chunker.

## Model selection

TravelIQ uses `BAAI/bge-small-en-v1.5`, pinned for the validated active indexes
to immutable revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. It is a compact,
English sentence-embedding model with a 384-dimensional output; the measured
local environment provides normalized float32 vectors on both CPU and Apple
MPS. The model's query instruction is applied only to query inputs:

> Represent this sentence for searching relevant passages:

Document text is embedded verbatim from `embedding_text`, without that query
prefix. `trust_remote_code=False` is explicit. The provider uses the supported
`get_embedding_dimension()` API rather than a deprecated dimension accessor.

## Provider and input contract

`EmbeddingProvider` isolates `embed_documents`, `embed_query`, and
`embedding_dimension` from Sentence Transformers. The
`SentenceTransformerEmbeddingProvider` loads a model at most once per instance,
supports a model name, optional Hub revision, `auto`/`cpu`/`mps` device and
configurable batch size (default 16). `auto` prefers MPS when PyTorch reports it
available and otherwise selects CPU. Explicit unavailable MPS is an error.
Unexpected model-loading and inference failures are propagated rather than
converted to empty results.

Blank values are rejected. The provider counts the actual tokenizer IDs for
the complete document or query input, including special tokens and the query
instruction, and rejects values beyond the configured 512-token limit or the
model's own sequence limit. Encoding never opts into truncation. Embeddings are
normalized to L2 norm 1 and validated as finite float32 values of the reported
dimension.

## CPU and MPS benchmark

The recorded local benchmark used the 223 recursive chunks, batch size 16, and
the same BGE model on a MacBook M1/arm64 environment. These are measurements
from this experiment, **not production SLAs or guarantees**:

| Measurement | CPU | MPS |
| --- | ---: | ---: |
| Median time to embed 223 chunks | 5.0732 s | 2.9410 s |
| Throughput | 43.96 chunks/s | 75.83 chunks/s |
| Median query embedding latency | 24.26 ms | 8.29 ms |

Mean CPU/MPS vector cosine agreement was 1.0; the minimum was 0.9999999. The
prototype therefore found MPS faster on this host without a meaningful
observed representation difference. Results can vary with hardware, model
revision, software versions, thermal state, and workload.

## Recursive versus section-aware V1 experiment

The generated recursive and section-aware V1 artifacts were compared row by
row using their chunk JSONL files and normalized 384-dimensional vectors. Both
strategies produced 223 chunks. Chunk `text` was identical for all 223/223
paired rows, but `embedding_text` was identical for 0/223. The vectors were not
exactly equal and were not approximately equal under the comparison's
`atol=1e-6`, `rtol=0` check. Their mean pairwise cosine agreement was
0.98807704, with a minimum of 0.89166665.

The cause is section-aware V1's heading-context prefix, not changed source
chunk content or metadata formatting by itself. Recursive spans are created
without a section path, so their `embedding_text` is the chunk text. V1 first
splits the same source text into heading scopes and records each scope's
`section_path`; `_embedding_text_for_span()` then prefixes the path, joined
with ` > `, and a blank line before the chunk text. For example, a V1 embedding
input can begin `# Accessibility\n\n` followed by the chunk text. In a chunk
whose text already begins with that heading, this repeats the heading in the
model input; for later chunks in that scope, it supplies the otherwise absent
heading context. The metadata field `section_path` is not independently
consumed by the embedding model: its values affect vectors only because the
chunker serializes that context into `embedding_text`. No other content rewrite
is needed to explain the measured differences.

Cosine agreement measures geometric similarity between paired vectors, not
whether either strategy retrieves relevant evidence for real Yellowstone
questions. A high average can coexist with meaningful per-row differences, as
the lower minimum illustrates; neither this comparison nor vector similarity
establishes retrieval effectiveness. Keep all four strategies—fixed,
recursive, section-aware V1, and section-aware V2—for controlled retrieval
evaluation in Phase 3.7, using the same queries, relevance labels, retrieval
configuration, and ranking metrics before selecting a strategy.

## Semantic retrieval experiment

`experiments/semantic_search_demo.py` is preserved as a qualitative wiring
check. It compares one pet-related Yellowstone question with five hand-written
passages and ranks them using dot products of normalized vectors. It is not a
retrieval evaluation over the 20-document corpus: it has no labeled relevance
set, recall/MRR/nDCG measure, or statistical comparison. It is useful for
confirming query instruction, vector shapes, and cosine-equivalent ranking, but
does not establish retrieval quality. In the recorded MPS run, the passage
"Pets are permitted in certain developed areas of Yellowstone." ranked first
(0.7697), while the unrelated Old Faithful passage ranked second (0.5756) and
the leash passage ranked third (0.4842). This illustrates why a tiny hand-picked
demo is only a wiring check, not a relevance benchmark. A representative
labeled evaluation is still required before selecting a production retrieval
configuration.

## Normalization and similarity

For unit-normalized query and document vectors, cosine similarity reduces to
their dot product:

$$
\operatorname{cosine}(q, d) = \frac{q \cdot d}{\|q\|_2\,\|d\|_2} = q \cdot d
\quad \text{when } \|q\|_2 = \|d\|_2 = 1.
$$

The normalized float32 output makes dot-product ranking straightforward for a
future local retrieval implementation. This phase only writes arrays and
manifests; it does not add a vector database or retrieval service.

## Artifacts and traceability

Run one strategy or all strategies from the repository root:

```text
python -m src.embeddings --strategy recursive --revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a --device auto --batch-size 16
python -m src.embeddings --strategy all --revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a --device auto --batch-size 16
```

For each selected strategy, the pipeline writes `<strategy>.npy` and
`<strategy>.manifest.jsonl` under `data/embeddings/`. Manifest row indexes match
array rows and carry chunk/document IDs, title, source URL, section path,
content hash, and a SHA-256 checksum of the exact `embedding_text` input.
`embedding_report.json` records requested and resolved model revision where
available, package versions, selected device, batch/input configuration, source
JSONL checksum, vector count/dimension/dtype, norm statistics, load and
generation timing, throughput, output sizes, artifact fingerprints, and
validation outcomes. Each fingerprint includes source bytes, strategy, model
revision, embedding configuration, and relevant library versions.

Arrays and manifests are first written to temporary files and reloaded for
integrity checks. The pipeline publishes only after all selected strategy
outputs pass their gates; generation/validation failures do not replace
previous outputs. Existing artifacts are never silently reused. A changed
source checksum or model/configuration changes the artifact fingerprint, and
each CLI run computes fresh vectors regardless.

## Model versioning and re-indexing

For repeatable indexes, pass an immutable Hub commit as `--revision` and retain
the resulting report with the generated artifact set. The resolved revision is
recorded when exposed by the downloaded model metadata; it may be unavailable
for some local/custom model layouts. Re-embed all affected chunks after a model
or revision change, changes to `embedding_text`, tokenizer/model sequence
behavior, query instruction, normalization policy, or embedding dimensions.
Do not mix vectors from different model revisions in one retrieval index.

The report's source checksum and configuration fingerprint make stale inputs
visible; current behavior is deliberately recompute-not-cache. Generation is
offline and makes no per-request API charge. Local costs are model download and
storage, CPU/GPU time, memory, and the operational cost of re-embedding and
validating after model or corpus changes. The small model reduces local compute
and storage relative to larger encoders, but quality must be assessed against
the Yellowstone relevance set before treating that tradeoff as suitable.

## Quality gates

Before publication, validate vector/chunk count, model dimension (384 for the
selected BGE model), float32 dtype, finiteness, unit norms, unique and complete
chunk IDs, manifest order/index alignment, and source-input checksums. Token
validation happens before encoding with truncation disabled. Any failed gate
causes a nonzero CLI exit and prevents the report from marking the run
successful.
