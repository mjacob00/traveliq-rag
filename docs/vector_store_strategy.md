# Vector-store strategy

## Scope and provider boundary

Phase 3.3 adds a local persistent vector index for the validated Phase 3.2
artifacts. `VectorStore` is the provider-neutral contract; `ChromaVectorStore`
is the current adapter. Ingestion, chunking, and embedding generation are
unchanged. No model is loaded or invoked by indexing or retrieval: stored and
query vectors are supplied explicitly, and Chroma collections are created with
`embedding_function=None`.

The local database defaults to `data/vector_store/index`, while the experimental
Chroma database remains under `data/vector_store/demo`. Each chunking strategy
has an independent collection, configured for cosine distance. Chunk text,
source identifiers, URLs, titles, categories, content hashes, embedding-input
checksums, and available section paths are retained as documents or metadata.
Chroma metadata values are scalar; section-path structures are serialized as
JSON strings.

## Artifact and compatibility checks

Before indexing, the loader checks the source chunk checksum against the
embedding report, each chunk's text hash, non-empty unique IDs, row-aligned
manifest provenance and embedding-input checksums, vector count and dimension,
float32 dtype, finite values, L2 normalization, and successful report
validation. The index fingerprint includes the model name and resolved model
revision, embedding artifact fingerprint, source JSONL, vector array, manifest,
report checksums, strategy, and dimension.

Query vectors must be one-dimensional, normalized float32 vectors of the
collection dimension. The caller must provide the same model name and resolved
revision used to build the collection. A mismatch fails explicitly rather than
silently comparing incompatible vectors.

## Versioning, recovery, and commands

An index build creates a new uniquely named collection, writes batches, then
checks stored count, IDs, documents, metadata, vectors, collection identity,
and cosine configuration. Only after every requested strategy has prepared
successfully does the application atomically replace the active-collection
registry. If preparation fails, the current registry remains unchanged; an
incomplete staged collection may remain as an inactive orphan and is not
retrieved. Old collection versions are retained; cleanup is intentionally not
automated.

An unchanged, valid active index is skipped. Changed or corrupted active data
requires an explicit `--rebuild`, which publishes a newly validated version
without deleting the previous collection. The CLI writes a JSON run report with
per-strategy counts, fingerprints, timings, validation results, and errors; a
failed operation exits nonzero. Use `--validate-only` to validate source
artifacts and compare them with active collections without writing index rows.
If a strategy has never been indexed, it is reported as `not_indexed`.

Typical local commands, run from the repository root:

```text
python -m src.vector_store --strategy all
python -m src.vector_store --strategy all --validate-only
python -m src.vector_store --strategy recursive --rebuild
```

Generated database files and reports are ignored by Git through the existing
`data/vector_store/*` rule. Offline tests use temporary persistent databases
and deterministic synthetic vectors; they require neither model downloads nor
network services.

## Experimental retrieval observations

A qualitative search check was run against the existing experimental recursive
collection (223 records), not the new production index. For the tested dog
regulations, winter travel, bison safety, and wheelchair-accessibility queries,
the most relevant-looking document ranked first. The bison-safety result also
showed nearby bear- and elk-safety passages in the lower ranks, so safety-topic
retrieval can be ambiguous and needs targeted evaluation.

An out-of-domain Paris restaurant query still returned Yellowstone dining and
operating-hours passages at cosine similarities of roughly 0.42–0.43. These
scores are not calibrated confidence values; nearest-neighbor search always
returns matches when the collection is nonempty. This layer does not implement
an abstention threshold, evidence sufficiency check, or answer generation, so
those safeguards remain future work. The small qualitative sample is an
observation, not a relevance benchmark or a claim of general retrieval quality.

## Future portability

The protocol isolates the common operations—index, similarity search, lookup,
statistics, and validation—so a future AWS OpenSearch adapter could be added
without changing chunking or embedding generation. This is an architectural
option, not a measured migration guarantee: OpenSearch would require a separate
implementation for index mappings, metadata/filter semantics, vector search
configuration, persistence/operations, and provider-specific tests. The
current phase remains local-first and introduces no cloud resources or paid
services.
