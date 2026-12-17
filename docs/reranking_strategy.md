# Cross-encoder reranking strategy

## Architecture

TravelIQ uses a bi-encoder for broad candidate retrieval and a cross-encoder for candidate reordering. The existing semantic retriever embeds the question and compares it with precomputed chunk vectors; BM25 provides a lexical channel. `HybridRetriever` deduplicates both channels and applies weighted reciprocal-rank fusion (RRF). The cross-encoder then scores the original question together with each original passage. It does not replace retrieval or ingest/chunk data.

## Public contracts

`src/reranker.py` provides immutable `RerankerConfig`, `RerankerRequest`, `RerankerIdentity`, `RerankerResult`, `RerankerTelemetry`, `RerankerResponse`, and `RerankerProtocol` contracts. `SentenceTransformerCrossEncoderReranker` is the provider implementation. Models and tokenizers are dependency-injectable for offline tests.

The default model is `cross-encoder/ms-marco-MiniLM-L6-v2`. The default is up to 20 candidates, final `top_k=4`, batch size 8, and pair limit 512. Scoring mode is explicitly `raw-logit`; query instructions from the BGE embedding model are not used.

## Experiment results

The earlier Phase 3.6.6 exploratory MPS run used eight questions and 124 candidate occurrences. The maximum complete pair was 413 tokens, so no pair required truncation. Median top-10 reranking inference was 71.198 ms (106.817 ms end-to-end); full-union reranking was 111.544 ms (150.181 ms end-to-end). That run predates the pinned Phase 3.6.7 integration benchmark below; keep its values as historical measurements, not directly comparable hardware-independent targets.

Observed changes include:

- Natural-language Pet Regulations evidence moved from fused rank 3 to reranked rank 1.
- The “Dogs leash” Pet Regulations passage moved from rank 2 to rank 3.
- A regulatory citation moved from fused rank 9 to reranked rank 1.
- A winter passage was recovered from fused rank 13 to reranked rank 1.
- Out-of-domain questions still received apparently irrelevant candidates.

These examples are not a formal relevance evaluation.

### Phase 3.6.7 pinned integration benchmark

The warm actual-corpus integration run used the immutable cross-encoder revision documented below, MPS, eight questions repeated three times (24 measured executions), strict pair validation, and one model instance reused throughout. The median full-union reranking inference was 109.840 ms and complete retrieval plus full-union reranking was 131.034 ms; first-ten reranking medians were 70.671 ms and 88.678 ms respectively. The largest complete pair was 413 tokens and no pair was truncated. Details, per-question rankings, candidate counts, percentiles, and integrity fingerprints are in [docs/retrieval_integration_report.md](retrieval_integration_report.md).

## Candidate selection

The CLI uses the full unique semantic/BM25 candidate union by default. `--fused-candidates` limits the pool for comparison. `--candidate-limit` / `--reranker-candidates` limits candidates actually sent to the cross-encoder. Top-10 is a lower-cost comparison budget; full-union reranking can recover candidates outside the fused top 10 but has additional inference cost.

## Model reproducibility

The verified cross-encoder identity is `cross-encoder/ms-marco-MiniLM-L6-v2` at immutable revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`. The pinned full-union CLI invocation is:

```text
python -m src.reranker --query "Where can I take my dog in Yellowstone?" --strategy recursive --semantic-candidates 10 --lexical-candidates 10 --rrf-k 60 --semantic-weight 1 --lexical-weight 1 --candidate-limit 20 --top-k 4 --model-name cross-encoder/ms-marco-MiniLM-L6-v2 --model-revision 233902d25c440f23af6f7d6e94d2946bac0bee0a --device auto --truncation-policy strict --json
```

The implementation accepts `--revision`/`--model-revision`, reads supported model metadata, and checks verified Hugging Face local snapshot metadata for a commit hash. It never invents a revision or substitutes the BGE revision. If no revision can be established, telemetry reports `experimental` execution and an unavailable revision rather than implying reproducibility. The exact revision above was loaded and reported as pinned during Phase 3.6.7.

## Tokens and scoring

The implementation uses the cross-encoder tokenizer and validates complete question-passage pairs including special tokens. The effective pair limit is the lowest of configuration, model, tokenizer, and config limits, capped at 512. Strict mode rejects any over-limit pair. Passage-only truncation is opt-in; it retains the complete question and rebuilds the text from leading passage tokens, while preserving the original candidate text and metadata in results.

Oversized questions are rejected; the implementation never silently truncates a question. Pair telemetry reports original length, scoring length, removed token count, and truncated pair count.

## Score interpretation and risks

Cross-encoder raw logits are ranking scores only. They are not sigmoid probabilities, calibrated confidence, or evidence-sufficiency judgments. There is no relevance threshold or abstention logic. Remaining risks include entity confusion, repeated/document-fragment ambiguity, and irrelevant candidates for out-of-domain or malformed questions.

## Future work

Phase 3.7 will add labeled judgments and aggregate ranking metrics before
deciding whether to retain or change the current **provisional full-union
default**. The first-10 pool is a lower-latency comparison, not a relevance
baseline. Phase 3.7 begins after final checkpoint validation; this phase's
integration measurements do not establish formal retrieval quality.
