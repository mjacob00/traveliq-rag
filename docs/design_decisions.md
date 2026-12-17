# TravelIQ design decisions

## HTML-to-Markdown extraction and policy-page duplication

### Confirmed defect

The 2026-12-15 Yellowstone policy corpus was inflated by the HTML extraction
algorithm in `src/ingestion.py`. It selected every heading, paragraph, and list
item and called `get_text()` on each node independently. Nested `<li>` nodes are
allowed to contain `<ul>`/`<ol>` descendants, so the outer list item and each
ancestor in the commercial-tour subsection returned the complete descendant
subtree. The inner items were then emitted again by the separate `find_all("li")`
pass. This is repeated parent/child traversal, not repeated source text and not
chunk overlap.

The raw HTML contains one diagnostic copy of:

```text
groups are prohibited from conducting tour activities
```

The reconstructed former extraction produced four copies in the processed policy
text. Fixed and recursive chunking found five matching chunks, while section-aware
chunking found seven. Section-aware chunks 71 and 73 had identical 357-token
text because the duplicated policy subtree had been emitted twice as one large
scope.

### Correction

The ingestion extractor now walks DOM nodes in document order:

- headings retain their original h1-h6 Markdown hierarchy;
- paragraphs emit once;
- list items emit direct text and inline children, excluding nested lists;
- nested lists and tables are traversed as separate structured nodes;
- table rows become Markdown table rows;
- container nodes (`article`, `section`, `div`, `main`) are traversed recursively
  without calling `get_text()` on the container itself;
- exact text repetition in the HTML is preserved; extraction does not perform
  indiscriminate string deduplication.

This separates ancestor structure from descendant content. It also prevents
nested list items from being emitted through both a parent subtree and a later
standalone traversal. The source metadata and SHA-256 content-hash behavior are
unchanged, and local reprocessing continues to preserve metadata while
recalculating the text hash.

### Internal duplication validation

`src/validate_corpus.py` now reports exact repeated blocks of at least 120
characters and an exact repeated-sentence document as warning-level
`internal_duplication` findings. Results include occurrence counts and a
representative sample. Duplicate document hashes remain a separate
`duplicate_content_hash` warning, and duplicate document IDs remain critical.

The validator is not an extraction oracle: it does not classify repeated
regulatory language as invalid. A warning means that source text deserves review.
The 20-document rerun has no internal-duplication or duplicate-document-hash
findings after the traversal correction.

### Reprocessing results

The cached raw HTML was reprocessed with `--reprocess-local`; no downloads were
made.

| Policy document | Before | After |
| --- | ---: | ---: |
| Reconstructed text characters | 192,871 | 144,259 |
| Text words | 30,833 | 22,609 |
| Diagnostic phrase occurrences | 4 | 1 |
| Content hash mismatch | — | None |

The policy document size drops because the former extractor repeated nested
policy sections, not because the correction removes legitimate source text.

### Chunking before and after

The regenerated baseline report is for fixed, recursive, and section-aware only;
section-aware v2 and embeddings were not run.

| Strategy | Before chunks | Before mean | Before median | Before duplicates | After chunks | After mean | After median | After duplicates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 213 | 376.7 | 400 | 0 | 216 | 372.3 | 400 | 0 |
| Recursive | 231 | 353.3 | 377 | 0 | 223 | 363.8 | 384 | 0 |
| Section-aware | 616 | 119.8 | 71.5 | 5 | 223 | 363.8 | 384 | 0 |

Diagnostic phrase matches changed from 5/5/7 across fixed, recursive, and
section-aware to 1/1/1. Section-aware no longer emits the 357-token duplicated
policy passage.

### Validation and tests (historical defect-fix checkpoint)

At the time of this ingestion-fix checkpoint, the corpus report had 20
processed documents and 20 registered IDs, with zero critical failures and
zero internal-duplication warnings. The then-current pytest suite had 39
passing tests, including nested article/div/section/list
coverage, table and heading preservation, legitimate source repetition,
internal duplication detection, and existing retry/local reprocessing behavior.

This historical test count is not the current project baseline. The later
Phase 3.6 release-readiness checkpoint reports 331 passing tests; see
[docs/retrieval_integration_report.md](retrieval_integration_report.md).

### Remaining concerns

Repeated regulatory wording that appears legitimately in the source can still
produce exact duplicate paragraphs. Corpus validation emits warnings for review,
but does not remove or rewrite source text. Raw HTML structure and table layouts
can vary across NPS pages, so extraction should continue to be tested with
representative nested sections and non-content containers. No section-aware v2
optimization or embedding generation was performed in this ingestion-defect fix.
