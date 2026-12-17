
import json
import re
from pathlib import Path
from statistics import median
from time import perf_counter

from rank_bm25 import BM25Okapi


CHUNK_FILE = Path("data/chunks/recursive.jsonl")
TOP_K = 5

STOP_WORDS = {
    "a", "an", "the", "is", "are", "be",
    "in", "on", "of", "to", "and", "or",
    "where", "what", "how", "can", "i",
    "my", "you", "your", "it", "for",
}

NORMALIZATION = {
    "dogs": "dog",
    "pets": "pet",
    "leashes": "leash",
    "areas": "area",
    "temperatures": "temperature",
}

QUERIES = [
    "Where can I take my dog in Yellowstone?",
    "Dogs leash",
    "What should I do if a bison approaches me?",
    "Is Old Faithful wheelchair accessible?",
    "36CFR Section 1.5",
    "What are the best restaurants in Paris?",
]


def tokenize(text: str, strategy: str) -> list[str]:
    tokens = re.findall(r"\b\w+\b", text.lower())

    if strategy in {"stopwords", "normalized"}:
        tokens = [
            token for token in tokens
            if token not in STOP_WORDS
        ]

    if strategy == "normalized":
        tokens = [
            NORMALIZATION.get(token, token)
            for token in tokens
        ]

    return tokens


def load_chunks() -> list[dict]:
    with CHUNK_FILE.open(encoding="utf-8") as file:
        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if not chunks:
        raise ValueError("No chunks found.")

    ids = [chunk["chunk_id"] for chunk in chunks]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs found.")

    return chunks


def run_experiment(chunks: list[dict], strategy: str):
    print("\n" + "=" * 75)
    print(f"Tokenizer: {strategy}")
    print("=" * 75)

    start = perf_counter()

    corpus = [
        tokenize(chunk["text"], strategy)
        for chunk in chunks
    ]

    token_sets = [set(tokens) for tokens in corpus]

    bm25 = BM25Okapi(
        corpus,
        k1=1.5,
        b=0.75,
    )

    build_ms = (perf_counter() - start) * 1000

    print(f"Indexed chunks: {len(corpus)}")
    print(f"Vocabulary: {len(bm25.idf)}")
    print(f"Average lexical tokens: {bm25.avgdl:.2f}")
    print(f"Index build: {build_ms:.3f} ms")

    latencies = []

    for query in QUERIES:
        start = perf_counter()

        query_tokens = tokenize(query, strategy)
        query_terms = set(query_tokens)

        scores = bm25.get_scores(query_tokens)

        candidates = [
            i for i, terms in enumerate(token_sets)
            if query_terms & terms
        ]

        ranked = sorted(
            candidates,
            key=lambda i: (-scores[i], i),
        )[:TOP_K]

        search_ms = (perf_counter() - start) * 1000
        latencies.append(search_ms)

        print("\n" + "-" * 75)
        print(f"Query: {query}")
        print(f"Query tokens: {query_tokens}")
        print(f"Matching chunks: {len(candidates)}")
        print(f"Returned chunks: {len(ranked)}")
        print(f"Search latency: {search_ms:.3f} ms")

        if not ranked:
            print("No lexical matches.")
            continue

        for rank, i in enumerate(ranked, 1):
            chunk = chunks[i]

            matched = sorted(
                query_terms & token_sets[i]
            )

            preview = " ".join(
                chunk["text"].split()
            )[:300]

            print(
                f"\nRank {rank} | "
                f"BM25: {scores[i]:.4f}"
            )
            print(f"Title: {chunk['title']}")
            print(f"Document: {chunk['document_id']}")
            print(f"Chunk ID: {chunk['chunk_id']}")
            print(f"Matches: {matched}")
            print(f"Preview: {preview}")

    print(
        f"\nMedian search latency: "
        f"{median(latencies):.3f} ms"
    )


def main():
    chunks = load_chunks()

    print(f"Corpus: {CHUNK_FILE}")
    print(f"Chunks loaded: {len(chunks)}")
    print(
        f"Unique documents: "
        f"{len({c['document_id'] for c in chunks})}"
    )

    for strategy in [
        "baseline",
        "stopwords",
        "normalized",
    ]:
        run_experiment(chunks, strategy)


if __name__ == "__main__":
    main()
