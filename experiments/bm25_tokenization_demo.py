
import re
from time import perf_counter

from rank_bm25 import BM25Okapi


DOCUMENTS = [
    "Pets are permitted in certain developed areas of Yellowstone.",
    "Old Faithful is a famous geyser in Yellowstone.",
    "Dogs must be restrained on a leash.",
    "Winter temperatures can fall below freezing.",
    "Python is a popular programming language.",
]

QUERIES = [
    "Where can I take my dog in Yellowstone?",
    "Dogs leash",
    "Old Faithful geyser",
    "Python programming",
    "Quantum computing",
]

# Experimental stop-word list.
# Preserve negation and regulatory terms.
STOP_WORDS = {
    "a", "an", "the", "is", "are", "be",
    "in", "on", "of", "to", "and", "or",
    "where", "what", "how", "can", "i",
    "my", "you", "your", "it", "for",
}

# Deliberately limited normalization for this experiment.
# This is not a general-purpose stemmer.
NORMALIZATION = {
    "dogs": "dog",
    "pets": "pet",
    "leashes": "leash",
    "areas": "area",
    "temperatures": "temperature",
}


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


for strategy in ["baseline", "stopwords", "normalized"]:
    print("\n" + "=" * 70)
    print(f"Strategy: {strategy}")
    print("=" * 70)

    start = perf_counter()

    corpus = [
        tokenize(document, strategy)
        for document in DOCUMENTS
    ]

    bm25 = BM25Okapi(corpus, k1=1.5, b=0.75)

    build_ms = (perf_counter() - start) * 1000

    print(f"Vocabulary: {len(bm25.idf)}")
    print(f"Average document length: {bm25.avgdl:.2f}")
    print(f"Index build: {build_ms:.4f} ms")

    for query in QUERIES:
        query_tokens = tokenize(query, strategy)

        start = perf_counter()
        scores = bm25.get_scores(query_tokens)

        # Retain only documents with actual lexical matches.
        candidates = [
            i for i, tokens in enumerate(corpus)
            if set(query_tokens) & set(tokens)
        ]

        ranked = sorted(
            candidates,
            key=lambda i: (-scores[i], i),
        )

        search_ms = (perf_counter() - start) * 1000

        print(f"\nQuery: {query}")
        print(f"Tokens: {query_tokens}")
        print(f"Search: {search_ms:.4f} ms")

        if not ranked:
            print("No lexical matches.")
            continue

        for rank, i in enumerate(ranked[:3], 1):
            matches = sorted(
                set(query_tokens) & set(corpus[i])
            )

            print(
                f"{rank}. {scores[i]:.4f} | "
                f"{DOCUMENTS[i]}"
            )
            print(f"   Matches: {matches}")
