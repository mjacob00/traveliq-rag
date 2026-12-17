
import re
from time import perf_counter

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """Simple, deterministic lexical tokenizer."""
    return re.findall(r"\b\w+\b", text.lower())


# Synthetic passages for learning purposes.
# These are not authoritative Yellowstone regulations.
documents = [
    "Pets are permitted in certain developed areas of Yellowstone.",
    "Old Faithful is a famous geyser in Yellowstone.",
    "Dogs must be restrained on a leash.",
    "Winter temperatures can fall below freezing.",
    "Python is a popular programming language.",
]

queries = [
    "Where can I take my dog in Yellowstone?",
    "Dogs leash",
    "Old Faithful geyser",
    "Python programming",
    "Quantum computing",
]

# Build the lexical index once.
start = perf_counter()

tokenized_documents = [
    tokenize(document) for document in documents
]

bm25 = BM25Okapi(
    tokenized_documents,
    k1=1.5,
    b=0.75,
)

index_ms = (perf_counter() - start) * 1000

print("BM25 configuration")
print("------------------")
print(f"Documents: {len(documents)}")
print(f"Vocabulary size: {len(bm25.idf)}")
print(f"Average document length: {bm25.avgdl:.2f}")
print(f"k1: {bm25.k1}")
print(f"b: {bm25.b}")
print(f"Index build: {index_ms:.4f} ms")

print("\nTokenized documents:")
for index, tokens in enumerate(tokenized_documents, 1):
    print(f"{index}: {tokens}")

for query in queries:
    query_tokens = tokenize(query)

    start = perf_counter()
    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(documents)),
        key=lambda i: (-scores[i], i),
    )

    search_ms = (perf_counter() - start) * 1000

    print("\n" + "=" * 70)
    print(f"Query: {query}")
    print(f"Query tokens: {query_tokens}")
    print(f"Search latency: {search_ms:.4f} ms")

    matched_terms = set(query_tokens) & set(bm25.idf)

    print(f"Matched vocabulary: {sorted(matched_terms)}")

    if not matched_terms:
        print("No lexical matches found.")

    print("\nRanked results:")

    for rank, index in enumerate(ranked_indices, 1):
        matches = (
            set(query_tokens)
            & set(tokenized_documents[index])
        )

        print(
            f"{rank}. Score: {scores[index]:.4f} | "
            f"{documents[index]}"
        )
        print(f"   Matched terms: {sorted(matches)}")
