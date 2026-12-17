
import time
import chromadb
import numpy as np
import torch

from sentence_transformers import SentenceTransformer

DB_PATH = "data/vector_store/demo"
COLLECTION_NAME = "traveliq_recursive_demo"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"

QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)

TOP_K = 5

# 1. Reopen the existing database.
# Do not create or insert any records.

client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_collection(
    name=COLLECTION_NAME,
    embedding_function=None
)

print("Collection:", collection.name)
print("Persisted records:", collection.count())
print("Collection configuration:", collection.configuration)

assert collection.count() == 223

print("Persistence validation: PASS")

# 2. Load the same embedding model and revision.

device = "mps" if torch.backends.mps.is_available() else "cpu"

model = SentenceTransformer(
    MODEL_NAME,
    revision=MODEL_REVISION,
    device=device,
    trust_remote_code=False
)

print("\nEmbedding device:", device)
print("Embedding dimensions:", model.get_embedding_dimension())

# 3. Define sample questions.

questions = [
    "Where can I take my dog in Yellowstone?",
    "Can I visit Yellowstone during winter?",
    "What should I do if I encounter a bison?",
    "Is Old Faithful wheelchair accessible?",
    "What is the best restaurant in Paris?"
]

# 4. Generate query embeddings and search.

for question in questions:

    print("\n" + "=" * 70)
    print("QUESTION:", question)

    start = time.perf_counter()

    query_vector = model.encode(
        QUERY_INSTRUCTION + question,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    embedding_ms = (time.perf_counter() - start) * 1000

    assert query_vector.shape == (384,)
    assert np.isfinite(query_vector).all()

    start = time.perf_counter()

    results = collection.query(
        query_embeddings=[query_vector.tolist()],
        n_results=TOP_K,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    search_ms = (time.perf_counter() - start) * 1000

    print(f"Query embedding: {embedding_ms:.2f} ms")
    print(f"Database search: {search_ms:.2f} ms")

    for i in range(len(results["ids"][0])):

        metadata = results["metadatas"][0][i]
        document = results["documents"][0][i]
        distance = results["distances"][0][i]

        similarity = 1.0 - distance

        print(f"\nRank {i + 1}")
        print("Title:", metadata["title"])
        print("Document ID:", metadata["document_id"])
        print(f"Distance: {distance:.4f}")
        print(f"Similarity: {similarity:.4f}")
        print("Source:", metadata["source_url"])
        print("Passage:", document[:350])

print("\nSemantic search experiment: COMPLETE")
