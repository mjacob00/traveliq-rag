import json
from pathlib import Path

import chromadb
import numpy as np

CHUNK_FILE = Path("data/chunks/recursive.jsonl")
VECTOR_FILE = Path("data/embeddings/recursive.npy")
MANIFEST_FILE = Path(
    "data/embeddings/recursive.manifest.jsonl"
)

DB_PATH = "data/vector_store/demo"
COLLECTION_NAME = "traveliq_recursive_demo"


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


# 1. Load existing artifacts
chunks = read_jsonl(CHUNK_FILE)
manifest = read_jsonl(MANIFEST_FILE)
vectors = np.load(VECTOR_FILE, allow_pickle=False)

print("Chunks:", len(chunks))
print("Manifest records:", len(manifest))
print("Vector shape:", vectors.shape)

assert len(chunks) == len(manifest) == len(vectors)
assert vectors.shape == (223, 384)
assert np.isfinite(vectors).all()

# Verify chunk-to-vector alignment
for chunk, record in zip(chunks, manifest):
    assert chunk["chunk_id"] == record["chunk_id"]

# 2. Initialize persistent database
client = chromadb.PersistentClient(path=DB_PATH)

# 3. Create collection
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=None,
    configuration={
        "hnsw": {
            "space": "cosine"
        }
    }
)

# 4. Store existing embeddings
collection.upsert(
    ids=[c["chunk_id"] for c in chunks],
    embeddings=vectors.tolist(),
    documents=[c["text"] for c in chunks],
    metadatas=[
        {
            "document_id": c["document_id"],
            "title": c["title"],
            "source_url": c["source_url"],
            "category": c["category"],
            "strategy": "recursive"
        }
        for c in chunks
    ]
)

# 5. Validate database records
print("\nCollection:", collection.name)
print("Database path:", DB_PATH)
print("Record count:", collection.count())

assert collection.count() == len(chunks)

# 6. Retrieve a record by ID
record = collection.get(
    ids=[chunks[0]["chunk_id"]],
    include=["documents", "metadatas", "embeddings"]
)

print("\nFirst stored record")
print("ID:", record["ids"][0])
print("Metadata:", record["metadatas"][0])
print("Text preview:", record["documents"][0][:300])
print("Embedding dimensions:", len(record["embeddings"][0]))

assert np.allclose(
    record["embeddings"][0],
    vectors[0],
    atol=1e-6
)

print("\nChromaDB storage validation: PASS")