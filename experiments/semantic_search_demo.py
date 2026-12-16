
import time
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"

QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)

device = "mps" if torch.backends.mps.is_available() else "cpu"

model = SentenceTransformer(
    MODEL_NAME,
    device=device,
    trust_remote_code=False
)

query = "Where can I take my dog in Yellowstone?"

passages = [
    "Pets are permitted in certain developed areas of Yellowstone.",
    "Dogs must be restrained on a leash.",
    "Old Faithful is a famous geyser in Yellowstone.",
    "Winter temperatures can fall below freezing.",
    "Python is a popular programming language."
]

start = time.perf_counter()

query_vector = model.encode(
    QUERY_INSTRUCTION + query,
    normalize_embeddings=True,
    convert_to_numpy=True
)

passage_vectors = model.encode(
    passages,
    normalize_embeddings=True,
    convert_to_numpy=True
)

embedding_seconds = time.perf_counter() - start

# Cosine similarity using normalized vectors
start = time.perf_counter()

scores = passage_vectors @ query_vector

search_seconds = time.perf_counter() - start

results = sorted(
    zip(passages, scores),
    key=lambda item: item[1],
    reverse=True
)

print("Device:", device)
print("Model:", MODEL_NAME)
print("Query:", query)
print("Query shape:", query_vector.shape)
print("Passage matrix shape:", passage_vectors.shape)
print("Embedding seconds:", round(embedding_seconds, 4))
print("Search milliseconds:", round(search_seconds * 1000, 4))

print("\nRanked results:")

for rank, (passage, score) in enumerate(results, 1):
    print(f"{rank}. {score:.4f} | {passage}")
