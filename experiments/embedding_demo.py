
import time
import torch
import numpy as np
from sentence_transformers import SentenceTransformer

device = "mps" if torch.backends.mps.is_available() else "cpu"

print("Device:", device)

start = time.perf_counter()

model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5",
    device=device,
    trust_remote_code=False
)

print("Model load seconds:", round(time.perf_counter() - start, 3))
print("Embedding dimensions:", model.get_embedding_dimension())
print("Max sequence length:", model.max_seq_length)

text = "Where can I take my dog in Yellowstone?"

start = time.perf_counter()

embedding = model.encode(
    text,
    normalize_embeddings=True,
    convert_to_numpy=True
)

print("Input:", text)
print("Shape:", embedding.shape)
print("Data type:", embedding.dtype)
print("First 10 values:", embedding[:10])
print("Vector norm:", np.linalg.norm(embedding))
print("Memory bytes:", embedding.nbytes)
print("Inference seconds:", round(time.perf_counter() - start, 3))

assert embedding.shape == (384,)
assert np.isfinite(embedding).all()
assert np.isclose(np.linalg.norm(embedding), 1.0, atol=1e-5)

print("Embedding validation: PASS")
