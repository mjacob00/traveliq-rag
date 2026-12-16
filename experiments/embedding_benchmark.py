
import json
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHUNK_FILE = Path("data/chunks/recursive.jsonl")
BATCH_SIZE = 16
RUNS = 3

QUERY = (
    "Represent this sentence for searching relevant passages: "
    "Where can I take my dog in Yellowstone?"
)

chunks = [
    json.loads(line)
    for line in CHUNK_FILE.read_text().splitlines()
    if line.strip()
]

texts = [chunk["embedding_text"] for chunk in chunks]

devices = ["cpu"]

if torch.backends.mps.is_available():
    devices.append("mps")


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()


def benchmark(device):
    print(f"\n{'=' * 50}")
    print("Device:", device)
    print("Chunks:", len(texts))
    print("Batch size:", BATCH_SIZE)

    start = time.perf_counter()

    model = SentenceTransformer(
        MODEL_NAME,
        device=device,
        trust_remote_code=False
    )

    synchronize(device)
    load_seconds = time.perf_counter() - start

    # Validate token lengths before encoding.
    for text in texts:
        tokens = model.tokenizer(
            text,
            add_special_tokens=True,
            truncation=False
        )["input_ids"]

        if len(tokens) > model.max_seq_length:
            raise ValueError("Oversized embedding input")

    # Warm up document and query inference.
    model.encode(
        texts[:BATCH_SIZE],
        normalize_embeddings=True
    )

    model.encode(
        QUERY,
        normalize_embeddings=True
    )

    synchronize(device)

    document_timings = []
    query_timings = []

    for run in range(RUNS):
        synchronize(device)
        start = time.perf_counter()

        vectors = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        synchronize(device)

        elapsed = time.perf_counter() - start
        document_timings.append(elapsed)

        print(f"Document run {run + 1}: {elapsed:.4f}s")

    for _ in range(10):
        synchronize(device)
        start = time.perf_counter()

        model.encode(
            QUERY,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        synchronize(device)

        query_timings.append(
            time.perf_counter() - start
        )

    median_seconds = float(np.median(document_timings))
    throughput = len(texts) / median_seconds

    norms = np.linalg.norm(vectors, axis=1)

    assert vectors.shape == (len(texts), 384)
    assert np.isfinite(vectors).all()
    assert np.allclose(norms, 1.0, atol=1e-5)

    print("\nBenchmark summary")
    print("Model load seconds:", round(load_seconds, 4))
    print("Median document seconds:", round(median_seconds, 4))
    print("Chunks per second:", round(throughput, 2))
    print(
        "Median query milliseconds:",
        round(float(np.median(query_timings)) * 1000, 2)
    )
    print("Vector shape:", vectors.shape)
    print("Minimum norm:", norms.min())
    print("Maximum norm:", norms.max())
    print("Validation: PASS")

    return vectors, median_seconds


results = {}

for device in devices:
    results[device] = benchmark(device)

if "mps" in results:
    cpu_vectors, cpu_seconds = results["cpu"]
    mps_vectors, mps_seconds = results["mps"]

    agreement = np.sum(
        cpu_vectors * mps_vectors,
        axis=1
    )

    print("\nCPU vs MPS comparison")
    print("MPS speedup:", round(cpu_seconds / mps_seconds, 2))
    print("Mean cosine agreement:", agreement.mean())
    print("Minimum cosine agreement:", agreement.min())
