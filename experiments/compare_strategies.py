import json
from pathlib import Path

import numpy as np

base = Path("data")

recursive = np.load(
    base / "embeddings/recursive.npy",
    allow_pickle=False
)

section_aware = np.load(
    base / "embeddings/section_aware.npy",
    allow_pickle=False
)

def load_chunks(strategy):
    path = base / "chunks" / f"{strategy}.jsonl"

    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

r_chunks = load_chunks("recursive")
s_chunks = load_chunks("section_aware")

print("Recursive shape:", recursive.shape)
print("Section-aware shape:", section_aware.shape)

if recursive.shape == section_aware.shape:
    agreement = np.sum(
        recursive * section_aware,
        axis=1
    )

    print("Arrays exactly equal:",
          np.array_equal(recursive, section_aware))

    print("Arrays approximately equal:",
          np.allclose(recursive, section_aware,
                      atol=1e-6, rtol=0))

    print("Mean cosine agreement:", agreement.mean())
    print("Minimum cosine agreement:", agreement.min())

    identical_inputs = sum(
        r["embedding_text"] == s["embedding_text"]
        for r, s in zip(r_chunks, s_chunks)
    )

    print("Identical embedding inputs:",
          identical_inputs, "/", len(r_chunks))

    identical_text = sum(
        r["text"] == s["text"]
        for r, s in zip(r_chunks, s_chunks)
    )

    print("Identical chunk text:",
          identical_text, "/", len(r_chunks))

else:
    print("Different shapes; direct row comparison skipped.")
