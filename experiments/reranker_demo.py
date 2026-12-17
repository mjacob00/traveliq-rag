
from time import perf_counter

import numpy as np
import torch
from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"

QUERY = "Where can I take my dog in Yellowstone?"

PASSAGES = [
    (
        "Service-animal guidance",
        "Trained service animals assisting individuals "
        "with disabilities are welcome in Yellowstone."
    ),
    (
        "Winter camping",
        "Pets are not allowed on unplowed roads, trails "
        "or in the winter backcountry."
    ),
    (
        "Pet regulations",
        "Pets are allowed in developed areas within "
        "100 feet of roads, parking areas and campgrounds. "
        "Dogs must be restrained on a leash no longer "
        "than six feet."
    ),
    (
        "Fishing regulations",
        "Fishing regulations protect native trout "
        "populations in Yellowstone National Park."
    ),
    (
        "Places to Go",
        "Yellowstone has five entrance stations, "
        "visitor centers and developed areas."
    ),
    (
        "Toxic plants",
        "Some native plants growing in campgrounds "
        "are toxic to dogs."
    ),
    (
        "Thermal area safety",
        "Pets are prohibited on boardwalks and "
        "in thermal areas."
    ),
    (
        "Lodging",
        "Pets are allowed in select lodging cabins."
    ),
]


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()


def main():
    device = (
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print(f"Model: {MODEL_NAME}")
    print(f"Device: {device}")

    start = perf_counter()

    model = CrossEncoder(
        MODEL_NAME,
        device=device,
        max_length=512,
        trust_remote_code=False,
    )

    synchronize(device)

    load_seconds = perf_counter() - start

    print(f"Model load: {load_seconds:.3f} seconds")

    pairs = [
        (QUERY, passage)
        for _, passage in PASSAGES
    ]

    token_counts = [
        len(
            model.tokenizer(
                question,
                passage,
                truncation=False,
                add_special_tokens=True,
            )["input_ids"]
        )
        for question, passage in pairs
    ]

    print(f"Candidate count: {len(pairs)}")
    print(f"Maximum pair tokens: {max(token_counts)}")

    assert max(token_counts) <= 512

    # Warm-up, excluded from measured latency.
    model.predict(pairs[:1], show_progress_bar=False)
    synchronize(device)

    start = perf_counter()

    scores = np.asarray(
        model.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False,
        )
    )

    synchronize(device)

    latency_ms = (perf_counter() - start) * 1000

    assert scores.shape == (len(PASSAGES),)
    assert np.isfinite(scores).all()

    ranked_indices = sorted(
        range(len(PASSAGES)),
        key=lambda i: (-float(scores[i]), i),
    )

    print(f"\nQuery: {QUERY}")
    print(f"Reranking latency: {latency_ms:.3f} ms")

    print("\nReranked results:")

    for rank, index in enumerate(ranked_indices, 1):
        title, passage = PASSAGES[index]

        print(
            f"\n{rank}. {title}"
            f" | score={scores[index]:.6f}"
            f" | original rank={index + 1}"
        )
        print(f"   {passage}")

    target_index = next(
        i for i, (title, _) in enumerate(PASSAGES)
        if title == "Pet regulations"
    )

    new_rank = ranked_indices.index(target_index) + 1

    print("\nPrimary evidence ranking:")
    print(f"Original rank: {target_index + 1}")
    print(f"Reranked position: {new_rank}")

    print("\nScore validation: PASS")


if __name__ == "__main__":
    main()
