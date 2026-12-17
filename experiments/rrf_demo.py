
from collections import defaultdict
from time import perf_counter


SEMANTIC_RESULTS = [
    "Pet regulations",
    "Places to Go",
    "Toxic plants",
    "Thermal area safety",
    "Lodging",
]

BM25_RESULTS = [
    "Laws and Policies",
    "Service-animal restrictions",
    "Fishing regulations",
    "Thermal area safety",
    "Toxic plants",
]


def reciprocal_rank_fusion(
    rankings: dict[str, list[str]],
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[dict]:

    scores = defaultdict(float)
    contributions = defaultdict(dict)

    weights = weights or {
        name: 1.0 for name in rankings
    }

    for retriever, documents in rankings.items():
        for rank, document in enumerate(documents, 1):

            contribution = weights[retriever] / (k + rank)

            scores[document] += contribution

            contributions[document][retriever] = {
                "rank": rank,
                "contribution": contribution,
            }

    results = [
        {
            "document": document,
            "rrf_score": score,
            "contributions": contributions[document],
        }
        for document, score in scores.items()
    ]

    return sorted(
        results,
        key=lambda item: (
            -item["rrf_score"],
            item["document"],
        ),
    )


def run_experiment(k, semantic_weight, bm25_weight):

    print("\n" + "=" * 65)
    print(f"RRF constant: {k}")
    print(f"Semantic weight: {semantic_weight}")
    print(f"BM25 weight: {bm25_weight}")
    print("=" * 65)

    start = perf_counter()

    results = reciprocal_rank_fusion(
        rankings={
            "semantic": SEMANTIC_RESULTS,
            "bm25": BM25_RESULTS,
        },
        k=k,
        weights={
            "semantic": semantic_weight,
            "bm25": bm25_weight,
        },
    )

    elapsed_ms = (perf_counter() - start) * 1000

    print(f"Input candidates: 10")
    print(f"Unique candidates: {len(results)}")
    print(f"Fusion latency: {elapsed_ms:.4f} ms")

    for rank, result in enumerate(results, 1):

        print(
            f"\n{rank}. {result['document']}"
            f" | RRF: {result['rrf_score']:.6f}"
        )

        for retriever, detail in result["contributions"].items():
            print(
                f"   {retriever}: "
                f"rank={detail['rank']}, "
                f"contribution={detail['contribution']:.6f}"
            )

    assert len(results) == 8
    assert len({
        r["document"] for r in results
    }) == len(results)

    print("\nDeduplication validation: PASS")


if __name__ == "__main__":

    run_experiment(60, 1.0, 1.0)
    run_experiment(10, 1.0, 1.0)
    run_experiment(1, 1.0, 1.0)
    run_experiment(60, 2.0, 1.0)
    run_experiment(60, 1.0, 2.0)
