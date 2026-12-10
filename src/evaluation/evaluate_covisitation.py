import numpy as np
import pyarrow.parquet as pq

from src.data.preprocess import MAPPING_PATH, PROJECT_ROOT


def recommend(history, neighbour_ids, neighbour_scores):
    scores = {}
    for age, item in enumerate(reversed(history[-10:])):
        weight = 0.8 ** age
        for neighbour, count in zip(neighbour_ids[item], neighbour_scores[item]):
            if neighbour == 0:
                break  
            product = int(neighbour)
            scores[product] = scores.get(product, 0.0) + weight * float(count)

    return sorted(scores, key=lambda product: (-scores[product], product))[:100]


def main():
    artifacts = PROJECT_ROOT / "artifacts"
    ids = np.load(artifacts / "covisitation_ids.npy", mmap_mode="r")
    scores = np.load(artifacts / "covisitation_scores.npy", mmap_mode="r")
    popular = np.load(artifacts / "popularity.npy")[:100]
    popular_ids = set(popular.tolist())

    validation = pq.ParquetFile(MAPPING_PATH.parent / "uk_validation.parquet")
    sessions = candidate_total = 0
    hits20 = hits100 = popularity_hits = covisit_only_hits = 0

    for batch in validation.iter_batches(batch_size=4096, columns=["history", "target"]):
        histories = batch.column("history").to_pylist()
        targets = batch.column("target").to_pylist()

        for history, target in zip(histories, targets):
            candidates = recommend(history, ids, scores)
            covisit_hit = target in candidates
            popularity_hit = target in popular_ids

            sessions += 1
            candidate_total += len(candidates)
            hits20 += target in candidates[:20]
            hits100 += covisit_hit
            popularity_hits += popularity_hit
            covisit_only_hits += covisit_hit and not popularity_hit

    print(f"Validation sessions: {sessions:,}")
    print(f"Mean unique co-visitation candidates: {candidate_total / sessions:.1f}")
    print(f"Co-visitation Hit Rate@20: {hits20 / sessions:.4%} ({hits20:,} hits)")
    print(f"Co-visitation Hit Rate@100: {hits100 / sessions:.4%} ({hits100:,} hits)")
    print(f"Popularity Hit Rate@100: {popularity_hits / sessions:.4%} ({popularity_hits:,} hits)")
    print(f"Additional targets found by co-visitation beyond popularity: {covisit_only_hits:,}")
    print(f"Recall of candidate union (up to 200 items): {(popularity_hits + covisit_only_hits) / sessions:.4%}")


if __name__ == "__main__":
    main()
