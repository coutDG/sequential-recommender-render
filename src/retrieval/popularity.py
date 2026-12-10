# src/retrieval/popularity.py
# Run from the project root: python -m src.retrieval.popularity

import json

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.data.preprocess import MAPPING_PATH, PROJECT_ROOT


def main():
    data_dir = MAPPING_PATH.parent
    num_products = len(json.loads(MAPPING_PATH.read_bytes()))
    counts = np.zeros(num_products + 1, dtype=np.int64)

    train = pq.ParquetFile(data_dir / "uk_train.parquet")
    for batch in train.iter_batches(columns=["history", "target"]):
        history_ids = pc.list_flatten(batch.column("history")).to_numpy()
        target_ids = batch.column("target").to_numpy()
        np.add.at(counts, history_ids, 1)
        np.add.at(counts, target_ids, 1)

    assert counts[0] == 0, "Padding ID found in training data."

    # Break frequency ties by ascending product ID.
    seen_ids = np.flatnonzero(counts)
    order = np.argsort(-counts[seen_ids], kind="stable")
    ranked_ids = seen_ids[order].astype(np.int32)

    output_path = PROJECT_ROOT / "artifacts" / "popularity.npy"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, ranked_ids)

    # Rank 1 is best. Unseen targets count as misses at every cutoff.
    ranks = np.full(num_products + 1, num_products + 1, dtype=np.int32)
    ranks[ranked_ids] = np.arange(1, len(ranked_ids) + 1, dtype=np.int32)

    hits = {20: 0, 100: 0}
    validation_sessions = 0
    validation = pq.ParquetFile(data_dir / "uk_validation.parquet")
    for batch in validation.iter_batches(columns=["target"]):
        target_ranks = ranks[batch.column("target").to_numpy()]
        validation_sessions += len(target_ranks)
        for k in hits:
            hits[k] += int(np.count_nonzero(target_ranks <= k))

    print(f"Training interactions: {counts.sum():,}")
    print(f"Products seen in training: {len(ranked_ids):,}")
    print(f"Saved popularity ranking: {output_path}")
    print(f"Validation sessions: {validation_sessions:,}")
    for k, hit_count in hits.items():
        print(f"Hit Rate@{k}: {hit_count / validation_sessions:.4%} ({hit_count:,} hits)")


if __name__ == "__main__":
    main()
