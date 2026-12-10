# CMD from C:\Sequential Recommender:
# python -m src.ranking.tune_rrf

import json
from itertools import product

import numpy as np
import pyarrow.parquet as pq

from src.data.preprocess import MAPPING_PATH, PROJECT_ROOT


EPOCH = 28
SHARD_SIZE = 2048
RRF_K = 60
GRID = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)
CHANNELS = ("sasrec", "covisitation", "semantic")


def main():
    processed = MAPPING_PATH.parent
    shard_dir = (
        processed / f"ranker_epoch{EPOCH}_local"
        / f"shards_{SHARD_SIZE}" / "validation"
    )
    with np.load(processed / "ranker_split.npz") as split:
        expected_rows = split["validation_rows"]

    shard_count = (len(expected_rows) + SHARD_SIZE - 1) // SHARD_SIZE
    paths = [shard_dir / f"part_{i:04d}.parquet" for i in range(shard_count)]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise SystemExit(
            f"Waiting for {len(missing)} validation shard(s), starting with "
            f"{missing[0]}. Rerun once validation generation finishes."
        )

    # Columns follow CHANNELS order. Co-visitation is anchored at 1.
    weights = np.array(
        [(sas, 1.0, sem) for sas, sem in product(GRID, repeat=2)],
        dtype=np.float64,
    )
    hits20 = np.zeros(len(weights), dtype=np.int64)
    dcg20 = np.zeros(len(weights))
    rr100 = np.zeros(len(weights))
    sessions = 0
    sessions_with_target = 0

    columns = [
        "session_row", "candidate_id", "label",
        "sasrec_rank", "covisit_rank", "semantic_rank",
    ]

    for shard_index, path in enumerate(paths):
        table = pq.read_table(path, columns=columns)
        session_ids = table["session_row"].to_numpy()
        item_ids = table["candidate_id"].to_numpy()
        labels = table["label"].to_numpy()

        # A missing channel contributes zero to the RRF score.
        contributions = np.zeros((len(table), 3), dtype=np.float64)
        for j, name in enumerate(("sasrec_rank", "covisit_rank", "semantic_rank")):
            ranks = table[name].to_numpy()  # Null ranks become NaN.
            present = np.isfinite(ranks) & (ranks > 0)
            contributions[present, j] = 1.0 / (RRF_K + ranks[present])

        starts = np.r_[0, 1 + np.flatnonzero(session_ids[1:] != session_ids[:-1])]
        ends = np.r_[starts[1:], len(table)]

        first = shard_index * SHARD_SIZE
        expected = expected_rows[first:first + SHARD_SIZE]
        if not np.array_equal(session_ids[starts], expected):
            raise ValueError(f"Missing, reordered, or duplicate sessions in {path.name}")

        for start, end in zip(starts, ends):
            sessions += 1
            positives = np.flatnonzero(labels[start:end])
            if len(positives) == 0:
                continue  # Counts in the denominator for every configuration.
            if len(positives) != 1:
                raise ValueError("Expected at most one positive candidate per session.")

            sessions_with_target += 1
            target = positives[0]
            ids = item_ids[start:end]
            c = contributions[start:end]

            # Shape: [candidates, 36]. Explicit addition in channel order
            # matches the equal-weight fusion evaluator's score accumulation.
            scores = (
                c[:, 0, None] * weights[:, 0]
                + c[:, 1, None] * weights[:, 1]
                + c[:, 2, None] * weights[:, 2]
            )
            target_scores = scores[target]

            # Rank the known target directly. Equal scores use ascending item ID.
            # A zero score means only disabled channels retrieved that target.
            ranks = 1 + np.count_nonzero(
                (scores > target_scores)
                | ((scores == target_scores) & (ids[:, None] < ids[target])),
                axis=0,
            )
            eligible = target_scores > 0
            in20 = eligible & (ranks <= 20)
            in100 = eligible & (ranks <= 100)
            hits20 += in20
            dcg20 += np.where(in20, 1.0 / np.log2(ranks + 1), 0.0)
            rr100 += np.where(in100, 1.0 / ranks, 0.0)

        print(f"Scored {path.name} | {sessions:,} sessions", flush=True)

    results = []
    for i, triple in enumerate(weights):
        results.append({
            "weights": dict(zip(CHANNELS, triple.tolist())),
            "hr20": float(hits20[i] / sessions),
            "ndcg20": float(dcg20[i] / sessions),
            "mrr100": float(rr100[i] / sessions),
        })

    equal = next(row for row in results if all(w == 1 for w in row["weights"].values()))

    # Prefer weights closest to the baseline if validation NDCG ties exactly.
    results.sort(key=lambda row: (
        -row["ndcg20"],
        sum(abs(w - 1) for w in row["weights"].values()),
    ))
    best = results[0]

    print(f"\nValidation sessions: {sessions:,}")
    print(f"Candidate union recall: {sessions_with_target / sessions:.2%}")
    for name, row in (("Equal RRF", equal), ("Tuned RRF", best)):
        print(
            f"{name}: {row['weights']} | HR@20 {row['hr20']:.2%} | "
            f"NDCG@20 {row['ndcg20']:.5f} | MRR@100 {row['mrr100']:.5f}"
        )

    output = PROJECT_ROOT / "artifacts" / f"rrf_tuning_epoch{EPOCH}.json"
    output.write_text(json.dumps({
        "sasrec_epoch": EPOCH,
        "rrf_k": RRF_K,
        "selection_metric": "validation_ndcg@20",
        "validation_sessions": sessions,
        "equal_weight_baseline": equal,
        "best": best,
        "all_results": results,
    }, indent=2), encoding="utf-8")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
