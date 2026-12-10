# src/ranking/train_lightgbm.py

import argparse
import gc
import json

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq

from src.data.preprocess import MAPPING_PATH, PROJECT_ROOT


EPOCH = 28
SHARD_SIZE = 2048
PROCESSED = MAPPING_PATH.parent
SHARDS = PROCESSED / f"ranker_epoch{EPOCH}_local" / f"shards_{SHARD_SIZE}"
ARTIFACTS = PROJECT_ROOT / "artifacts"

FEATURES = [
    "sasrec_rank",
    "covisit_rank",
    "semantic_rank",
    "channel_count",
    "rrf_score",
]


def load_split(name, expected_sessions):
    """Load features in session order and verify that every expected shard exists."""
    n_shards = (len(expected_sessions) + SHARD_SIZE - 1) // SHARD_SIZE
    paths = [SHARDS / name / f"part_{i:04d}.parquet" for i in range(n_shards)]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{name}: missing {len(missing)} shard(s), starting with {missing[0]}"
        )

    capacity = sum(pq.ParquetFile(p).metadata.num_rows for p in paths)
    x = np.empty((capacity, len(FEATURES)), dtype=np.float32)
    y = np.empty(capacity, dtype=np.int8)
    # Candidate IDs are needed only for deterministic validation tie-breaking.
    ids = np.empty(capacity, dtype=np.int32) if name == "validation" else None
    group_parts = []
    used = 0

    for shard_index, path in enumerate(paths):
        table = pq.read_table(
            path, columns=["session_row", "candidate_id", "label", *FEATURES]
        )
        session_rows = table["session_row"].to_numpy()
        labels = table["label"].to_numpy()
        starts = np.r_[0, np.flatnonzero(session_rows[1:] != session_rows[:-1]) + 1]
        sizes = np.diff(np.r_[starts, len(table)]).astype(np.int32)

        begin = shard_index * SHARD_SIZE
        expected = expected_sessions[begin:begin + SHARD_SIZE]
        if not np.array_equal(session_rows[starts], expected):
            raise ValueError(f"Unexpected or missing session groups in {path.name}")

        positives = np.add.reduceat(labels, starts)
        if np.any(positives > 1):
            raise ValueError(f"Multiple targets in one session in {path.name}")

        keep_groups = positives == 1 if name == "train" else np.ones(len(sizes), bool)
        keep = np.repeat(keep_groups, sizes)
        end = used + int(keep.sum())

        for j, feature in enumerate(FEATURES):
            # Missing channel ranks remain NaN for LightGBM.
            x[used:end, j] = table[feature].to_numpy()[keep]
        y[used:end] = labels[keep]
        if ids is not None:
            ids[used:end] = table["candidate_id"].to_numpy()[keep]

        group_parts.append(sizes[keep_groups])
        used = end

    groups = np.concatenate(group_parts)
    if used == 0 or groups.sum() != used:
        raise ValueError(f"Invalid {name} ranking dataset")

    print(
        f"{name}: {len(groups):,}/{len(expected_sessions):,} sessions retained | "
        f"{used:,} candidate rows",
        flush=True,
    )
    return x[:used], y[:used], groups, ids


class ValidationMetrics:
    """Single-target metrics with all validation sessions in the denominator."""

    def __init__(self, labels, groups, candidate_ids):
        self.groups = groups
        self.ids = candidate_ids
        self.starts = np.r_[0, np.cumsum(groups[:-1], dtype=np.int64)]
        self.hit_groups = np.add.reduceat(labels, self.starts) == 1
        self.target_rows = np.zeros(len(groups), dtype=np.int64)
        self.target_rows[self.hit_groups] = np.flatnonzero(labels)

    def ranks(self, scores):
        # Count candidates ahead of the true target inside its own session.
        # Equal scores resolve by ascending product ID, as in the RRF evaluator.
        target_scores = np.repeat(scores[self.target_rows], self.groups)
        target_ids = np.repeat(self.ids[self.target_rows], self.groups)
        ahead = (scores > target_scores) | (
            (scores == target_scores) & (self.ids < target_ids)
        )
        ranks = 1 + np.add.reduceat(ahead, self.starts)
        ranks[~self.hit_groups] = np.iinfo(np.int64).max
        return ranks

    def report(self, scores):
        ranks = self.ranks(scores)
        n = len(ranks)
        top20 = ranks[ranks <= 20]
        top100 = ranks[ranks <= 100]
        return {
            "hr20": float(len(top20) / n),
            "ndcg20": float((1.0 / np.log2(top20 + 1)).sum() / n),
            "mrr100": float((1.0 / top100).sum() / n),
        }

    def early_stopping_metric(self, scores, dataset):
        ranks = self.ranks(scores)
        top20 = ranks[ranks <= 20]
        ndcg = (1.0 / np.log2(top20 + 1)).sum() / len(ranks)
        return "all_session_ndcg20", float(ndcg), True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    tuning = json.loads((ARTIFACTS / f"rrf_tuning_epoch{EPOCH}.json").read_text())
    with np.load(PROCESSED / "ranker_split.npz") as split:
        train_rows = split["train_rows"]
        valid_rows = split["validation_rows"]

    params = {
        "objective": "lambdarank",
        "metric": "None",  # Use our all-session metric for early stopping.
        "label_gain": [0, 1],
        "lambdarank_truncation_level": 25,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_data_in_leaf": 200,
        "max_bin": 127,
        "force_col_wise": True,
        "num_threads": args.threads,
        "seed": 42,
        "verbosity": -1,
    }

    # Construct the binned training dataset, then release raw training features
    # before loading validation. This reduces peak memory.
    x, y, groups, _ = load_split("train", train_rows)
    train_set = lgb.Dataset(
        x, label=y, group=groups, feature_name=FEATURES, params=params
    )
    train_set.construct()
    del x, y, groups
    gc.collect()

    vx, vy, vg, vids = load_split("validation", valid_rows)
    evaluator = ValidationMetrics(vy, vg, vids)

    # Reproduce the tuned baseline before spending time on training.
    weights = tuning["best"]["weights"]
    rrf = np.zeros(len(vx), dtype=np.float64)
    for j, channel in enumerate(("sasrec", "covisitation", "semantic")):
        rank = vx[:, j].astype(np.float64)
        present = np.isfinite(rank)
        rrf[present] += weights[channel] * (1.0 / (tuning["rrf_k"] + rank[present]))
    # A candidate retrieved only by a disabled channel is ineligible.
    # The selected epoch-28 weights are all positive.
    if any(weights[ch] <= 0 for ch in ("sasrec", "covisitation", "semantic")):
        raise ValueError("This baseline comparison expects positive channel weights.")

    baseline = evaluator.report(rrf)
    if not np.isclose(baseline["ndcg20"], tuning["best"]["ndcg20"], atol=1e-8):
        raise ValueError("RRF baseline mismatch. Check shards, weights and split.")
    del rrf

    valid_set = lgb.Dataset(
        vx, label=vy, group=vg, reference=train_set, feature_name=FEATURES
    )

    model = lgb.train(
        params,
        train_set,
        num_boost_round=300,
        valid_sets=[valid_set],
        valid_names=["ranker_validation"],
        feval=evaluator.early_stopping_metric,
        callbacks=[
            lgb.early_stopping(25, first_metric_only=True),
            lgb.log_evaluation(10),
        ],
    )

    output_dir = ARTIFACTS / f"lightgbm_epoch{EPOCH}"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "ranker.txt"
    model.save_model(str(model_path), num_iteration=model.best_iteration)

    predictions = model.predict(
        vx, num_iteration=model.best_iteration, num_threads=args.threads
    )
    learned = evaluator.report(predictions)

    print(f"\nValidation sessions: {len(vg):,}")
    print(f"Best boosting iteration: {model.best_iteration}")
    for name, metrics in (("Tuned RRF", baseline), ("LightGBM", learned)):
        print(
            f"{name:10s} HR@20 {metrics['hr20']:.2%} | "
            f"NDCG@20 {metrics['ndcg20']:.5f} | "
            f"MRR@100 {metrics['mrr100']:.5f}"
        )

    summary = {
        "sasrec_epoch": EPOCH,
        "features": FEATURES,
        "best_iteration": model.best_iteration,
        "validation_sessions": len(vg),
        "tuned_rrf": baseline,
        "lightgbm": learned,
        "model_bytes": model_path.stat().st_size,
    }
    (output_dir / "validation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Saved model: {model_path}")
    print(f"Model file size: {model_path.stat().st_size / 1024:.1f} KiB")


if __name__ == "__main__":
    main()
