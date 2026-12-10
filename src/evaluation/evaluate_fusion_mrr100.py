from pathlib import Path

import numpy as np

from src.data.preprocess import PROJECT_ROOT


def evaluate(name, channels, targets):
    reciprocal_sum_20 = reciprocal_sum_100 = 0.0
    hits_100 = 0

    for row, target in enumerate(targets):
        scores = {}
        for channel in channels:
            for rank, item in enumerate(channel[row], start=1):
                if item == 0:  # Padding starts after the last real candidate.
                    break
                item = int(item)
                scores[item] = scores.get(item, 0.0) + 1.0 / (60 + rank)

        # Same equal-weight RRF and tie rule as the original evaluator.
        top100 = sorted(scores, key=lambda item: (-scores[item], item))[:100]
        if target in top100:
            rank = top100.index(target) + 1
            reciprocal_sum_100 += 1.0 / rank
            hits_100 += 1
            if rank <= 20:
                reciprocal_sum_20 += 1.0 / rank

    n = len(targets)
    print(
        f"{name:34s} MRR@20 {reciprocal_sum_20 / n:.5f} | "
        f"MRR@100 {reciprocal_sum_100 / n:.5f} | "
        f"HR@100 {hits_100 / n:.2%}"
    )


def main():
    artifacts = PROJECT_ROOT / "artifacts"
    caches = list(artifacts.glob("fusion_candidates_epoch28_*.npz"))
    if not caches:
        raise FileNotFoundError(f"No epoch-28 fusion candidate cache in {artifacts}")

    path = max(caches, key=Path.stat) if len(caches) == 1 else max(
        caches, key=lambda p: p.stat().st_mtime_ns
    )
    with np.load(path) as data:
        epoch = int(data["sasrec_epoch"].item())
        if epoch != 28:
            raise ValueError(f"Expected epoch 28, found epoch {epoch}")

        targets = data["targets"]
        cov = data["covisitation"]
        sem = data["semantic"]
        sas = data["sasrec"]

    print(f"Cache: {path.name}")
    print(f"UK validation sessions: {len(targets):,} | SASRec epoch: {epoch}")
    evaluate("Co-visitation + semantic", [cov, sem], targets)
    evaluate("SASRec + co-visitation + semantic", [sas, cov, sem], targets)


if __name__ == "__main__":
    main()
