# src/evaluation/evaluate_sasrec_mrr100.py
#
# Evaluate best.pt on ALL UK validation sessions by default.
# Each target is ranked against all 500,180 products, including previously
# viewed products. Padding ID 0 is excluded. No negatives are sampled.
#
# Run in CMD from C:\Sequential Recommender:
# "C:\Users\gdeep\anaconda3\envs\book-recommender-system\python.exe" -m src.evaluation.evaluate_sasrec_mrr100
#
# After model selection is complete, use the held-out local test split:
# "C:\Users\gdeep\anaconda3\envs\book-recommender-system\python.exe" -m src.evaluation.evaluate_sasrec_mrr100 --split local_test

import argparse
import time

import torch
from torch.utils.data import DataLoader

from src.data.dataset import SessionDataset
from src.data.preprocess import MAPPING_PATH, PROJECT_ROOT
from src.evaluation.metrics import exact_target_ranks
from src.models.sasrec import SASRec


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split", choices=("validation", "local_test"), default="validation"
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = PROJECT_ROOT / "checkpoints" / "sasrec" / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    config = checkpoint["model_config"]
    epoch = checkpoint["epoch"]
    model = SASRec(**config)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    model = model.to(device).eval()

    dataset = SessionDataset(
        MAPPING_PATH.parent / f"uk_{args.split}.parquet",
        max_length=config["max_length"],
    )
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)

    print(f"Best checkpoint: epoch {epoch} | device: {device}", flush=True)
    print(
        f"UK {args.split}: {len(dataset):,} sessions | "
        f"{config['num_products']:,} products",
        flush=True,
    )

    reciprocal_rank_sum = 0.0
    hits = 0
    evaluated = 0
    started = time.perf_counter()

    for step, (histories, _, targets) in enumerate(loader, start=1):
        histories = histories.to(device)
        targets = targets.to(device)

        ranks = exact_target_ranks(
            model(histories),
            model.item_embedding.weight,
            targets,
            chunk_size=8192,
        )

        # Rank 1 contributes 1, rank 2 contributes 1/2, and rank > 100
        # contributes 0. Every session stays in the final denominator.
        hit_ranks = ranks[ranks <= 100]
        reciprocal_rank_sum += hit_ranks.double().reciprocal().sum().item()
        hits += hit_ranks.numel()
        evaluated += targets.numel()

        if step % 50 == 0 or step == len(loader):
            print(
                f"{evaluated:,}/{len(dataset):,} sessions | "
                f"running MRR@100: {reciprocal_rank_sum / evaluated:.5f}",
                flush=True,
            )

    assert evaluated == len(dataset)
    print(f"\nMRR@100:      {reciprocal_rank_sum / evaluated:.5f}")
    print(f"Hit Rate@100: {hits / evaluated:.2%} ({hits:,}/{evaluated:,})")
    print(f"Elapsed:      {(time.perf_counter() - started) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
