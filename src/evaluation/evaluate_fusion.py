# src/evaluation/evaluate_fusion.py
#
# Compare the final top 20 from:
#   1. Co-visitation + semantic
#   2. SASRec + co-visitation + semantic
#
# Both use the same validation sessions, equal channel weights, and RRF k=60.
# Cache all three ordered candidate lists so later weight experiments run offline.
#
# CMD from C:\Sequential Recommender:
# python -m src.evaluation.evaluate_fusion
#
# To evaluate a preserved epoch-27 checkpoint instead of the current best.pt:
# python -m src.evaluation.evaluate_fusion --checkpoint checkpoints\sasrec\epoch27.pt

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data.dataset import SessionDataset
from src.data.preprocess import MAPPING_PATH, PROJECT_ROOT
from src.evaluation.evaluate_covisitation import recommend
from src.models.sasrec import SASRec
from src.retrieval.semantic import get_client, semantic_candidates


ARTIFACTS = PROJECT_ROOT / "artifacts"
CHECKPOINTS = PROJECT_ROOT / "checkpoints" / "sasrec"
K = 100


def fuse(lists, weights, rrf_k=60):
    scores = defaultdict(float)
    for candidates, weight in zip(lists, weights, strict=True):
        for rank, item in enumerate(candidates, start=1):
            if item == 0:  # Zero pads short candidate lists.
                break
            scores[int(item)] += weight / (rrf_k + rank)

    return sorted(scores, key=lambda item: (-scores[item], item))[:20]


def evaluate(name, channels, targets):
    hits = 0
    dcg = 0.0
    reciprocal_rank = 0.0
    weights = [1.0] * len(channels)

    for index, target in enumerate(targets):
        top20 = fuse([channel[index] for channel in channels], weights)
        if target in top20:
            rank = top20.index(target) + 1
            hits += 1
            dcg += 1 / np.log2(rank + 1)
            reciprocal_rank += 1 / rank

    n = len(targets)
    print(
        f"{name:32s} HR@20 {hits / n:.2%} | "
        f"NDCG@20 {dcg / n:.5f} | MRR@20 {reciprocal_rank / n:.5f}"
    )


@torch.inference_mode()
def build_cache(checkpoint_path, indices):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    epoch = checkpoint["epoch"]
    config = checkpoint["model_config"]
    model = SASRec(**config)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    model = model.to(device).eval()

    validation = SessionDataset(
        MAPPING_PATH.parent / "uk_validation.parquet",
        max_length=config["max_length"],
    )
    loader = DataLoader(
        Subset(validation, indices.tolist()),
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )

    ids = np.load(ARTIFACTS / "covisitation_ids.npy", mmap_mode="r")
    scores = np.load(ARTIFACTS / "covisitation_scores.npy", mmap_mode="r")
    sas = np.zeros((len(indices), K), dtype=np.int32)
    cov = np.zeros_like(sas)
    sem = np.zeros_like(sas)
    targets = np.empty(len(indices), dtype=np.int32)

    print(f"Loaded SASRec epoch {epoch} | {device} | {len(indices):,} sessions", flush=True)
    client = get_client()
    semantic_cache = {}
    offset = 0
    try:
        for histories, lengths, batch_targets in loader:
            batch_size = len(batch_targets)
            vectors = model(histories.to(device))

            # Score every real product. Column 0 corresponds to product ID 1.
            # Stable sorting resolves exact score ties by ascending product ID,
            # matching the tie rule in exact_target_ranks().
            logits = vectors @ model.item_embedding.weight[1:].T
            order = torch.argsort(logits, dim=1, descending=True, stable=True)
            sas[offset:offset + batch_size] = (order[:, :K] + 1).cpu().numpy()
            del logits, order

            for j, (history, length) in enumerate(zip(histories.tolist(), lengths.tolist())):
                history = history[:length]
                row = offset + j

                neighbours = recommend(history, ids, scores)[:K]
                cov[row, :len(neighbours)] = neighbours

                last_item = history[-1]
                if last_item not in semantic_cache:
                    semantic_cache[last_item] = [
                        item for item, _ in semantic_candidates(client, last_item, limit=K)
                    ]
                similar = semantic_cache[last_item]
                sem[row, :len(similar)] = similar

            targets[offset:offset + batch_size] = batch_targets.numpy()
            offset += batch_size
            if offset % 128 == 0 or offset == len(indices):
                print(f"Retrieved candidates for {offset:,}/{len(indices):,}", flush=True)
    finally:
        client.close()

    # Each run gets its own file, including when a later run uses the same epoch.
    path = ARTIFACTS / f"fusion_candidates_epoch{epoch}_{time.time_ns()}.npz"
    np.savez_compressed(
        path,
        validation_indices=indices,
        targets=targets,
        sasrec=sas,
        covisitation=cov,
        semantic=sem,
        sasrec_epoch=epoch,
    )
    print(f"Saved candidate lists: {path}")
    return path


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path, default=CHECKPOINTS / "best.pt")
    source.add_argument("--cache", type=Path, help="Reuse an existing candidate .npz offline")
    args = parser.parse_args()

    indices = np.load(CHECKPOINTS / "validation_indices.npy")
    path = args.cache or build_cache(args.checkpoint, indices)

    with np.load(path) as data:
        if not np.array_equal(data["validation_indices"], indices):
            raise ValueError("Candidate cache uses a different validation subset.")
        targets = data["targets"]
        sas, cov, sem = data["sasrec"], data["covisitation"], data["semantic"]
        print(f"\nValidation sessions: {len(targets):,} | SASRec epoch: {int(data['sasrec_epoch'])}")
        print("Final recommendations after equal-weight RRF")
        evaluate("Co-visitation + semantic", [cov, sem], targets)
        evaluate("SASRec + co-visitation + semantic", [sas, cov, sem], targets)


if __name__ == "__main__":
    main()
