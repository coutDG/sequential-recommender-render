# src/evaluation/evaluate_semantic.py
#
# Compare all three channels on the SAME 2,048 UK validation sessions used
# during SASRec training. Reuse the saved validation indices and best checkpoint.
#
# CMD from C:\Sequential Recommender with book-recommender-system active:
# python -m src.evaluation.evaluate_semantic
#
# Qdrant receives only the last viewed product ID for each distinct query.
# Results are cached in memory for this run. The target is used only for scoring.

import json

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data.dataset import SessionDataset
from src.data.preprocess import MAPPING_PATH, PROJECT_ROOT
from src.evaluation.evaluate_covisitation import recommend
from src.evaluation.metrics import exact_target_ranks
from src.models.sasrec import SASRec
from src.retrieval.semantic import get_client, semantic_candidates


@torch.inference_mode()
def main():
    artifacts = PROJECT_ROOT / "artifacts"
    checkpoint_dir = PROJECT_ROOT / "checkpoints" / "sasrec"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        checkpoint_dir / "best.pt", map_location="cpu", weights_only=True
    )
    config = checkpoint["model_config"]
    model = SASRec(**config)
    model.load_state_dict(checkpoint["model"])
    model = model.to(device).eval()
    epoch = checkpoint["epoch"]
    del checkpoint

    validation = SessionDataset(
        MAPPING_PATH.parent / "uk_validation.parquet",
        max_length=config["max_length"],
    )
    indices = np.load(checkpoint_dir / "validation_indices.npy")
    loader = DataLoader(
        Subset(validation, indices.tolist()),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )

    neighbour_ids = np.load(artifacts / "covisitation_ids.npy", mmap_mode="r")
    neighbour_scores = np.load(artifacts / "covisitation_scores.npy", mmap_mode="r")

    client = get_client()
    semantic_cache = {}
    rows = []

    print(f"Best SASRec epoch: {epoch} | device: {device}", flush=True)
    print(f"Evaluating {len(indices):,} fixed validation sessions", flush=True)

    try:
        for histories, lengths, targets in loader:
            # Exact SASRec target ranks suffice for candidate-recall comparisons:
            # the target belongs to SASRec's top 100 precisely when rank <= 100.
            session_vectors = model(histories.to(device))
            sas_ranks = exact_target_ranks(
                session_vectors,
                model.item_embedding.weight,
                targets.to(device),
            ).tolist()

            for history, length, target, sas_rank in zip(
                histories.tolist(), lengths.tolist(), targets.tolist(), sas_ranks
            ):
                history = history[:length]
                last_item = history[-1]

                covisit_ids = recommend(history, neighbour_ids, neighbour_scores)
                covisit_rank = (
                    covisit_ids.index(target) + 1 if target in covisit_ids else 0
                )

                if last_item not in semantic_cache:
                    hits = semantic_candidates(client, last_item, limit=100)
                    semantic_cache[last_item] = {
                        int(item_id): rank
                        for rank, (item_id, _) in enumerate(hits, start=1)
                    }

                semantic_rank = semantic_cache[last_item].get(target, 0)
                rows.append((sas_rank, covisit_rank, semantic_rank))

            print(
                f"Evaluated {len(rows):,}/{len(indices):,} | "
                f"distinct Qdrant queries: {len(semantic_cache):,}",
                flush=True,
            )
    finally:
        client.close()

    ranks = np.asarray(rows, dtype=np.int64)
    assert len(ranks) == len(indices)

    # A zero rank is a miss for the channels that return a candidate list.
    top100 = (ranks > 0) & (ranks <= 100)
    sas_hit, covisit_hit, semantic_hit = top100.T
    baseline_hit = sas_hit | covisit_hit
    combined_hit = baseline_hit | semantic_hit
    unique_semantic_hit = semantic_hit & ~baseline_hit

    print("\nIndividual channel performance on the same sessions")
    for column, name in enumerate(("SASRec", "Co-visitation", "Semantic")):
        channel_ranks = ranks[:, column]
        hits20 = (channel_ranks > 0) & (channel_ranks <= 20)
        hits100 = top100[:, column]
        mrr100 = (1.0 / channel_ranks[hits100]).sum() / len(ranks)
        print(
            f"{name:14s} HR@20 {hits20.mean():.2%} | "
            f"HR@100 {hits100.mean():.2%} | MRR@100 {mrr100:.5f}"
        )

    print("\nCandidate recall before fusion (up to 100 candidates per channel)")
    print(f"SASRec + co-visitation: {baseline_hit.mean():.2%}")
    print(f"All three channels:     {combined_hit.mean():.2%}")
    print(
        f"Found only by semantic: {unique_semantic_hit.sum():,}/{len(ranks):,} "
        f"(+{100 * unique_semantic_hit.mean():.2f} percentage points)"
    )

    # Save per-session ranks so later analyses can reuse these Qdrant lookups.
    # These ranks support recall analysis; evaluating RRF will need candidate lists.
    output = artifacts / "semantic_validation_ranks.npz"
    np.savez_compressed(
        output,
        validation_indices=indices,
        sasrec_rank=ranks[:, 0],
        covisit_rank=ranks[:, 1],
        semantic_rank=ranks[:, 2],
        sasrec_epoch=epoch,
    )
    print(f"Saved per-session ranks to {output}")


if __name__ == "__main__":
    main()
