# src/evaluation/metrics.py
# Run in CMD from C:\Sequential Recommender:
# "C:\Users\gdeep\anaconda3\envs\book-recommender-system\python.exe" -m src.evaluation.metrics

import torch


@torch.inference_mode()
def exact_target_ranks(session_vectors, item_weights, targets, chunk_size=8192):
    """Return each target's 1-based rank across all non-padding product IDs.

    session_vectors: [batch, embedding_dim]
    item_weights:    [num_products + 1, embedding_dim], with padding at row 0
    targets:         [batch], containing the observed next product IDs

    Score one catalogue chunk at a time to bound GPU memory. Previously viewed
    items remain eligible. Equal scores are ordered by ascending product ID.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if ((targets < 1) | (targets >= item_weights.size(0))).any():
        raise ValueError("Target IDs must be valid non-padding product IDs")

    # Obtain each target score using the same chunked matrix multiplication
    # used for ranking, so floating-point rounding is consistent in both passes.
    target_scores = session_vectors.new_empty(targets.shape)
    target_chunks = (targets - 1) // chunk_size

    for chunk_index in target_chunks.unique().tolist():
        start = 1 + chunk_index * chunk_size
        scores = session_vectors @ item_weights[start : start + chunk_size].T
        rows = torch.where(target_chunks == chunk_index)[0]
        target_scores[rows] = scores[rows, targets[rows] - start]

    ranks = torch.ones_like(targets)
    for start in range(1, item_weights.size(0), chunk_size):
        weights = item_weights[start : start + chunk_size]
        scores = session_vectors @ weights.T
        ids = torch.arange(start, start + len(weights), device=targets.device)

        higher = scores > target_scores[:, None]
        tied_before_target = (scores == target_scores[:, None]) & (
            ids < targets[:, None]
        )
        ranks += (higher | tied_before_target).sum(dim=1)

    return ranks


def metrics_at_20(ranks):
    """Pass the combined per-session ranks for the sessions being evaluated."""
    if ranks.numel() == 0:
        raise ValueError("At least one session rank is required")

    ranks = ranks.to(torch.float64)
    hits = (ranks <= 20).to(torch.float64)
    return {
        "hit_rate@20": hits.mean().item(),
        "ndcg@20": (hits / torch.log2(ranks + 1)).mean().item(),
        "mrr@20": (hits / ranks).mean().item(),
    }


if __name__ == "__main__":
    # Known scores exercise padding exclusion, ties across chunks, and a target
    # in the final partial chunk. Row 0 would win if padding were included.
    weights = torch.tensor([
        [99.0, 99.0],  # padding
        [2.0, 0.0],    # product 1
        [0.0, 3.0],    # product 2
        [2.0, 0.0],    # product 3 ties product 1
        [0.0, 1.0],    # product 4
        [1.0, 2.0],    # product 5
    ])
    sessions = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    targets = torch.tensor([3, 5])

    for chunk_size in (1, 2, 4, 8):
        ranks = exact_target_ranks(sessions, weights, targets, chunk_size)
        assert ranks.tolist() == [2, 2]

    metrics = metrics_at_20(torch.tensor([1, 20, 21]))
    assert abs(metrics["hit_rate@20"] - 2 / 3) < 1e-10
    assert abs(metrics["mrr@20"] - (1 + 1 / 20) / 3) < 1e-10
    assert abs(metrics["ndcg@20"] - (1 + 1 / 20**0.0 / __import__("math").log2(21)) / 3) < 1e-10

    print("Exact full-catalogue ranking checks passed.")
    print("Hit Rate@20, NDCG@20, and MRR@20 checks passed.")
