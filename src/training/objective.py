import torch
import torch.nn.functional as F

from src.models.sasrec import SASRec


# Training objective:
# Each session has one observed next item (the positive). Draw 32 negatives
# uniformly, with replacement, from products seen in the training split.
# Reject the target and every item in the model's input history. Repeated
# negative draws are allowed. An unobserved product may still interest the
# shopper, so some false negatives are unavoidable.
#
# Score the positive and negatives with the shared product embedding table.
# Cross-entropy rewards a higher positive score relative to the sampled items.
# Sampling is used only for training. Evaluation still uses full-catalogue retrieval.


@torch.no_grad()
def sample_negatives(histories, targets, train_item_ids, num_negatives=32):
    """train_item_ids is the unique, nonzero ID list from training popularity."""
    if num_negatives < 1:
        raise ValueError("num_negatives must be positive")
    if train_item_ids.numel() <= histories.size(1) + 1:
        raise ValueError("Training item pool is too small for rejection sampling")

    shape = (histories.size(0), num_negatives)
    pool_size = train_item_ids.numel()
    draws = torch.randint(pool_size, shape, device=histories.device)
    negatives = train_item_ids[draws]

    while True:
        matches_target = negatives.eq(targets[:, None])
        matches_history = negatives[:, :, None].eq(histories[:, None, :]).any(dim=2)
        rejected = matches_target | matches_history
        if not rejected.any():
            return negatives

        replacements = torch.randint(
            pool_size, (int(rejected.sum().item()),), device=histories.device
        )
        negatives[rejected] = train_item_ids[replacements]


def next_item_loss(model, histories, targets, negatives):
    # Column 0 is the positive for every row. The other columns are negatives.
    candidate_ids = torch.cat([targets[:, None], negatives], dim=1)
    logits = model.score_candidates(model(histories), candidate_ids)
    labels = torch.zeros_like(targets)
    return F.cross_entropy(logits, labels)


if __name__ == "__main__":
    # Exercise one backward pass before running a full training job.
    torch.manual_seed(42)
    model = SASRec(num_products=100).train()
    histories = torch.tensor([[11, 22, 33, 0], [44, 55, 0, 0]])
    targets = torch.tensor([22, 66])  # A previously viewed item can be the target.
    train_item_ids = torch.arange(1, 101)

    negatives = sample_negatives(histories, targets, train_item_ids)
    assert negatives.shape == (2, 32)
    assert not negatives.eq(0).any()
    assert not negatives.eq(targets[:, None]).any()
    assert not negatives[:, :, None].eq(histories[:, None, :]).any()

    loss = next_item_loss(model, histories, targets, negatives)
    loss.backward()

    embedding_grad = model.item_embedding.weight.grad
    assert torch.isfinite(loss)
    assert embedding_grad is not None and torch.isfinite(embedding_grad).all()
    assert embedding_grad[targets].abs().sum() > 0
    assert embedding_grad[0].abs().sum() == 0

    print("Negatives per session:", negatives.size(1))
    print(f"Smoke-test loss: {loss.item():.4f}")
    print("Negative sampling and backward-pass checks passed.")
