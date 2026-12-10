# src/training/check_training_batch.py
# Run in CMD from C:\Sequential Recommender:
# "C:\Users\gdeep\anaconda3\envs\book-recommender-system\python.exe" -m src.training.check_training_batch

import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import SessionDataset
from src.data.preprocess import MAPPING_PATH, PROJECT_ROOT
from src.models.sasrec import SASRec
from src.training.objective import next_item_loss, sample_negatives


def main():
    # Check whether a real FP32 training step fits the 4 GiB GPU. Include the
    # optimizer step because Adam allocates its state on the first update.
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the active Python environment.")

    torch.manual_seed(42)
    device = torch.device("cuda")
    num_products = len(json.loads(MAPPING_PATH.read_bytes()))

    dataset = SessionDataset(MAPPING_PATH.parent / "uk_train.parquet")
    loader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=0)
    histories, _, targets = next(iter(loader))

    # popularity.npy contains each training-seen ID exactly once. Sampling its
    # array positions uniformly gives every eligible product equal probability.
    train_ids = np.load(PROJECT_ROOT / "artifacts" / "popularity.npy")
    assert train_ids.min() >= 1 and train_ids.max() <= num_products

    torch.cuda.reset_peak_memory_stats(device)
    model = SASRec(num_products=num_products).to(device).train()
    # foreach=False avoids an extra temporary group of tensors during the update.
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, foreach=False)

    histories = histories.to(device)
    targets = targets.to(device)
    train_item_ids = torch.as_tensor(train_ids, dtype=torch.long, device=device)

    negatives = sample_negatives(histories, targets, train_item_ids, num_negatives=32)
    optimizer.zero_grad(set_to_none=True)
    loss = next_item_loss(model, histories, targets, negatives)
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite training loss: {loss.item()}")

    loss.backward()
    optimizer.step()
    torch.cuda.synchronize(device)

    mib = 1024**2
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Catalogue products: {num_products:,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Batch size: {len(targets)} | Negatives per example: {negatives.size(1)}")
    print(f"First-batch loss: {loss.item():.4f}")
    print(f"Peak PyTorch memory allocated: {torch.cuda.max_memory_allocated(device) / mib:,.0f} MiB")
    print(f"Peak PyTorch memory reserved: {torch.cuda.max_memory_reserved(device) / mib:,.0f} MiB")
    print("One full FP32 optimizer step completed. No checkpoint written.")


if __name__ == "__main__":
    main()
