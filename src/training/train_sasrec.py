# src/training/train_sasrec.py
#
# First run: train one epoch, validate, and save best/latest checkpoints.
# CMD from C:\Sequential Recommender:
# "C:\Users\gdeep\anaconda3\envs\book-recommender-system\python.exe" -m src.training.train_sasrec --epochs 1
#
# Continue later. --epochs is the total number of epochs, including completed ones:
# "C:\Users\gdeep\anaconda3\envs\book-recommender-system\python.exe" -m src.training.train_sasrec --resume --epochs 20

import argparse
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data.dataset import SessionDataset
from src.data.preprocess import MAPPING_PATH, PROJECT_ROOT
from src.evaluation.metrics import exact_target_ranks, metrics_at_20
from src.models.sasrec import SASRec
from src.training.objective import next_item_loss, sample_negatives


SEED = 42
BATCH_SIZE = 128
NUM_NEGATIVES = 32
LEARNING_RATE = 1e-3
PATIENCE = 3

# Use the same 2,048 validation sessions each epoch to keep checkpoint selection
# practical on the RTX 3050. Every selected session is scored against all
# 500,180 products. Full-validation evaluation follows checkpoint selection.
VALIDATION_SIZE = 2048

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "sasrec"
LATEST_PATH = CHECKPOINT_DIR / "latest.pt"
BEST_PATH = CHECKPOINT_DIR / "best.pt"
HISTORY_PATH = CHECKPOINT_DIR / "history.json"


def save_checkpoint(path, state):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    ranks = []

    for histories, _, targets in loader:
        histories = histories.to(device)
        targets = targets.to(device)
        session_vectors = model(histories)
        batch_ranks = exact_target_ranks(
            session_vectors,
            model.item_embedding.weight,
            targets,
            chunk_size=8192,
        )
        ranks.append(batch_ranks.cpu())

    return metrics_at_20(torch.cat(ranks))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the active Python environment.")
    if args.resume and not LATEST_PATH.exists():
        raise FileNotFoundError(f"No checkpoint to resume: {LATEST_PATH}")
    if not args.resume and (LATEST_PATH.exists() or BEST_PATH.exists()):
        raise FileExistsError("A SASRec checkpoint already exists. Use --resume.")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(SEED)

    model_config = {
        "num_products": len(json.loads(MAPPING_PATH.read_bytes())),
        "max_length": 10,
        "embedding_dim": 64,
        "num_heads": 2,
        "num_blocks": 2,
        "feedforward_dim": 128,
        "dropout": 0.1,
    }

    train_data = SessionDataset(
        MAPPING_PATH.parent / "uk_train.parquet",
        max_length=model_config["max_length"],
    )
    validation_data = SessionDataset(
        MAPPING_PATH.parent / "uk_validation.parquet",
        max_length=model_config["max_length"],
    )

    # Persist the actual row indices so subsequent models can use exactly the
    # same validation subset. Keep the processed split files fixed across runs.
    index_path = CHECKPOINT_DIR / "validation_indices.npy"
    if args.resume:
        validation_indices = np.load(index_path)
    else:
        rng = np.random.default_rng(SEED)
        validation_indices = np.sort(
            rng.choice(
                len(validation_data),
                size=min(VALIDATION_SIZE, len(validation_data)),
                replace=False,
            )
        )
        np.save(index_path, validation_indices)

    validation_loader = DataLoader(
        Subset(validation_data, validation_indices.tolist()),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    train_ids = np.load(PROJECT_ROOT / "artifacts" / "popularity.npy")
    train_item_ids = torch.as_tensor(train_ids, dtype=torch.long, device=device)

    model = SASRec(**model_config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, foreach=False
    )

    start_epoch = 1
    best_ndcg = -1.0
    stale_epochs = 0
    history = []

    if args.resume:
        checkpoint = torch.load(LATEST_PATH, map_location="cpu", weights_only=True)
        if checkpoint["model_config"] != model_config:
            raise ValueError("Checkpoint model configuration differs from this run.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"] + 1
        best_ndcg = checkpoint["best_ndcg"]
        stale_epochs = checkpoint["stale_epochs"]
        history = checkpoint["history"]
        del checkpoint

    if start_epoch > args.epochs or stale_epochs >= PATIENCE:
        print(f"Completed epochs: {start_epoch - 1}. Best validation NDCG@20: {best_ndcg:.5f}")
        return

    print(f"Training sessions: {len(train_data):,}", flush=True)
    print(f"Fixed validation sessions per epoch: {len(validation_indices):,}", flush=True)
    print(f"Checkpoint directory: {CHECKPOINT_DIR}", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        # An epoch-specific seed makes shuffle, dropout, and negative sampling
        # restart from the same RNG sequence when resuming at an epoch boundary.
        torch.manual_seed(SEED + epoch)
        generator = torch.Generator().manual_seed(SEED + epoch)
        train_loader = DataLoader(
            train_data,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=generator,
            num_workers=0,
        )

        model.train()
        started = time.perf_counter()
        loss_sum = torch.zeros((), device=device)
        examples = 0

        for step, (histories, _, targets) in enumerate(train_loader, start=1):
            histories = histories.to(device)
            targets = targets.to(device)

            negatives = sample_negatives(
                histories, targets, train_item_ids, num_negatives=NUM_NEGATIVES
            )
            optimizer.zero_grad(set_to_none=True)
            loss = next_item_loss(model, histories, targets, negatives)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {step}")

            loss.backward()
            optimizer.step()

            batch_size = targets.size(0)
            loss_sum += loss.detach() * batch_size
            examples += batch_size

            if step == 1 or step % 250 == 0:
                elapsed = time.perf_counter() - started
                print(
                    f"Epoch {epoch} | step {step:,}/{len(train_loader):,} | "
                    f"mean loss {loss_sum.item() / examples:.4f} | "
                    f"{examples / elapsed:,.0f} sessions/s",
                    flush=True,
                )

        train_loss = loss_sum.item() / examples
        print(f"Validating epoch {epoch} against the full catalogue...", flush=True)
        metrics = validate(model, validation_loader, device)
        improved = metrics["ndcg@20"] > best_ndcg

        if improved:
            best_ndcg = metrics["ndcg@20"]
            stale_epochs = 0
            save_checkpoint(
                BEST_PATH,
                {
                    "epoch": epoch,
                    "model_config": model_config,
                    "model": model.state_dict(),
                    "validation_metrics": metrics,
                },
            )
        else:
            stale_epochs += 1

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_sessions": len(validation_indices),
            **metrics,
            "elapsed_seconds": round(time.perf_counter() - started, 1),
        })

        save_checkpoint(
            LATEST_PATH,
            {
                "epoch": epoch,
                "model_config": model_config,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_ndcg": best_ndcg,
                "stale_epochs": stale_epochs,
                "history": history,
            },
        )
        HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")

        print(
            f"Epoch {epoch} complete | loss {train_loss:.4f} | "
            f"HR@20 {metrics['hit_rate@20']:.2%} | "
            f"NDCG@20 {metrics['ndcg@20']:.5f} | "
            f"MRR@20 {metrics['mrr@20']:.5f} | "
            f"best epoch: {'yes' if improved else 'no'}",
            flush=True,
        )

        if stale_epochs >= PATIENCE:
            print(f"Early stopping after {PATIENCE} epochs without an NDCG@20 improvement.")
            break


if __name__ == "__main__":
    main()
