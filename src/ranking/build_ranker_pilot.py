# CMD from C:\Sequential Recommender:
# python -m src.ranking.build_ranker_pilot

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Subset
import argparse
from pathlib import Path
from src.data.dataset import SessionDataset
from src.data.preprocess import MAPPING_PATH, PROJECT_ROOT
from src.evaluation.evaluate_covisitation import recommend
from src.models.sasrec import SASRec
import sqlite3


ARTIFACTS = PROJECT_ROOT / "artifacts"
PROCESSED = MAPPING_PATH.parent
PILOT_SIZE = 512
TOP_K = 100


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "validation"], required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shard-size", type=int, default=2048)
    args = parser.parse_args()

    if args.shard < 0 or args.shard_size < 1:
        parser.error("--shard must be nonnegative and --shard-size must be positive")

    with np.load(PROCESSED / "ranker_split.npz") as split:
        split_rows = split[f"{args.split}_rows"]

    start = args.shard * args.shard_size
    if start >= len(split_rows):
        parser.error(f"Shard {args.shard} starts beyond the {len(split_rows):,} rows")

    pilot_rows = split_rows[start : start + args.shard_size]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(
        PROJECT_ROOT / "checkpoints/ranker/sasrec_frozen.pt",
        map_location="cpu",
        weights_only=True,
    )
    epoch = checkpoint["epoch"]
    config = checkpoint["model_config"]
    model = SASRec(**config)
    model.load_state_dict(checkpoint["model"])
    model = model.to(device).eval()
    del checkpoint

    dataset = SessionDataset(
        PROCESSED / "uk_validation.parquet",
        max_length=config["max_length"],
    )
    loader = DataLoader(
        Subset(dataset, pilot_rows.tolist()),
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )
    neighbour_ids = np.load(ARTIFACTS / "covisitation_ids.npy", mmap_mode="r")
    neighbour_scores = np.load(ARTIFACTS / "covisitation_scores.npy", mmap_mode="r")

    schema = pa.schema([
        ("session_row", pa.int32()),       # Group key; exclude from model features.
        ("candidate_id", pa.int32()),      # Product identifier; exclude from features.
        ("label", pa.int8()),
        ("sasrec_rank", pa.int16()),       # Null means this channel missed the item.
        ("covisit_rank", pa.int16()),
        ("semantic_rank", pa.int16()),
        ("channel_count", pa.int8()),
        ("rrf_score", pa.float32()),       # Also lets us reproduce the RRF baseline.
    ])

    output_dir = (
        PROCESSED / f"ranker_epoch{epoch}_local" / f"shards_{args.shard_size}" / args.split
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"part_{args.shard:04d}.parquet"

    if output.exists():
        saved_ids = pq.read_table(output, columns=["session_row"])["session_row"]
        if not np.array_equal(np.unique(saved_ids.to_numpy()), np.sort(pilot_rows)):
            raise RuntimeError(f"Existing shard contains unexpected session IDs: {output}")
        print(f"Already complete: {output}")
        return
    
    temporary = output.with_suffix(".partial.parquet")
    semantic_cache = {}
    sessions_done = 0
    candidate_count = 0
    positive_sessions = 0
    vector_path = ARTIFACTS / "semantic_v1" / "vectors.npy"
    raw = np.load(vector_path, mmap_mode="c")
    if raw.shape != (config["num_products"] + 1, 128) or raw.dtype != np.float32:
        raise ValueError(f"Unexpected semantic vectors: {raw.shape}, {raw.dtype}")
    catalogue = torch.from_numpy(raw).to(device)
    # Share neighbours across shards. A rebuilt vector file gets a new cache.
    cache_path = PROCESSED / f"semantic_top{TOP_K}_{vector_path.stat().st_mtime_ns}.sqlite"
    db = sqlite3.connect(cache_path, timeout=60)
    db.execute("CREATE TABLE IF NOT EXISTS neighbours (id INTEGER PRIMARY KEY, ids BLOB NOT NULL)")
    print(f"Local semantic search on {device}: {vector_path}", flush=True)

    try:
        with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
            for histories, lengths, targets in loader:
                # Match the previous RRF evaluator, including its tie rule.
                vectors = model(histories.to(device))
                logits = vectors @ model.item_embedding.weight[1:].T
                order = torch.argsort(logits, dim=1, descending=True, stable=True)
                sasrec_lists = (order[:, :TOP_K] + 1).tolist()
                del logits, order

                last_ids = histories.gather(1, (lengths - 1)[:, None]).flatten().tolist()
                needed = sorted(set(last_ids).difference(semantic_cache))
                if needed:
                    placeholders = ",".join("?" for _ in needed)
                    for item, blob in db.execute(
                        f"SELECT id, ids FROM neighbours WHERE id IN ({placeholders})", needed
                    ):
                        semantic_cache[item] = np.frombuffer(blob, dtype="<i4").tolist()
                    missing = [item for item in needed if item not in semantic_cache]
                    if missing:
                        query_ids = torch.tensor(missing, device=device)
                        similarities = catalogue[query_ids] @ catalogue.T
                        similarities[:, 0] = -torch.inf
                        similarities.scatter_(1, query_ids[:, None], -torch.inf)
                        # Stable order resolves equal cosine scores by ascending ID.
                        ranked = torch.argsort(similarities, descending=True, stable=True)
                        top = ranked[:, :TOP_K].to(torch.int32).cpu().numpy()
                        del similarities, ranked
                        with db:
                            for item, row in zip(missing, top):
                                db.execute("INSERT OR IGNORE INTO neighbours VALUES (?, ?)",
                                           (item, row.astype("<i4", copy=False).tobytes()))
                                semantic_cache[item] = row.tolist()

                records = []
                for j, sasrec_ids in enumerate(sasrec_lists):
                    history = histories[j, :lengths[j].item()].tolist()
                    target = targets[j].item()
                    session_row = int(pilot_rows[sessions_done])
                    last_item = history[-1]

                    covisit_ids = recommend(history, neighbour_ids, neighbour_scores)
                    # Preserve one row per unique candidate and the original
                    # rank it received from each channel.
                    candidate_ranks = {}
                    channels = (sasrec_ids, covisit_ids, semantic_cache[last_item])
                    for channel, candidates in enumerate(channels):
                        for rank, item in enumerate(candidates[:TOP_K], start=1):
                            ranks = candidate_ranks.setdefault(int(item), [None] * 3)
                            ranks[channel] = rank

                    positive_sessions += int(target in candidate_ranks)
                    for item, ranks in candidate_ranks.items():
                        available = [rank for rank in ranks if rank is not None]
                        records.append({
                            "session_row": session_row,
                            "candidate_id": item,
                            "label": int(item == target),
                            "sasrec_rank": ranks[0],
                            "covisit_rank": ranks[1],
                            "semantic_rank": ranks[2],
                            "channel_count": len(available),
                            "rrf_score": sum(1.0 / (60 + rank) for rank in available),
                        })

                    sessions_done += 1

                writer.write_table(pa.Table.from_pylist(records, schema=schema))
                candidate_count += len(records)

                if sessions_done % 128 == 0:
                    print(f"Processed {sessions_done}/{len(pilot_rows)}", flush=True)

        if sessions_done != len(pilot_rows):
            raise RuntimeError("Pilot ended before all sampled sessions were processed.")
        if pq.ParquetFile(temporary).metadata.num_rows != candidate_count:
            raise RuntimeError("Saved candidate row count differs from generated count.")
        temporary.replace(output)
    finally:
        db.close()
        temporary.unlink(missing_ok=True)

    file_size = output.stat().st_size
    print(f"Frozen SASRec epoch: {epoch}")
    print(f"Pilot sessions: {sessions_done:,}")
    print(f"Candidate rows: {candidate_count:,}")
    print(f"Mean candidates per session: {candidate_count / sessions_done:.1f}")
    print(f"Sessions with a positive candidate: {positive_sessions}/{sessions_done}")
    print(f"Candidate recall: {positive_sessions / sessions_done:.2%}")
    print(f"Pilot Parquet size: {file_size / 1024**2:.2f} MiB")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
