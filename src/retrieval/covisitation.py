# src/retrieval/covisitation.py
# Run from the project root: python -m src.retrieval.covisitation

import json
import sqlite3
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from src.data.preprocess import MAPPING_PATH, PROJECT_ROOT


TOP_NEIGHBOURS = 20
PAIR_BUFFER_LIMIT = 250_000


def flush_pairs(db, pairs):
    with db:
        db.executemany(
            """
            INSERT INTO pairs (a, b, frequency) VALUES (?, ?, ?)
            ON CONFLICT (a, b)
            DO UPDATE SET frequency = frequency + excluded.frequency
            """,
            ((a, b, count) for (a, b), count in pairs.items()),
        )
    pairs.clear()


def main():
    train_path = MAPPING_PATH.parent / "uk_train.parquet"
    num_products = len(json.loads(MAPPING_PATH.read_bytes()))
    artifact_dir = PROJECT_ROOT / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=artifact_dir) as temp:
        db = sqlite3.connect(Path(temp) / "pairs.sqlite")
        try:
            db.execute("""
                CREATE TABLE pairs (
                    a INTEGER NOT NULL,
                    b INTEGER NOT NULL,
                    frequency INTEGER NOT NULL,
                    PRIMARY KEY (a, b)
                ) WITHOUT ROWID
            """)

            pairs = Counter()
            sessions = 0
            train = pq.ParquetFile(train_path)

            for batch in train.iter_batches(
                batch_size=8192, columns=["history", "target"]
            ):
                histories = batch.column("history").to_pylist()
                targets = batch.column("target").to_pylist()

                for history, target in zip(histories, targets):
                    items = set(history)
                    items.add(target)
                    pairs.update(combinations(sorted(items), 2))

                    if len(pairs) >= PAIR_BUFFER_LIMIT:
                        flush_pairs(db, pairs)

                sessions += batch.num_rows
                if sessions // 100_000 != (sessions - batch.num_rows) // 100_000:
                    print(f"Counted pairs in {sessions:,} training sessions", flush=True)

            flush_pairs(db, pairs)

            shape = (num_products + 1, TOP_NEIGHBOURS)
            neighbour_ids = np.zeros(shape, dtype=np.int32)
            neighbour_scores = np.zeros(shape, dtype=np.float32)
            filled = np.zeros(num_products + 1, dtype=np.uint8)

            query = "SELECT a, b, frequency FROM pairs ORDER BY frequency DESC, a, b"
            for a, b, frequency in db.execute(query):
                for item, neighbour in ((a, b), (b, a)):
                    slot = int(filled[item])
                    if slot < TOP_NEIGHBOURS:
                        neighbour_ids[item, slot] = neighbour
                        neighbour_scores[item, slot] = frequency
                        filled[item] = slot + 1
        finally:
            db.close()

    for name, array in (
        ("covisitation_ids", neighbour_ids),
        ("covisitation_scores", neighbour_scores),
    ):
        np.save(artifact_dir / f"{name}.npy", array)

    print(f"Training sessions: {sessions:,}")
    print(f"Products with neighbours: {np.count_nonzero(filled):,}")
    print(f"Products with all 20 neighbours: {np.count_nonzero(filled == 20):,}")
    print(f"Array shape: {neighbour_ids.shape}")
    print(f"Combined array size: {(neighbour_ids.nbytes + neighbour_scores.nbytes) / 1e6:.2f} MB")
    print(f"Saved both arrays to {artifact_dir}")


if __name__ == "__main__":
    main()
