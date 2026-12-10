# CMD from C:\Sequential Recommender:
# python -m src.ranking.prepare_ranker_split

import hashlib

import numpy as np
import pyarrow.parquet as pq

from src.data.preprocess import MAPPING_PATH, PROJECT_ROOT


def main():
    validation_path = MAPPING_PATH.parent / "uk_validation.parquet"
    selection_path = PROJECT_ROOT / "checkpoints/sasrec/validation_indices.npy"
    output_path = MAPPING_PATH.parent / "ranker_split.npz"

    table = pq.read_table(validation_path, columns=["history", "target"])
    selection_rows = np.load(selection_path)
    if not (
        len(np.unique(selection_rows)) == len(selection_rows)
        and np.all((selection_rows >= 0) & (selection_rows < len(table)))
    ):
        raise ValueError("Checkpoint-selection indices do not match the validation file.")

    # Group by the input the ranker will see: the latest 10 product IDs.
    # Identical inputs stay together even if their observed next items differ.
    # The target never determines the partition.
    histories = table.column("history")
    keys = []
    for chunk in histories.chunks:
        for history in chunk.to_pylist():
            recent = np.asarray(history[-10:], dtype="<i4")
            keys.append(
                hashlib.blake2b(
                    recent.tobytes(),
                    digest_size=16,
                    person=b"ranker-split-v1",
                ).digest()
            )

    # Also exclude repeats of checkpoint-selection histories elsewhere in the file.
    selection_keys = {keys[int(i)] for i in selection_rows}
    train_rows = []
    validation_rows = []

    for row, key in enumerate(keys):
        if key in selection_keys:
            continue

        bucket = int.from_bytes(key[:8], "big") % 10
        if bucket < 8:
            train_rows.append(row)
        else:
            validation_rows.append(row)

    assert train_rows and validation_rows
    assert {keys[i] for i in train_rows}.isdisjoint(
        keys[i] for i in validation_rows
    )

    np.savez_compressed(
        output_path,
        train_rows=np.asarray(train_rows, dtype=np.int32),
        validation_rows=np.asarray(validation_rows, dtype=np.int32),
    )

    print(f"Source UK validation sessions: {len(table):,}")
    print(f"Excluded checkpoint-selection sessions and matching histories: "
          f"{len(table) - len(train_rows) - len(validation_rows):,}")
    print(f"Ranker training sessions: {len(train_rows):,}")
    print(f"Ranker validation sessions: {len(validation_rows):,}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
