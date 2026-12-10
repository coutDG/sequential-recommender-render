"""Make reproducible UK session holdouts from the labelled training release."""
import hashlib
import json
import re
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .preprocess import PROJECT_ROOT, MAPPING_PATH

SOURCE = PROJECT_ROOT / "data/raw/sessions_train.csv"
DEST = MAPPING_PATH.parent
HISTORY = re.compile(r"\[\s*'[A-Z0-9]{10}'(?:\s+'[A-Z0-9]{10}')*\s*\]")
ASIN = re.compile(r"[A-Z0-9]{10}")
SCHEMA = pa.schema([("source_row", pa.int64()), ("history", pa.list_(pa.int32())),
                    ("target", pa.int32())])


def split_sessions():
    mapping = json.loads(MAPPING_PATH.read_bytes())
    names = ("train", "validation", "local_test")
    counts = dict.fromkeys(names, 0)
    with TemporaryDirectory(dir=DEST) as directory:
        paths = {name: Path(directory) / f"uk_{name}.parquet" for name in names}
        with ExitStack() as stack:
            writers = {name: stack.enter_context(pq.ParquetWriter(path, SCHEMA))
                       for name, path in paths.items()}
            for chunk in pd.read_csv(SOURCE, dtype=str, keep_default_na=False, chunksize=50000):
                batches = {name: [] for name in names}
                uk = chunk.loc[chunk["locale"].eq("UK"), ["prev_items", "next_item"]]
                for row, raw, target in uk.itertuples(name=None):
                    if not HISTORY.fullmatch(raw):
                        raise ValueError(f"Unexpected history at source row {row}")
                    history = ASIN.findall(raw)
                    # Fixed-width ASINs give an unambiguous key for the full sequence.
                    key = ("".join(history) + target).encode("ascii")
                    digest = hashlib.blake2b(key, digest_size=8, person=b"uk-split-v1").digest()
                    bucket = int.from_bytes(digest, "big") % 100
                    name = "train" if bucket < 80 else "validation" if bucket < 90 else "local_test"
                    batches[name].append({"source_row": row, "history": [mapping[a] for a in history],
                                          "target": mapping[target]})
                for name, records in batches.items():
                    if records:
                        writers[name].write_table(pa.Table.from_pylist(records, schema=SCHEMA))
                        counts[name] += len(records)
        for name, path in paths.items():
            assert pq.ParquetFile(path).metadata.num_rows == counts[name] > 0
        for name, path in paths.items():
            path.replace(DEST / path.name)
            print(f"{name}: {counts[name]:,}")
        print(f"Total UK sessions: {sum(counts.values()):,}")


if __name__ == "__main__":
    split_sessions()
