# src/retrieval/semantic.py
#
# Single-item semantic retrieval for the UK catalogue.
# Offline: title + brand + description -> MiniLM -> PCA to 128D -> normalize.
# Online: most recent product's internal ID -> Qdrant -> similar product IDs.
#
# CMD from C:\Sequential Recommender:
#
# 1. Create a separate environment so the running SASRec job keeps its dependencies.
# conda create -n uk-semantic python=3.11 -y
# conda activate uk-semantic
# python -m pip install sentence-transformers scikit-learn pandas numpy qdrant-client tqdm
#
# 2. Build embeddings locally on CPU. Start with two CPU threads during training.
# python -m src.retrieval.semantic build --threads 2
#
# 3. Set QDRANT_URL and QDRANT_API_KEY in your local environment, then upload.
# python -m src.retrieval.semantic upload
#
# 4. Query by original UK ASIN to inspect the channel.
# python -m src.retrieval.semantic query --asin B08CN3G4N9 --limit 10

import argparse
import json
import os
from pathlib import Path

import numpy as np

from src.data.preprocess import MAPPING_PATH, PROJECT_ROOT


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 128
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "semantic_v1"
VECTOR_PATH = ARTIFACT_DIR / "vectors.npy"
PCA_PATH = ARTIFACT_DIR / "projection.npz"
COLLECTION = "uk_semantic_minilm_pca128_v1"


def build_vectors(threads, device="auto", batch_size=256):
    import pandas as pd
    import torch
    from sentence_transformers import SentenceTransformer
    from sklearn.decomposition import PCA
    from tqdm import tqdm

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
    print(f"Encoding on {device}")

    torch.set_num_threads(threads)
    model = SentenceTransformer(MODEL_NAME, device=device)
    if device == "cuda":
        model.half()  # fp16 is ~2x faster and fine for MiniLM

    # Bound work for long descriptions. Title and brand come first.
    model.max_seq_length = 96
    mapping = json.loads(MAPPING_PATH.read_bytes())
    products_path = PROJECT_ROOT / "data" / "raw" / "products_train.csv"
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    def encode(texts):
        return model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

    def product_batches():
        for chunk in pd.read_csv(
            products_path,
            usecols=["locale", "id", "title", "brand", "desc"],
            dtype=str,
            keep_default_na=False,
            chunksize=8192,
        ):
            uk = chunk.loc[chunk["locale"].eq("UK")]
            if uk.empty:
                continue
            ids = uk["id"].map(mapping).to_numpy(dtype=np.int64)
            texts = (
                uk["title"].str.strip()
                + ". " + uk["brand"].str.strip()
                + ". " + uk["desc"].str.strip()
            ).tolist()
            yield ids, texts

    # Checkpoint every catalogue chunk. Row i corresponds to internal product ID i.
    # A restarted build reuses the saved projection and completed vector rows.
    progress_path = ARTIFACT_DIR / "progress.json"
    partial_path = ARTIFACT_DIR / "vectors.partial.npy"
    if VECTOR_PATH.exists():
        print(f"Completed vectors already exist: {VECTOR_PATH}")
        return

    if progress_path.exists():
        # Resume: reuse the saved projection, skip the PCA sample entirely.
        state = json.loads(progress_path.read_text())
        with np.load(PCA_PATH) as saved:
            mean = saved["mean"]
            components = saved["components"]
        vectors = np.lib.format.open_memmap(partial_path, mode="r+")
        completed_chunks = state["completed_chunks"]
        completed_rows = state["completed_rows"]
        print(f"Resuming after chunk {completed_chunks} ({completed_rows:,} rows)")
    else:
        # Fresh start: MiniLM produces 384 dimensions. Fit a 128D projection on a
        # reproducible sample of catalogue metadata. Session histories and targets
        # are unused.
        rng = np.random.default_rng(42)
        sampled_ids = set(
            rng.choice(len(mapping), size=min(8192, len(mapping)), replace=False) + 1
        )
        sample_texts = []
        for ids, texts in product_batches():
            sample_texts.extend(
                text for item, text in zip(ids, texts) if item in sampled_ids
            )

        sample_vectors = model.encode(
            sample_texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=True,
        ).astype(np.float32)
        pca = PCA(n_components=DIM, svd_solver="randomized", random_state=42)
        pca.fit(sample_vectors)

        mean = pca.mean_.astype(np.float32)
        components = pca.components_.astype(np.float32)
        np.savez(PCA_PATH, mean=mean, components=components)
        vectors = np.lib.format.open_memmap(
            partial_path, mode="w+", dtype=np.float32,
            shape=(len(mapping) + 1, DIM),
        )
        vectors[0] = 0
        completed_chunks = completed_rows = 0

    with tqdm(total=len(mapping), initial=completed_rows, unit="products") as bar:
        for chunk_number, (ids, texts) in enumerate(product_batches(), start=1):
            if chunk_number <= completed_chunks:
                continue

            raw = encode(texts)
            projected = (raw - mean) @ components.T
            norms = np.linalg.norm(projected, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or (norms <= 0).any():
                raise ValueError(f"Invalid semantic vector in UK chunk {chunk_number}")

            vectors[ids] = projected / norms
            vectors.flush()
            completed_rows += len(ids)
            temporary = progress_path.with_suffix(".tmp")
            temporary.write_text(json.dumps({
                "completed_chunks": chunk_number,
                "completed_rows": completed_rows,
            }))
            temporary.replace(progress_path)
            bar.update(len(ids))

    if completed_rows != len(mapping):
        raise ValueError(f"Encoded {completed_rows} rows for {len(mapping)} products")

    del vectors  # Release the Windows file handle before renaming.
    partial_path.replace(VECTOR_PATH)
    progress_path.unlink(missing_ok=True)
    print(f"Saved {completed_rows:,} product vectors to {VECTOR_PATH}")


def get_client():
    from dotenv import load_dotenv
    from qdrant_client import QdrantClient

    load_dotenv(PROJECT_ROOT / ".env", override=False)

    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if not url or not api_key:
        raise ValueError("Set QDRANT_URL and QDRANT_API_KEY in the project .env file.")

    return QdrantClient(url=url, api_key=api_key, timeout=60)


def upload_vectors():
    from qdrant_client import models
    from tqdm import tqdm

    vectors = np.load(VECTOR_PATH, mmap_mode="r")
    client = get_client()

    # Keep semantic cosine search separate from SASRec dot-product search.
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE),
        )

    # Stable integer point IDs make rerunning an interrupted upload idempotent.
    for start in tqdm(range(1, len(vectors), 256), desc="Uploading batches"):
        stop = min(start + 256, len(vectors))
        client.upsert(
            collection_name=COLLECTION,
            points=models.Batch(
                ids=list(range(start, stop)),
                vectors=vectors[start:stop].tolist(),
            ),
            wait=True,
        )

    count = client.count(collection_name=COLLECTION, exact=True).count
    if count != len(vectors) - 1:
        raise ValueError(f"Expected {len(vectors) - 1:,} points, found {count:,}")
    print(f"Verified {count:,} indexed product IDs in {COLLECTION}")


def semantic_candidates(client, last_item_id, limit=100):
    """Return (internal product ID, cosine score) pairs for the latest known item."""
    if last_item_id is None or last_item_id <= 0 or limit <= 0:
        return []

    response = client.query_points(
        collection_name=COLLECTION,
        query=int(last_item_id),
        limit=limit + 1,
        with_payload=False,
        with_vectors=False,
    )
    return [
        (int(point.id), point.score)
        for point in response.points
        if point.id != last_item_id
    ][:limit]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build")
    build.add_argument("--threads", type=int, default=2)
    build.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    build.add_argument("--batch-size", type=int, default=256)

    commands.add_parser("upload")

    query = commands.add_parser("query")
    query.add_argument("--asin", required=True)
    query.add_argument("--limit", type=int, default=10)

    args = parser.parse_args()

    if args.command == "build":
        if args.threads < 1:
            parser.error("--threads must be positive")
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        build_vectors(args.threads, args.device, args.batch_size)
    elif args.command == "upload":
        upload_vectors()
    else:
        mapping = json.loads(MAPPING_PATH.read_bytes())
        if args.asin not in mapping:
            parser.error(f"Unknown UK ASIN: {args.asin}")
        hits = semantic_candidates(get_client(), mapping[args.asin], args.limit)
        asins = {item_id: asin for asin, item_id in mapping.items()}
        for rank, (item_id, score) in enumerate(hits, start=1):
            print(f"{rank:2d}. {asins[item_id]}  cosine={score:.4f}")
