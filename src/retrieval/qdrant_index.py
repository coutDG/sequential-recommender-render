"""Upload vectors from the same frozen epoch-28 checkpoint used by the ranker."""
from pathlib import Path
import os

import torch
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

ROOT = Path(__file__).resolve().parents[2]


def main():
    load_dotenv(ROOT / ".env")
    checkpoint = torch.load(ROOT / "checkpoints/ranker/sasrec_frozen.pt",
                            map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != 28:
        raise ValueError("The deployed ranker expects frozen SASRec epoch 28")
    weights = checkpoint["model"]["item_embedding.weight"].numpy()
    name = os.getenv("SASREC_COLLECTION", "uk_sasrec_epoch28")
    client = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"], timeout=60)
    try:
        if not client.collection_exists(name):
            client.create_collection(name, vectors_config=models.VectorParams(
                size=weights.shape[1], distance=models.Distance.DOT))
        config = client.get_collection(name).config.params.vectors
        if getattr(config, "size", None) != weights.shape[1] or config.distance != models.Distance.DOT:
            raise ValueError(f"Collection {name} has incompatible settings")
        client.upload_points(
            name, (models.PointStruct(id=i, vector=weights[i].tolist())
                   for i in range(1, len(weights))),
            batch_size=512, parallel=1, wait=True,
        )
        count = client.count(name, exact=True).count
        if count != len(weights) - 1:
            raise RuntimeError(f"Expected {len(weights)-1} products, found {count}")
        print(f"{count:,} SASRec products in {name}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
