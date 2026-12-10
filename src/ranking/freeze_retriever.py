# Run in CMD from C:\Sequential Recommender:
# python -m src.ranking.freeze_retriever

import os
import shutil
from tempfile import NamedTemporaryFile

import torch

from src.data.preprocess import PROJECT_ROOT
from src.models.sasrec import SASRec


def main():
    source = PROJECT_ROOT / "checkpoints" / "sasrec" / "best.pt"
    destination = PROJECT_ROOT / "checkpoints" / "ranker" / "sasrec_frozen.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)

    def verify(path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = SASRec(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["model"], strict=True)
        return checkpoint["epoch"], checkpoint["model_config"]["num_products"]

    if destination.exists():
        epoch, num_products = verify(destination)
        print("Reusing the existing frozen checkpoint.")
    else:
        # Copy to a temporary file first so an interrupted copy can be retried.
        with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
            temp_path = temp.name

        try:
            shutil.copyfile(source, temp_path)
            epoch, num_products = verify(temp_path)
            os.replace(temp_path, destination)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    print(f"Frozen SASRec epoch: {epoch}")
    print(f"Catalogue products: {num_products:,}")
    print(f"Checkpoint: {destination}")


if __name__ == "__main__":
    main()
