import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRODUCTS_PATH = PROJECT_ROOT / "data/raw/products_train.csv"
MAPPING_PATH = PROJECT_ROOT / "data/processed/item_mapping.json"


def build_uk_item_mapping() -> dict[str, int]:
    products = pd.read_csv(
        PRODUCTS_PATH, usecols=["id", "locale"], dtype=str, keep_default_na=False
    )
    asins = products.loc[products["locale"].eq("UK"), "id"].str.strip()
    if asins.empty or asins.eq("").any() or asins.duplicated().any():
        raise ValueError("Expected a nonempty UK catalogue with unique, nonblank ASINs.")
    return dict(zip(sorted(asins), range(1, len(asins) + 1)))


if __name__ == "__main__":
    mapping = build_uk_item_mapping()
    MAPPING_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = MAPPING_PATH.with_suffix(".json.tmp")
    with temporary_path.open("w", encoding="utf-8") as output:
        json.dump(mapping, output, separators=(",", ":"))
    temporary_path.replace(MAPPING_PATH)
    print(f"Mapped {len(mapping):,} UK products. Padding ID: 0.")
    print(f"Saved to {MAPPING_PATH}")
