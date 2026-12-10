"""Build the serving database from the UK catalogue and saved image URLs."""
import csv
import json
import sqlite3
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]


def main():
    data = ROOT / "data"
    processed = data / "processed"
    ids = json.loads((processed / "item_mapping.json").read_bytes())
    with (processed / "uk_image_candidates_merged.csv").open(encoding="utf-8-sig", newline="") as stream:
        images = {
            row["asin"]: row["image_url"] for row in csv.DictReader(stream)
            if urlparse(row["image_url"]).scheme == "https"
            and urlparse(row["image_url"]).hostname in {
                "m.media-amazon.com", "images-na.ssl-images-amazon.com",
                "amazon-berkeley-objects.s3.amazonaws.com",
            }
        }
    output = ROOT / "artifacts" / "products.db"
    temporary = output.with_suffix(".building")
    temporary.unlink(missing_ok=True)

    with sqlite3.connect(temporary) as db:
        db.execute("""CREATE TABLE products (
            item_id INTEGER PRIMARY KEY, asin TEXT UNIQUE NOT NULL, title TEXT NOT NULL,
            brand TEXT, dataset_price TEXT, image_url TEXT
        )""")
        with (data / "raw" / "products_train.csv").open(encoding="utf-8-sig", newline="") as stream:
            db.executemany(
                "INSERT INTO products VALUES (?, ?, ?, ?, ?, ?)",
                ((ids[row["id"]], row["id"], row["title"], row["brand"] or None,
                  row["price"] or None, images.get(row["id"]))
                 for row in csv.DictReader(stream) if row["locale"] == "UK"),
            )
        count, image_count = db.execute("SELECT count(*), count(image_url) FROM products").fetchone()
        if count != len(ids):
            raise ValueError("UK catalogue size differs from the trained ID mapping")
    db.close()
    temporary.replace(output)
    print(f"{count:,} products, {image_count:,} image URLs: {output}")


if __name__ == "__main__":
    main()
