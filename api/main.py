"""UK session recommendations backed by the frozen ranker and Qdrant."""
import os
import sqlite3
from contextlib import asynccontextmanager, closing
from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import Distance

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
K = 100
RRF_K = 60


class RecommendationRequest(BaseModel):
    product_ids: list[str] = Field(default_factory=list, max_length=100)
    top_k: int = Field(default=20, ge=1, le=20)


def connect(directory):
    return sqlite3.connect((directory / "products.db").resolve().as_uri() + "?mode=ro", uri=True)


def product(row):
    item_id, asin, title, brand, price, image_url = row
    return dict(asin=asin, title=title, brand=brand, dataset_price=price,
                product_url=f"https://www.amazon.co.uk/dp/{asin}", image_url=image_url)


def covisit(history, ids, counts):
    scores = {}
    for age, item in enumerate(reversed(history)):
        for neighbour, count in zip(ids[item], counts[item]):
            if neighbour == 0:
                break
            neighbour = int(neighbour)
            scores[neighbour] = scores.get(neighbour, 0.0) + 0.8 ** age * float(count)
    return sorted(scores, key=lambda item: (-scores[item], item))[:K]


def rank_candidates(channels, ranker):
    ranks = {}
    for column, candidates in enumerate(channels):
        for rank, item in enumerate(candidates, 1):
            ranks.setdefault(item, [np.nan] * 3)[column] = rank
    if not ranks:
        return []
    ids = np.asarray(list(ranks))
    channel_ranks = np.asarray(list(ranks.values()), dtype=np.float64)
    present = np.isfinite(channel_ranks)
    rrf = np.where(present, 1.0 / (RRF_K + channel_ranks), 0.0).sum(axis=1)
    features = np.column_stack((channel_ranks, present.sum(axis=1), rrf)).astype(np.float32)
    scores = ranker.predict(features, num_threads=1)
    return ids[np.lexsort((ids, -scores))].tolist()


@asynccontextmanager
async def lifespan(app):
    directory = Path(os.getenv("ARTIFACT_DIR", str(ROOT / "artifacts")))
    app.state.directory = directory
    with closing(connect(directory)) as db:
        db.execute("SELECT item_id FROM products LIMIT 1").fetchone()
    app.state.ids = np.load(directory / "covisitation_ids.npy", mmap_mode="r")
    app.state.counts = np.load(directory / "covisitation_scores.npy", mmap_mode="r")
    app.state.popular = np.load(directory / "popularity.npy", mmap_mode="r")
    app.state.ranker = lgb.Booster(model_file=str(directory / "lightgbm_epoch28/ranker.txt"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    app.state.encoder = ort.InferenceSession(str(directory / "sasrec.onnx"), options,
                                             providers=["CPUExecutionProvider"])
    client = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"], timeout=5)
    app.state.qdrant = client
    app.state.sas_collection = os.getenv("SASREC_COLLECTION", "uk_sasrec_epoch28")
    app.state.semantic_collection = os.getenv("SEMANTIC_COLLECTION", "uk_semantic_minilm_pca128_v1")
    try:
        for name, dimension, metric in (
            (app.state.sas_collection, 64, Distance.DOT),
            (app.state.semantic_collection, 128, Distance.COSINE),
        ):
            vectors = client.get_collection(name).config.params.vectors
            if getattr(vectors, "size", None) != dimension or vectors.distance != metric:
                raise RuntimeError(f"Unexpected vector configuration for {name}")
        yield
    finally:
        client.close()


app = FastAPI(title="UK Product Recommender", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}



@app.get("/products")
def search_products(q: str = Query(min_length=2, max_length=100)):
    query = q.strip()
    if len(query) < 2:
        return {"products": []}
    def escape(value):
        return value.replace("!", "!!").replace("%", "!%").replace("_", "!_")

    normalized = " ".join(query.lower().split())
    term = escape(normalized)
    tokens = list(dict.fromkeys(normalized.split()))
    aliases = {
        "playstation": ["ps5", "ps4", "play station"],
        "playstation 5": ["ps5", "play station 5"],
        "playstation 4": ["ps4", "play station 4"],
        "ps5": ["playstation 5", "play station 5"],
        "ps4": ["playstation 4", "play station 4"],
    }.get(normalized, [])
    searchable = "(title || ' ' || coalesce(brand, ''))"
    match_all = " AND ".join(f"{searchable} LIKE ? ESCAPE '!'" for _ in tokens)
    alias_matches = "".join(" OR title LIKE ? ESCAPE '!'" for _ in aliases)
    console_priority = ""
    if aliases:
        console_priority = """
            WHEN (title LIKE 'PlayStation%Console%' OR title LIKE 'Sony%Console%'
                  OR title LIKE 'PS5 Console%' OR title LIKE 'PS4 Console%'
                  OR title LIKE 'PlayStation 5%' OR title LIKE 'Sony PlayStation 5%')
                 AND title NOT LIKE '% for %' AND title NOT LIKE '% case%'
                 AND title NOT LIKE '% controller%' AND title NOT LIKE '% stand%'
                 AND title NOT LIKE '% skin%' AND title NOT LIKE '% cover%'
                 AND (? NOT IN ('ps5', 'playstation 5') OR title NOT LIKE '%PS4%')
                 AND (? NOT IN ('ps4', 'playstation 4') OR title NOT LIKE '%PS5%') THEN 1
        """
    with closing(connect(app.state.directory)) as db:
        rows = db.execute(
            f"""SELECT * FROM products
                WHERE asin = ? OR ({match_all}){alias_matches}
                ORDER BY CASE WHEN asin = ? THEN 0
                    {console_priority}
                    WHEN title = ? COLLATE NOCASE THEN 2
                    WHEN title LIKE ? ESCAPE '!' THEN 3
                    WHEN title LIKE ? ESCAPE '!' THEN 4
                    ELSE 5 END, length(title), item_id
                LIMIT 40""",
            (query.upper(), *(f"%{escape(token)}%" for token in tokens),
             *(f"%{escape(alias)}%" for alias in aliases), query.upper(),
             *([normalized] * 2 if aliases else []), normalized, f"{term}%", f"%{term}%"),
        ).fetchall()
    return {"products": [product(row) for row in rows]}


@app.get("/products/{asin}")
def get_product(asin: str):
    with closing(connect(app.state.directory)) as db:
        row = db.execute("SELECT * FROM products WHERE asin = ?", (asin.strip().upper(),)).fetchone()
    if row is None:
        raise HTTPException(404, "Product not found")
    return product(row)


@app.post("/recommend")
def recommend(request: RecommendationRequest):
    state = app.state
    asins = [asin.strip().upper() for asin in request.product_ids]
    with closing(connect(state.directory)) as db:
        mapping = {}
        if asins:
            marks = ",".join("?" for _ in asins)
            mapping = dict(db.execute(f"SELECT asin, item_id FROM products WHERE asin IN ({marks})", asins))
        history = [mapping[asin] for asin in asins if asin in mapping][-10:]
        ranked = []
        if history:
            inputs = np.zeros((1, 10), dtype=np.int64)
            inputs[0, :len(history)] = history
            vector = state.encoder.run(None, {"history": inputs})[0][0].tolist()
            try:
                sequential = state.qdrant.query_points(state.sas_collection, query=vector, limit=K).points
                semantic = state.qdrant.query_points(state.semantic_collection, query=history[-1], limit=K+1).points
            except UnexpectedResponse as error:
                raise HTTPException(503, "Recommendation search unavailable") from error
            ranked = rank_candidates((
                [int(hit.id) for hit in sequential],
                covisit(history, state.ids, state.counts),
                [int(hit.id) for hit in semantic if hit.id != history[-1]][:K],
            ), state.ranker)
        # Append enough popular products to handle missing catalogue rows or candidates.
        selected = list(dict.fromkeys([*ranked[:request.top_k], *state.popular[:request.top_k * 2].tolist()]))
        marks = ",".join("?" for _ in selected)
        rows = {row[0]: product(row) for row in db.execute(
            f"SELECT * FROM products WHERE item_id IN ({marks})", selected
        )}
    return {"recommendations": [rows[item] for item in selected if item in rows][:request.top_k]}
