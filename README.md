# Sequential E-Commerce Recommender

**[Open the live storefront](https://sequential-recommender-render.vercel.app/)** · [How it works](https://sequential-recommender-render.vercel.app/know-how) · [API docs](https://sequential-recommender-render.onrender.com/docs)

A session-based product discovery demo built on the UK marketplace of Amazon-M2. Start with popular products, search the catalogue, then open a product to see recommendations based on your recent browsing. The catalogue contains 500,180 UK products and 142,077 candidate image URLs. Images load independently of product text, and missing images use a placeholder.

## Architecture

```mermaid
flowchart LR
    A["Next.js storefront on Vercel"] --> B["FastAPI on Render"]
    B --> C["SASRec · ONNX + Qdrant"]
    B --> D["Co-visitation · NumPy"]
    B --> E["Semantic search · Qdrant"]
    C --> F["LightGBM reranker"]
    D --> F
    E --> F
    F --> G["Top 20 · SQLite product details"]
    B --> H["Popularity fallback"]
    H --> G
```

| Stage | Implementation |
| --- | --- |
| Session retrieval | Frozen epoch-28 SASRec encodes the last 10 known product views into a 64-dimensional FP32 vector. Qdrant retrieves up to 100 candidates using dot product. |
| Co-visitation | Training-session pair counts yield up to 20 stored neighbours per product. Serving aggregates them with recency weights and returns up to 100 candidates. |
| Semantic retrieval | MiniLM encodes product title, brand, and description offline. PCA projects the embeddings to 128 dimensions. Qdrant retrieves products by cosine similarity to the last viewed item. |
| Ranking | LightGBM LambdaRank uses each candidate's channel ranks, channel count, and equal-weight RRF score. Popularity supplies empty sessions and backfills short lists. |
| Catalogue | Read-only SQLite provides titles, brands, snapshot prices, and available image URLs. Search matches names, brands, or ASINs. |

## Evaluation

The labelled Amazon-M2 UK release contains 1,182,181 sessions. The deterministic local split contains 945,646 training, 118,533 validation, and 118,002 local test sessions. Identical full sequences stay in the same split. These are session holdouts from the same release, with no chronological ordering assumed.

The comparison below uses the same candidate lists on 22,866 ranker-validation sessions. All sessions count, including those where retrieval missed the target. Candidate union recall was 64.31%.

| Ranker | HR@20 | NDCG@20 | MRR@100 |
| --- | ---: | ---: | ---: |
| Equal-weight RRF | 48.45% | 0.29927 | 0.24753 |
| Tuned RRF (SASRec 0.5, co-visitation 1, semantic 1) | 49.34% | 0.30722 | 0.25557 |
| LightGBM LambdaRank (84 trees) | **49.44%** | **0.31304** | **0.26260** |

These are local validation scores. Offline candidate generation used exact local semantic and SASRec search. Serving uses Qdrant for both vector searches. The official AIcrowd leaderboard uses a separate multilingual test population.

## Repository layout

| Path | Contents |
| --- | --- |
| `frontend/` | Next.js, TypeScript, and Tailwind storefront, plus same-origin API proxy routes |
| `api/main.py` | FastAPI serving API |
| `src/data/` | UK ID mapping, session splitting, datasets, and catalogue build |
| `src/models/`, `src/training/` | PyTorch SASRec, sampled training objective, and checkpoints workflow |
| `src/retrieval/`, `src/ranking/` | Retrieval artifacts, feature shards, RRF tuning, and LightGBM training |
| `src/evaluation/`, `src/inference/` | Retrieval metrics and ONNX export |
| `artifacts/` | Packaged serving artifacts required by the Docker build |

Raw training data, processed sessions, original checkpoints, and local environment files are kept outside Git. The Docker build reconstructs the split ONNX and SQLite files and runs one Uvicorn worker.

## Run the storefront locally

Use Node.js 24. The storefront defaults to the live Render backend. To use a different backend, set `RECOMMENDER_URL` in `frontend/.env.local`.

```sh
cd frontend
npm ci
npm run dev
```

Open [localhost:3000](http://localhost:3000). For local product descriptions, set `DESCRIPTIONS_DB` to a SQLite database containing `descriptions(asin, description)`. The frontend defaults to `../artifacts/product_descriptions.db`. The live storefront uses a description fallback when that database is unavailable.

## Run the API locally

Set `QDRANT_URL` and `QDRANT_API_KEY` in your local environment or a root `.env` file. The deployed encoder and Qdrant collection must use the same frozen checkpoint and product IDs.

```sh
docker build -t uk-recommender .
docker run --rm -p 8000:8000 --env-file .env uk-recommender
```

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Service health |
| GET | `/products?q=PlayStation` | Catalogue search by name, brand, or ASIN |
| GET | `/products/{asin}` | Product details |
| POST | `/recommend` | Ranked products for an ordered list of viewed ASINs |

```sh
curl -X POST https://sequential-recommender-render.onrender.com/recommend \
  -H 'Content-Type: application/json' \
  -d '{"product_ids":["B08CN3G4N9"],"top_k":20}'
```

An empty `product_ids` list returns popular products.

## Deploy

- **Render:** Create a Docker Web Service from the repository root. Use `/health` for health checks and set `QDRANT_URL` and `QDRANT_API_KEY` in Render's environment settings. The default collections are `uk_sasrec_epoch28` and `uk_semantic_minilm_pca128_v1`. Free instances may take time to wake up after inactivity.
- **Vercel:** Import the repo as a Next.js project with **Root Directory** set to `frontend` and **Node.js** set to 24.x. Set `RECOMMENDER_URL` to the public Render base URL. Vercel needs no Qdrant credentials.

## Data sources

- [Amazon-M2 dataset and challenge](https://kddcup23.github.io/)
- [UK product metadata source for image matching](https://github.com/VenkatNarayananNarayanan/Amazon-UK-Products-2023-Analysis)
- [Amazon Berkeley Objects](https://amazon-berkeley-objects.net/)

Stock and prices come from historical catalogue metadata. The Amazon listing is the place to check current price and availability. The storefront component was adapted from [Hirael E-commerce 4](https://github.com/MohammadShehadeh/hirael).
