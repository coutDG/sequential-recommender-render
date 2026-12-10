# Sequential E-Commerce Recommender

A session-based recommendation backend built step by step using Amazon-M2 UK shopping sessions. The initial focus is recommendation quality, low CPU latency, compact memory use, and understandable implementation.

## Current status

The repository contains the project skeleton and dependency declarations. Python modules and configuration are still empty. No dataset has been downloaded, and no training, evaluation, API, or deployment has been implemented. Dependencies have not yet been installed or validated as a complete set.

## Working environment

- Project directory: `C:\Sequential Recommender`
- Existing Conda environment: `book-recommender-system`
- Inspected Python: 3.11.18
- Existing PyTorch: 2.11.0+cu128
- Local hardware: NVIDIA RTX 3050 with 4 GB VRAM, Ryzen 7 processor, 16 GB system RAM

Develop one notebook cell or Python module at a time. Run and inspect each major step before continuing. Save intermediate artifacts and resumable checkpoints.

## Planned architecture

Exactly three retrieval channels:

1. **SASRec:** encode the most recent valid product interactions into a session vector.
2. **Co-visitation:** aggregate precomputed neighbours of recent products, retaining up to 20 neighbours per product.
3. **Popularity:** use training-only interaction counts for cold start and candidate backfill.

Fuse channel rankings with Reciprocal Rank Fusion (initial constant 60 and equal weights), then return the top 20 products. Previously viewed products are not automatically excluded.

The current retrieval direction is Qdrant Cloud in place of a local FAISS index. Upload learned FP32 product vectors and retrieve using dot-product similarity, without normalization. This changes the original local-only deployment plan and adds network latency; benchmark it before finalizing deployment. Qdrant is the search backend for the SASRec channel, not a fourth retrieval channel. FAISS can remain an optional local benchmarking tool.

Initial SASRec settings: sequence length 10, embedding dimension 64, two attention heads, two transformer blocks, feed-forward dimension 128, dropout 0.1, batch size 128, FP32. Use causal attention and padding masks, and share input/output product embeddings. Explain and select the sampled-negative objective before implementation. Do not introduce quantization or additional production models.

## Data and leakage prevention

Use the official [Amazon-M2 dataset](https://kddcup23.github.io/) and its applicable license and access terms. Start with the UK locale; Amazon-M2 does not include a US locale.

The full UK catalogue is approximately 500,000 products. Catalogue size remains subject to EDA and resource benchmarks; do not filter to 100,000 products automatically. Inspect session lengths, frequencies, coverage, metadata, missing values, repeated interactions, cold-start products, and split information first.

Preserve interaction order. Do not randomly sample individual interactions or silently delete out-of-catalogue products and join the remaining transitions. Select catalogue membership and fit all retrieval artifacts using training data only. Reserve padding ID 0 and keep consistent ASIN/internal-ID mappings.

Inspect the acquired release for timestamps, split boundaries, and available labels. Use official splits when suitable; otherwise document the limitations of any session-level split. Do not assume file row order provides a chronological split. Never use validation/test targets to construct popularity, co-visitation, or model-training artifacts.

## Project layout

```text
configs/config.yaml              Configuration (currently empty)
data/raw/                        Original downloaded files
data/processed/                  Derived splits and mappings
notebooks/                       EDA and experiments
src/data/                        Preprocessing and training datasets
src/models/sasrec.py              SASRec encoder
src/training/train_sasrec.py      Training and checkpointing
src/retrieval/                    Sequential, co-visitation, popularity, Qdrant
src/ranking/fusion.py             Reciprocal Rank Fusion
src/evaluation/                  Metrics and benchmarks
src/inference/                   ONNX export and recommendation pipeline
checkpoints/                     Best/latest training checkpoints
artifacts/                       Generated deployment artifacts
api/main.py                      FastAPI application
tests/                          Tests (directory is currently empty)
```

## Dependency setup

Run from an Anaconda-enabled PowerShell terminal:

```powershell
conda activate book-recommender-system
Set-Location 'C:\Sequential Recommender'
python -c "import sys, torch; print(sys.executable); print(torch.__version__); print(torch.cuda.is_available())"
```

Inspect the output before installing or replacing PyTorch. The existing environment already has a CUDA-enabled build. If a different build is required, use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). The CUDA version shown by `nvidia-smi` is not the installed PyTorch CUDA runtime version.

When ready to install development dependencies:

```powershell
python -m pip install -r requirements.txt
python -m pip check
```

For a separate deployment environment, install only:

```powershell
python -m pip install -r requirements-inference.txt
```

The training requirements include the inference requirements so local ONNX parity checks and end-to-end evaluation use the same runtime packages. Version ranges are provisional, not a tested lockfile. Record exact working versions after validating this environment. SQLite support comes from Python's standard library. Neither installation command has been run as part of project scaffolding.

## Artifacts and deployment plan

Train locally with PyTorch. Save best/latest checkpoints, configuration, mapping, history, validation metrics, and learned product embeddings. Export only the session encoder to FP32 ONNX and verify its output against PyTorch.

Planned serving artifacts include `sasrec.onnx`, co-visitation ID/score arrays, popularity IDs, item mapping, and a read-only `products.db`. Product retrieval vectors reside in Qdrant. Do not load the separate exported vector file during serving once it has been uploaded. The ONNX encoder still needs its own input product embedding table.

For 500,000 products, approximate raw storage is:

| Component | Decimal MB |
|---|---:|
| SASRec weights, including 64-dimensional FP32 product embeddings | 128.3 |
| Co-visitation: 20 int32 IDs and 20 float32 scores per product | 80 |
| Full popularity ID list as int32 | 2 |
| Product retrieval vectors in Qdrant, excluding index/payload overhead | 128 |

The roughly 210 MB Render-side subtotal is not a process RAM measurement. Add runtime libraries, ID mappings, temporary buffers, and SQLite caching. Avoid loading metadata into a large Python object graph.

Target a single-worker FastAPI backend on Render with ONNX Runtime CPU, initially one inference thread. Aim for process RAM below 400 MB and warm backend latency below 20 ms only if benchmarks support it. Separate encoder, remote retrieval, fusion, metadata, API, and network timings. Keep Qdrant credentials in environment variables; never commit credentials.

Deployment is a later phase. Fixed artifacts may be bundled in a deployment image or fetched from versioned durable storage on startup. Render free-tier runtime filesystem changes are ephemeral; do not treat that filesystem as permanent storage. Verify current hosting limits and free-tier suitability before deployment. Frontend work begins only when requested.

## Evaluation plan

Measure each channel and the fused system: Hit Rate/Recall, NDCG, MRR, candidate recall, unique channel contribution, coverage, and performance by session length/product popularity. For single-target prediction, Hit Rate@K and Recall@K are equivalent. Clearly distinguish full-catalogue evaluation from sampled-negative evaluation.

Benchmark warmed P50/P95/P99/mean latency, throughput, process/peak RAM, artifact size, and cold-start loading. Compare PyTorch CPU with ONNX Runtime and validate approximate retrieval against exact dot-product search. Measure quality before accepting memory or latency tradeoffs.

## Development order

Environment verification and acquisition -> EDA -> preprocessing/splits -> popularity -> co-visitation -> SASRec training/evaluation -> retrieval benchmarking -> RRF -> complete quality evaluation -> ONNX optimization -> resource benchmarks -> metadata -> FastAPI. Deployment and frontend follow only when requested.

## References

- [Official dataset website and access information](https://kddcup23.github.io/)
- [Official dataset repository](https://github.com/HaitaoMao/Amazon-M2-Session-Recommendation)
- [AIcrowd Task 1 starter](https://www.aicrowd.com/showcase/task-1-getting-started)
- [PyTorch installation](https://pytorch.org/get-started/locally/)
- [Qdrant Cloud limits](https://qdrant.tech/documentation/cloud/create-cluster/)
- [Render free-service limitations](https://render.com/docs/free)
