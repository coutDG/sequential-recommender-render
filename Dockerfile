FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-inference.txt .
RUN pip install --no-cache-dir -r requirements-inference.txt
COPY api/ api/
COPY artifacts/ artifacts/
RUN for name in sasrec.onnx products.db; do cat artifacts/$name.part* > artifacts/$name && rm artifacts/$name.part*; done
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
