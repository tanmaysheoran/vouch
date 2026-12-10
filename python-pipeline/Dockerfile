# syntax=docker/dockerfile:1

FROM python:3.12.16-slim-trixie AS deps

COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /usr/local/bin/uv

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libstdc++6 \
    libgomp1 \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml constraints.txt ./
RUN uv pip install --system --no-cache --constraint constraints.txt .

FROM deps AS runtime

COPY shared ./shared
COPY extractor ./extractor
COPY api ./api
COPY exporters ./exporters
COPY tests ./tests

RUN mkdir -p /data/inbox /data/uploads /data/rendered_pages /models/fastembed

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# The small fastembed model used by tests/test_embeddings.py, downloaded once at build time
FROM deps AS test-models

RUN python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='BAAI/bge-small-en-v1.5', cache_dir='/models/fastembed')"

# Test image: runs on the isolated test network, which has no internet access
FROM runtime AS test

COPY --from=test-models /models/fastembed /models/fastembed

ENV HF_HUB_OFFLINE=1

CMD ["pytest", "-v", "--tb=short"]
