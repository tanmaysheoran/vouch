# syntax=docker/dockerfile:1

FROM python:3.12.16-slim-trixie AS runtime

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
