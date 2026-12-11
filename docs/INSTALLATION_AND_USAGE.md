# Vouch — Installation & Usage Guide

This guide covers installing, configuring, running, querying, exporting, and troubleshooting **Vouch**.

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Installation (Docker — Recommended)](#2-installation-docker--recommended)
3. [Provider Configuration Recipes](#3-provider-configuration-recipes)
4. [Embedding Dimensions & Reindexing](#4-embedding-dimensions--reindexing)
5. [Local Bare-Metal Development Setup](#5-local-bare-metal-development-setup)
6. [Usage Walkthrough](#6-usage-walkthrough)
   - [Health & Queue Status](#health--queue-status)
   - [Ingesting Documents](#ingesting-documents)
   - [Tracking Batches & Jobs](#tracking-batches--jobs)
   - [Inspecting Discovered Schema](#inspecting-discovered-schema)
   - [Querying Mapped Ledger Data](#querying-mapped-ledger-data)
   - [Exporting Data (CSV / ZIP / XLSX / PDF)](#exporting-data-csv--zip--xlsx--pdf)
   - [Formula Governance](#formula-governance)
   - [Human Review Queue](#human-review-queue)
7. [Testing & Evaluation](#7-testing--evaluation)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. Prerequisites

### Docker Deployment (Recommended)

- **Docker Engine** 24+ and **Docker Compose v2** (`docker compose version`)
- **4 GB+ free RAM** (8 GB+ recommended when running local ONNX `fastembed` or high concurrency)
- **LLM credentials** for one of: Azure AI Foundry, OpenAI, Anthropic, Gemini, **or** a local Ollama / OpenAI-compatible endpoint (or `MOCK_LLM_MODE=true` for offline smoke testing)

### Local Bare-Metal Development (Optional)

Only needed if running services outside Docker:

- **Rust** toolchain (`cargo`, `rustc` — Docker image builds with Rust `1.100.1`)
- **Python 3.12+** (Docker image uses `uv` + `python-pipeline/constraints.txt`)
- **PostgreSQL 16** with the **`pgvector`** extension installed
- **`poppler-utils`** (`pdftoppm` and `pdfimages` — used for scanned-page fallback, figure detection, and vision bundle rendering)

---

## 2. Installation (Docker — Recommended)

### Step 1: Clone the Repository

```bash
git clone https://github.com/tanmaysheoran/vouch.git
cd vouch
```

### Step 2: Create Your `.env` File

```bash
cp .env.example .env
```

> **Important: Embedding Dimension Alignment**
>
> `db/init.sql` initializes PostgreSQL vector columns at **`VECTOR(1536)`** (matching `config/models.yaml`'s default `azure_foundry` / `text-embedding-3-large`).
>
> However, `.env.example` sets `EMBEDDING_PROVIDER=local_fastembed` with `BAAI/bge-small-en-v1.5` (**`384`** dimensions).
>
> Pick **one** of these before ingesting documents:
> - **Option A (1536-dim cloud embeddings — zero SQL changes):** Set `EMBEDDING_PROVIDER=azure_foundry`, `EMBEDDING_MODEL=text-embedding-3-large`, `EMBEDDING_DIMENSIONS=1536` in `.env` and supply `AZURE_AI_API_KEY`.
> - **Option B (384-dim local CPU `fastembed`):** Keep `.env.example`'s `local_fastembed` settings, bring up Postgres, and run `alter_embedding_dim.sql` with `new_dim=384` (see [Section 4](#4-embedding-dimensions--reindexing)).

### Step 3: Build & Start the Stack

```bash
make up
# equivalent to: docker compose up --build -d
```

Services launched:

| Container | Role | Host Port |
| :--- | :--- | :--- |
| `vouch_postgres` | PostgreSQL 16 + `pgvector` (`staging.*` & `core.*`) | `5435` (`POSTGRES_PORT`) |
| `migrate` | One-shot idempotent SQL migration runner (`db/migrations/*.sql`) | — |
| `vouch_rust_ingestor` | Parallel PDF/image parser, graph builder, and embedder daemon | — |
| `vouch_api` | FastAPI REST API + Swagger UI (`/docs`) + internal embed endpoint | `8000` (`API_PORT`) |
| `vouch_python_worker` | Async extraction, deterministic verification & formula discovery worker | — |

### Step 4: Verify Health

```bash
make health
# equivalent to: curl -sf http://localhost:8000/health | python3 -m json.tool
```

Expected response:

```json
{
  "status": "ok",
  "db": "connected",
  "pgvector": true,
  "embedding_provider": "azure_foundry",
  "embedding_model": "text-embedding-3-large",
  "mock_llm_mode": false,
  "queue": {}
}
```

### Managing the Stack

```bash
make ps             # Check container statuses
make logs           # Tail logs across all services
make down           # Stop containers (preserves database & uploaded data volumes)
make clean-volumes  # Stop containers AND delete Postgres, data, and model cache volumes
```

---

## 3. Provider Configuration Recipes

Vouch routes all LLM calls through `LiteLLM` + `Instructor`, controlled by [`config/models.yaml`](../config/models.yaml). You can also point Vouch at an alternate YAML file via `VOUCH_CONFIG_PATH`.

### Recipe A: Azure AI Foundry (Default in `config/models.yaml`)

`.env`:

```dotenv
AZURE_AI_API_KEY=your-azure-api-key
EMBEDDING_PROVIDER=azure_foundry
EMBEDDING_MODEL=text-embedding-3-large
EMBEDDING_DIMENSIONS=1536
MOCK_LLM_MODE=false
```

`config/models.yaml`:

```yaml
llm:
  triage_model: openai/gpt-6.2-sol
  primary_model: openai/gpt-6.2-sol
  fallback_reasoning_model: openai/gpt-6.2-sol
  vision_model: openai/gpt-6.2-sol
  formula_inference_model: openai/gpt-6.2-sol
  api_base: https://YOUR-RESOURCE.openai.azure.com/openai/v1
  api_key_env: AZURE_AI_API_KEY

embeddings:
  provider: azure_foundry
  model: text-embedding-3-large
  dimensions: 1536
  api_base: https://YOUR-RESOURCE.openai.azure.com/openai/v1
  api_key_env: AZURE_AI_API_KEY
```

### Recipe B: OpenAI

`.env`:

```dotenv
OPENAI_API_KEY=sk-...
EMBEDDING_PROVIDER=openai_compatible
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSIONS=1536
EMBEDDING_API_BASE=https://api.openai.com/v1
EMBEDDING_API_KEY_ENV=OPENAI_API_KEY
```

`config/models.yaml`:

```yaml
llm:
  triage_model: openai/gpt-4.1-mini
  primary_model: openai/gpt-4.1
  fallback_reasoning_model: openai/o3-mini
  vision_model: openai/gpt-4.1
  formula_inference_model: openai/gpt-4.1
  api_base: null
  api_key_env: OPENAI_API_KEY
```

### Recipe C: Anthropic Claude + Local CPU Embeddings

`.env`:

```dotenv
ANTHROPIC_API_KEY=sk-ant-...
EMBEDDING_PROVIDER=local_fastembed
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
EMBEDDING_DIMENSIONS=384
```

`config/models.yaml`:

```yaml
llm:
  triage_model: anthropic/claude-haiku-4-5-20251001
  primary_model: anthropic/claude-sonnet-4-20250514
  fallback_reasoning_model: anthropic/claude-sonnet-4-20250514
  vision_model: anthropic/claude-sonnet-4-20250514
  formula_inference_model: anthropic/claude-sonnet-4-20250514
  api_base: null
  api_key_env: ANTHROPIC_API_KEY

embeddings:
  provider: local_fastembed
  model: BAAI/bge-small-en-v1.5
  dimensions: 384
```

*(Remember to alter the Postgres vector column dimension to `384` — see [Section 4](#4-embedding-dimensions--reindexing).)*

### Recipe D: 100% Local with Ollama + FastEmbed (No API Keys)

Docker services include `host.docker.internal:host-gateway`, so containers can reach Ollama running on your host at `http://host.docker.internal:11434`.

`config/models.yaml`:

```yaml
llm:
  triage_model: ollama/qwen2.5:14b
  primary_model: ollama/qwen2.5:14b
  fallback_reasoning_model: ollama/qwen2.5:32b
  vision_model: ollama/qwen2.5vl:7b
  formula_inference_model: ollama/qwen2.5:14b
  api_base: http://host.docker.internal:11434
  api_key_env: null

embeddings:
  provider: local_fastembed
  model: BAAI/bge-small-en-v1.5
  dimensions: 384
```

Or use Ollama for embeddings too (`provider: ollama`, `api_base: http://host.docker.internal:11434`, and set `dimensions` to match your Ollama embedding model).

### Recipe E: Offline Mock Mode (Zero Cost Smoke Test)

Set `MOCK_LLM_MODE=true` in `.env` (or use `make test` / `make eval`, which launch a completely isolated mock stack with no network access).

---

## 4. Embedding Dimensions & Reindexing

Whenever your embedding model's vector dimension differs from the database's current `VECTOR(N)` column definition (default `1536` in `db/init.sql`), run [`db/scripts/alter_embedding_dim.sql`](../db/scripts/alter_embedding_dim.sql) and reindex:

```bash
# Example: switch Postgres vector columns to 384 dimensions (for BAAI/bge-small-en-v1.5)
docker compose exec -T postgres \
  psql -U vouch -d vouch -v new_dim=384 \
  < db/scripts/alter_embedding_dim.sql

# Re-embed any existing nodes, entity aliases, and metric definitions
curl -X POST http://localhost:8000/api/v1/admin/reindex-embeddings | python3 -m json.tool
```

Restart `rust-ingestor`, `api`, and `python-worker` if you changed `.env` or `config/models.yaml`:

```bash
docker compose up -d
```

---

## 5. Local Bare-Metal Development Setup

To run services directly on your host against Dockerized Postgres:

1. Start Postgres only:

   ```bash
   docker compose up -d postgres
   ```

2. Install system dependency for PDF page rendering & figure detection:

   ```bash
   # Debian / Ubuntu
   sudo apt-get install -y poppler-utils
   ```

3. Set up the Python environment and run migrations:

   ```bash
   cd python-pipeline
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -c constraints.txt -e .

   export DATABASE_URL="postgresql://vouch:vouch_dev_password@localhost:5435/vouch"
   export VOUCH_CONFIG_PATH="$(pwd)/../config/models.yaml"
   export VOUCH_MIGRATIONS_DIR="$(pwd)/../db/migrations"
   export VOUCH_DATA_DIR="$(pwd)/../data"

   python -m shared.migrate
   ```

4. Run the API and Python worker (in separate terminals):

   ```bash
   uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
   python -m extractor.worker
   ```

5. Build and run the Rust ingestor (`daemon` or one-shot `ingest`):

   ```bash
   cd rust-ingestor
   export DATABASE_URL="postgres://vouch:vouch_dev_password@localhost:5435/vouch"
   export VOUCH_CONFIG_PATH="$(pwd)/../config/models.yaml"

   # Continuous daemon watching an inbox folder + polling SKIP LOCKED jobs
   cargo run --release -- daemon --watch-dir ../data/inbox --workers 4 --poll-interval-ms 1000

   # Or one-shot parallel ingest of a directory
   cargo run --release -- ingest --input-dir ../sample_pdfs --workers 4
   ```

---

## 6. Usage Walkthrough

Supported input formats: **`.pdf`**, **`.png`**, **`.jpg`**, **`.jpeg`**, **`.webp`**.

### Health & Queue Status

```bash
curl -sf http://localhost:8000/health | python3 -m json.tool
```

The `queue` map shows live document counts by status:
`pending` → `ingesting` → `parsed` → `extracting` → `mapped` (or `failed`).

### Ingesting Documents

#### Multipart File Upload (Single or Multiple)

```bash
curl -s -X POST http://localhost:8000/api/v1/ingest \
  -F "files=@report_q4.pdf" \
  -F "files=@balance_sheet.png" | python3 -m json.tool
```

Response:

```json
{
  "batch_id": "2c8b6f3d-...",
  "total_submitted": 2,
  "enqueued_count": 2,
  "skipped_count": 0,
  "doc_ids": ["9a1f...", "4e20..."]
}
```

> **Deduplication:** Files are hashed with SHA-256. Submitting an identical file again returns it in `skipped_count` without re-parsing or paying for duplicate LLM calls.

#### Directory Ingestion (JSON)

Ingest all supported files inside a directory accessible to the API container (for example, inside `/data`):

```bash
curl -s -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"directory_path": "/data/inbox"}' | python3 -m json.tool
```

#### Drop-Folder Ingestion

`vouch-ingestor daemon` also continuously watches `/data/inbox` inside the `vouch_data` volume and automatically enqueues newly added PDFs and images.

### Tracking Batches & Jobs

Poll a batch until every document reaches `mapped` (or `failed`):

```bash
curl -s http://localhost:8000/api/v1/batches/<batch_id> | python3 -m json.tool
```

Inspect a single document's structural node breakdown and extraction attempts:

```bash
curl -s http://localhost:8000/api/v1/jobs/<doc_id> | python3 -m json.tool
```

### Inspecting Discovered Schema

View all dynamically resolved canonical entities, discovered metrics, and formula definitions:

```bash
curl -s http://localhost:8000/api/v1/schema | python3 -m json.tool
```

### Querying Mapped Ledger Data

`GET /api/v1/data` supports filtering, verification gating, provenance expansion, and pagination:

| Query Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `entity_id` | UUID | — | Filter by canonical reporting entity |
| `counterparty_id` | UUID | — | Filter by counterparty entity |
| `metric_code` | string | — | Exact canonical metric code (e.g. `revenue`, `total_assets`) |
| `category` | string | — | Metric category |
| `granularity` | string | — | Period granularity (e.g. `annual`, `quarterly`, `instant`) |
| `period_start` | `YYYY-MM-DD` | — | Observations starting on or after this date |
| `period_end` | `YYYY-MM-DD` | — | Observations ending on or before this date |
| `verified_only` | bool | `false` | Restrict to math-verified observations |
| `min_verification_level` | `0 \| 1 \| 2` | `0` | `0` = all, `1` = page/header/currency/sign verified, `2` = verified + table/formula tied |
| `include_provenance` | bool | `true` | Include source filename, page, raw display string, checks, and extraction metadata |
| `page` / `page_size` | int | `1` / `50` | Pagination (`page_size` max `500`) |

Example:

```bash
curl -s "http://localhost:8000/api/v1/data?metric_code=revenue&min_verification_level=1&include_provenance=true&page=1&page_size=100" \
  | python3 -m json.tool
```

### Exporting Data (CSV / ZIP / XLSX / PDF)

`GET /api/v1/export` accepts the same filter parameters as `/api/v1/data`:

```bash
# Flat CSV
curl -s -o vouch_export.csv \
  "http://localhost:8000/api/v1/export?format=csv&min_verification_level=1"

# Frictionless Data Package ZIP (CSV + datapackage.json schema)
curl -s -o vouch_export.zip \
  "http://localhost:8000/api/v1/export?format=csv&include_schema=true"

# Multi-tab Excel workbook (observations, metrics, formulas, provenance)
curl -s -o vouch_export.xlsx \
  "http://localhost:8000/api/v1/export?format=xlsx"

# Landscape executive PDF summary (generated with pdf_oxide)
curl -s -o vouch_report.pdf \
  "http://localhost:8000/api/v1/export?format=pdf&min_verification_level=1"
```

### Formula Governance

Formulas use a safe `Decimal` AST syntax supporting `+`, `-`, `*`, `/`, unary `+`/`-`, numeric constants, canonical metric codes, and the whitelisted functions `abs`, `min`, `max`, `round`, `sum`.

```bash
# List all formulas (optional filters: ?status=active&target_metric_code=net_income&scope_type=global)
curl -s http://localhost:8000/api/v1/formulas | python3 -m json.tool

# Trigger AI formula discovery and deterministic back-testing manually
curl -s -X POST http://localhost:8000/api/v1/formulas/discover | python3 -m json.tool

# Create a custom formula (validated & back-tested immediately)
curl -s -X POST http://localhost:8000/api/v1/formulas \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Accounting Identity: Total Assets",
    "target_metric_code": "total_assets",
    "expression": "total_current_assets + total_non_current_assets",
    "scope_type": "global",
    "period_alignment": "same_period",
    "tolerance_rel": 0.005,
    "tolerance_abs": 1.0,
    "rationale": "Standard balance sheet identity"
  }' | python3 -m json.tool

# Re-run deterministic back-test on an existing formula
curl -s -X POST http://localhost:8000/api/v1/formulas/<formula_id>/backtest | python3 -m json.tool

# Override and lock a formula against automatic replacement
curl -s -X PATCH http://localhost:8000/api/v1/formulas/<formula_id>/override \
  -H "Content-Type: application/json" \
  -d '{
    "expression": "total_liabilities + total_equity",
    "status": "overridden",
    "rationale": "Locked by finance team"
  }' | python3 -m json.tool

# Deprecate a formula
curl -s -X POST http://localhost:8000/api/v1/formulas/<formula_id>/deprecate | python3 -m json.tool

# Inspect historical formula evaluations
curl -s http://localhost:8000/api/v1/formulas/<formula_id>/evaluations | python3 -m json.tool
```

### Human Review Queue

Bundles that fail math/formula validation after automatic fallback retries are quarantined in `staging.raw_extractions` without polluting `core`:

```bash
# List pending quarantined extractions
curl -s http://localhost:8000/api/v1/review | python3 -m json.tool

# Approve and promote a reviewed extraction into core.*
curl -s -X POST http://localhost:8000/api/v1/review/<extraction_id>/approve \
  -H "Content-Type: application/json" \
  -d '{"reviewer": "jane.doe"}' | python3 -m json.tool
```

---

## 7. Testing & Evaluation

All tests and evaluations run in an isolated stack (`stacks/test.yml`, project `vouch_test`) with a fresh database and internal no-internet network. They **never** modify your live `docker compose up` stack.

```bash
make rust-test      # Rust unit tests inside isolated build image
make python-test    # Python unit, formula, migration, API/export & E2E tests
make test           # Run both Rust and Python suites
make eval           # Offline deterministic evaluation on synthetic fixtures (original + new)
make test-down      # Tear down leftover containers/volumes from interrupted runs
```

For full evaluation commands (`compare`, `--replay`, `ledger-diff`, `sample`, `pages`, `rescore`, and opt-in `make eval-real CONFIRM_REAL_API_SPEND=yes`), see [`eval/README.md`](../eval/README.md).

---

## 8. Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `expected 1536 dimensions, not 384` | `.env` uses 384-dim `local_fastembed` against `db/init.sql`'s `VECTOR(1536)` columns | Run `alter_embedding_dim.sql` with `-v new_dim=384` (see [Section 4](#4-embedding-dimensions--reindexing)), or switch `.env` to a 1536-dim embedding model. |
| Port `5435` or `8000` already in use | Local service bound to the default port | Change `POSTGRES_PORT` or `API_PORT` in `.env` and restart `docker compose up -d`. |
| Documents stay `pending` | `rust-ingestor` not running or cannot reach embedding provider | Check `docker compose logs rust-ingestor`. Verify `EMBEDDING_API_BASE` and API key env var. |
| Documents stay `parsed` | `python-worker` stopped or LLM API key missing/invalid | Check `docker compose logs python-worker`. Confirm `llm.api_key_env` in `config/models.yaml` matches the variable set in `.env`. |
| `pdfimages` / `pdftoppm` not found (bare-metal) | Missing Poppler binaries | Install `poppler-utils` (`apt-get install poppler-utils` or `brew install poppler`). |
| Migration checksum error on startup | An already-applied `db/migrations/NNNN_*.sql` file was edited | Revert the edited migration file and create a new numbered migration instead. |
| Leftover test stack containers | Interrupted `make test` or `make eval` | Run `make test-down`. |
