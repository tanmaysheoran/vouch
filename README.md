<div align="center">

# Vouch

**Local-first, model-agnostic financial PDF intelligence, deterministic verification & formula validation engine.**

[![Release](https://img.shields.io/badge/release-v0.1-0f172a?style=flat-square)](https://github.com/tanmaysheoran/vouch/releases/tag/v0.1)
[![License: AGPL v3](https://img.shields.io/badge/license-AGPL--3.0-2563eb?style=flat-square)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-ingestor-ea580c?style=flat-square)](rust-ingestor/Cargo.toml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-16a34a?style=flat-square)](python-pipeline/pyproject.toml)
[![PostgreSQL 16 + pgvector](https://img.shields.io/badge/postgres-16%20%2B%20pgvector-336791?style=flat-square)](db/init.sql)

[Quickstart](#quickstart) · [Install & Usage Guide](docs/INSTALLATION_AND_USAGE.md) · [For AI Agents](AGENTS.md) · [Architecture](#architecture) · [API](#api-reference) · [Testing & Eval](#testing--evaluation) · [License](#license)

</div>

---

**Vouch** turns multi-page financial PDFs and statement images (`.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`) into a structured, provenance-backed financial ledger without external message brokers or model lock-in.

A **Rust** ingestion lane parses layouts, builds a structural document graph, filters boilerplate, and computes embeddings in parallel; an async **Python** lane retrieves targeted page bundles, runs structured extraction through `LiteLLM` + `Instructor`, checks every cell deterministically against the source page, and continuously discovers, back-tests, and enforces accounting identities—all backed by a single **PostgreSQL 16 (`pgvector`)** container acting as both durable `SKIP LOCKED` queue and canonical ledger.

---

## Highlights

- **Single-Container Postgres Backbone** — No Redis, Celery, RabbitMQ, or Neo4j. One `pgvector/pgvector:pg16` instance hosts both the `staging.*` job queue & document graph (`FOR UPDATE SKIP LOCKED`) and the `core.*` canonical ledger with HNSW vector indexes and SHA-256 file deduplication.
- **Two-Lane Hybrid Compute** — CPU-bound parsing, table-layout reconstruction, figure/scan detection, and batch embedding run in Rust (`pdf_oxide`, `rayon`, `fastembed`, `sqlx`). I/O-bound semantic retrieval, structured LLM/vision extraction, entity resolution, and formula discovery run in async Python (`FastAPI`, `asyncpg`, `LiteLLM`, `Instructor`).
- **Deterministic Fact Verification** — Table cells are converted into ledger facts in code rather than trusting free-form model arithmetic. Every row records explicit page, header, scale, currency, sign, table-total, and formula checks with a persisted `verification_level` (`0`, `1`, or `2`).
- **AI Formula Discovery & Safe AST Back-Testing** — Infers candidate accounting identities from discovered metrics, evaluates them deterministically with a safe `Decimal` AST evaluator (no `eval()`) in their reported grain, auto-promotes verified formulas (`>= 95%` pass rate across `>= 3` samples), versions evolutions, and respects human overrides.
- **100% Model- & Embedding-Agnostic** — Swap LLMs across Azure AI Foundry, OpenAI, Anthropic, Gemini, or local Ollama via `config/models.yaml`. Switch embeddings between `azure_foundry`, local CPU ONNX `local_fastembed`, `ollama`, `openai_compatible`, or `litellm`.
- **Audit-Grade Exports** — Query via REST or export directly to CSV, Frictionless CSV ZIP (with schema metadata), multi-tab Excel (`.xlsx`), or landscape executive PDF (via `pdf_oxide`).
- **Isolated Offline Test & Replay Suite** — Full unit, API, E2E, and accuracy evaluation stacks run against fresh databases on credential-free internal networks, with deterministic LLM + embedding cassette replay.

---

## Architecture

```mermaid
flowchart LR
    Input["Financial PDFs & Images<br/>.pdf · .png · .jpg · .webp"]

    subgraph Lane1["Lane 1 · Rust Ingestor (vouch-ingestor)"]
        Parse["pdf_oxide Layout & Table Parser<br/>+ pdfimages / pdftoppm Scan Fallback"]
        Graph["Boilerplate Filter & Structural Graph<br/>CONTAINS · CONTINUES_TABLE · REFERENCES_FOOTNOTE"]
        Embed["Pluggable Batch Embeddings<br/>fastembed · Azure · Ollama · OpenAI-compat"]
        Parse --> Graph --> Embed
    end

    subgraph DB["Single Container · PostgreSQL 16 + pgvector"]
        Staging[("staging.*<br/>SKIP LOCKED queue<br/>nodes · edges · raw_extractions<br/>entity_aliases · discovery_runs")]
        Core[("core.*<br/>entities · metric_definitions<br/>metric_observations · line_item_tables<br/>metric_formulas · formula_evaluations")]
    end

    subgraph Lane2["Lane 2 · Python Pipeline & API"]
        Retrieve["pgvector + 1-Hop Graph Retrieval<br/>1–2 Page Bundles + Smart Vision"]
        Extract["LiteLLM + Instructor Extraction<br/>Fallback Reasoning & Vision Retries"]
        Verify["Deterministic Fact Checks<br/>On-Page · Header · Scale · Table Tie-Out"]
        Formula["AI Formula Discovery<br/>& Decimal AST Back-Testing"]
        API["FastAPI (:8000)<br/>JSON · CSV/ZIP · XLSX · PDF"]
        Retrieve --> Extract --> Verify --> Formula
    end

    Input --> Lane1
    Embed --> Staging
    Staging --> Retrieve
    Verify --> Core
    Formula --> Core
    Core --> API
    Staging --> API
```

### Database Layout

| Schema | Tables | Role |
| :--- | :--- | :--- |
| **`staging`** | `batches`, `documents`, `nodes`, `edges`, `raw_extractions`, `entity_aliases`, `formula_discovery_runs` | Crash-safe `SKIP LOCKED` queue, structural document graph (`section`, `table`, `prose_snippet`, `footnote`, `scanned_page`, `image_figure`), raw audit trail, review quarantine, and alias resolution. |
| **`core`** | `entities`, `metric_definitions`, `metric_observations`, `line_item_tables`, `line_item_rows`, `metric_formulas`, `formula_evaluations` | Domain-agnostic financial ledger with normalized `Decimal` amounts, explicit periods/scopes/currencies, full source provenance, preserved multi-column tables, and versioned accounting formulas. |

---

## Verification & Anti-Hallucination

Vouch separates **reading structure** (LLM/vision) from **building and checking numbers** (deterministic Python in `extractor/facts.py` and `extractor/formula_engine/`):

1. **Cell-Level Synthesis** — Models declare scale and currency once per table and period/breakdown once per column; numeric values, parenthetical negatives, Indian/Western grouping, footnote markers, and inline scale words are parsed directly from cell text.
2. **Deterministic Per-Fact Checks** — Every candidate fact records `quote`, `page`, `on_page` (verified against the parsed page text or PDF text layer), `table_total`, `formula`, and `currency` checks.
3. **Verification Levels** — Persisted on every row in `core.metric_observations` alongside `unverified_reasons`:

| Level | Meaning |
| :---: | :--- |
| **`0`** | Unverified — missing one or more provenance, header, currency, or on-page checks. |
| **`1`** | Verified — value, label on page, period against column header, currency, and sign all checked. |
| **`2`** | Tied — verified *and* reconciled by a table total tie-out or an active accounting formula. |

4. **Automatic Retries & Quarantine** — Failed bundles retry automatically with `fallback_reasoning_model` or multimodal `vision_model` using rendered page images. Persistent failures are quarantined in `staging.raw_extractions` (`needs_human_review = true`) for inspection and approval via `/api/v1/review` without polluting `core`.

---

## Quickstart

> For provider setup recipes (Azure, OpenAI, Anthropic, Gemini, 100% local Ollama + FastEmbed), embedding dimension alignment, bare-metal dev setup, full API walkthroughs, and troubleshooting, see the **[Installation & Usage Guide](docs/INSTALLATION_AND_USAGE.md)**.
>
> Using or modifying Vouch with an AI coding/automation agent? Point it at **[`AGENTS.md`](AGENTS.md)**.

### Prerequisites

- Docker & Docker Compose v2
- An LLM API key (Azure AI Foundry, OpenAI, Anthropic, Gemini) **or** a local Ollama / OpenAI-compatible server

### 1. Configure Environment

```bash
git clone https://github.com/tanmaysheoran/vouch.git
cd vouch
cp .env.example .env
```

Edit `.env` to add your API key (or adjust `config/models.yaml` for your preferred provider—see [Configuration](#configuration)).

### 2. Start the Stack

```bash
docker compose up --build -d
```

This builds and starts `postgres` (host port `5435` by default to avoid colliding with local `5432`/`5433`), runs idempotent SQL migrations (`migrate`), and launches `rust-ingestor`, `api` (port `8000`), and `python-worker`.

### 3. Verify Health

```bash
make health
# or: curl -sf http://localhost:8000/health | python3 -m json.tool
```

Interactive Swagger UI is available at `http://localhost:8000/docs`.

### 4. Ingest Documents

Upload one or more PDFs / financial statement images:

```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -F "files=@annual_report.pdf" \
  -F "files=@balance_sheet.png"
```

Or enqueue a mounted directory in bulk:

```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"directory_path": "/data/inbox"}'
```

### 5. Query & Export

```bash
# Inspect discovered entities, metrics, and active formulas
curl -s http://localhost:8000/api/v1/schema | python3 -m json.tool

# Query verified observations with provenance
curl -s "http://localhost:8000/api/v1/data?min_verification_level=1&include_provenance=true" \
  | python3 -m json.tool

# Export to Frictionless CSV ZIP, multi-tab Excel, or executive PDF
curl -o vouch_export.zip "http://localhost:8000/api/v1/export?format=csv&include_schema=true"
curl -o vouch_export.xlsx "http://localhost:8000/api/v1/export?format=xlsx"
curl -o vouch_report.pdf "http://localhost:8000/api/v1/export?format=pdf"
```

---

## Configuration

All model routing, embedding providers, retrieval budgets, vision rules, and formula promotion thresholds live in [`config/models.yaml`](config/models.yaml) (override path via `VOUCH_CONFIG_PATH`).

### Swapping LLMs

Assign any [LiteLLM](https://docs.litellm.ai/) model identifier per role (`triage_model`, `primary_model`, `fallback_reasoning_model`, `vision_model`, `formula_inference_model`):

```yaml
llm:
  primary_model: openai/gpt-6.2-sol          # or anthropic/claude-sonnet-4-20250514, gemini/..., ollama/...
  fallback_reasoning_model: openai/gpt-6.2-sol
  vision_model: openai/gpt-6.2-sol
  formula_inference_model: openai/gpt-6.2-sol
  api_base: https://your-endpoint/openai/v1  # optional for non-custom providers
  api_key_env: AZURE_AI_API_KEY              # e.g. OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY
```

> Stored LLM costs are token-rate estimates at the requested deployment's catalog rate (excluding cache discounts). A `null` `cost_usd` indicates an exact rate or usage figure was unavailable.

### Swapping Embeddings

Set `embeddings.provider` in `config/models.yaml` (or `EMBEDDING_PROVIDER` in `.env`) to one of:

| Provider | Typical Use |
| :--- | :--- |
| `azure_foundry` | Default in `config/models.yaml` (`text-embedding-3-large`, 1536 dims) |
| `local_fastembed` | Default in `.env.example` — zero-API CPU ONNX (`BAAI/bge-small-en-v1.5`, 384 dims) |
| `ollama` | Local Ollama embedding models |
| `openai_compatible` | Any OpenAI-compatible `/v1/embeddings` endpoint |
| `litellm` | Any LiteLLM-supported embedding provider |

If you change to a model with a different vector dimension, update the vector columns with [`db/scripts/alter_embedding_dim.sql`](db/scripts/alter_embedding_dim.sql) and trigger `POST /api/v1/admin/reindex-embeddings`.

---

## API Reference

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Database connectivity, `pgvector` status, active model config, and queue counts |
| `POST /api/v1/ingest` | Enqueue multipart PDF/image uploads or a server-side `directory_path` |
| `GET /api/v1/batches/{batch_id}` | Batch progress and document statuses |
| `GET /api/v1/jobs/{doc_id}` | Per-document pipeline status, node counts, and stage timings |
| `GET /api/v1/schema` | Discovered entities, canonical metric definitions, and formula catalog |
| `GET /api/v1/data` | Filterable, paginated ledger query (`entity_id`, `metric_code`, `period_*`, `verified_only`, `min_verification_level`, `include_provenance`) |
| `GET /api/v1/export` | Export mapped data as `format=csv` (`include_schema=true` for Frictionless ZIP), `xlsx`, or `pdf` |
| `GET /api/v1/formulas` | List discovered, active, superseded, and overridden formulas |
| `POST /api/v1/formulas` | Register a custom formula |
| `POST /api/v1/formulas/discover` | Trigger AI formula discovery and deterministic back-testing |
| `POST /api/v1/formulas/{formula_id}/backtest` | Back-test a formula against stored observations |
| `PATCH /api/v1/formulas/{formula_id}/override` | Override and lock a formula against automatic replacement |
| `POST /api/v1/formulas/{formula_id}/deprecate` | Deprecate a formula |
| `GET /api/v1/formulas/{formula_id}/evaluations` | Inspect historical formula evaluation results |
| `GET /api/v1/review` | List quarantined extractions awaiting human review |
| `POST /api/v1/review/{extraction_id}/approve` | Approve and promote a quarantined extraction into `core` |
| `POST /api/v1/admin/reindex-embeddings` | Re-embed nodes, aliases, and metrics after switching embedding models |

---

## Testing & Evaluation

Tests and evaluations **never** touch the stack started by `docker compose up`. They run in an isolated, mock-only stack ([`stacks/test.yml`](stacks/test.yml)) on an internal network with no internet access, no API keys, no published ports, and a fresh database per run.

```bash
# Run Rust unit tests
make rust-test

# Run Python unit, formula engine, migration, API/export, and E2E pipeline tests
make python-test

# Run everything
make test

# Clean up any leftover test containers/volumes
make test-down
```

### Accuracy & Replay Harness

Vouch ships with a full evaluation harness ([`eval/README.md`](eval/README.md)) supporting synthetic ground-truth fixtures, real-document stress suites, stage timing benchmarks, and zero-spend **record/replay cassettes** for both LLM calls and embeddings:

```bash
# Deterministic offline evaluation on synthetic fixtures
make eval

# Compare a run against a committed baseline
python3 eval/harness.py compare data/eval_runs/<run-id>/original eval/baselines/mock/original

# Replay a recorded real-API cassette offline (no API keys or spend)
python3 eval/harness.py run --mode mock --suites original --replay data/eval_runs/<run-id>/cassettes/original

# Diff semantic observations and formulas across two runs
python3 eval/harness.py ledger-diff <run-a>/<suite> <run-b>/<suite>

# Opt-in live API evaluation (requires explicit confirmation)
make eval-real CONFIRM_REAL_API_SPEND=yes EVAL_SUITES="original new" EVAL_ARGS="--runs 3 --record"
```

---

## Project Structure

```text
vouch/
├── config/
│   └── models.yaml                # LLM roles, embedding providers, retrieval & validation rules
├── docs/
│   └── INSTALLATION_AND_USAGE.md  # Full installation, provider recipes, usage & troubleshooting
├── db/
│   ├── init.sql                   # staging.* and core.* schemas + HNSW vector indexes
│   ├── migrations/                # Idempotent numbered SQL migrations (0001–0011)
│   └── scripts/                   # Embedding dimension migration utility
├── rust-ingestor/                 # Lane 1: Rust PDF/image parser, graph builder & embedder
│   ├── Cargo.toml
│   └── src/                       # main, parser, table_layout, filter, graph, embeddings, db
├── python-pipeline/               # Lane 2: Async extraction worker, formula engine & FastAPI
│   ├── api/                       # REST routes (ingest, schema, data, export, formulas, review)
│   ├── exporters/                 # CSV/Frictionless ZIP, XLSX, and pdf_oxide PDF exporters
│   ├── extractor/                 # Retrieval, LLM/replay client, deterministic facts, promoter,
│   │   └── formula_engine/        #   entity resolver, AST evaluator, discovery & backtester
│   ├── shared/                    # Config, asyncpg pool, pluggable embeddings, migration runner
│   └── tests/                     # Unit, formula, migration, API/export, and E2E tests
├── eval/                          # Evaluation harness, manifests, baselines & external suites
├── stacks/                        # Isolated Compose stacks (test, replay, eval-real)
├── docker-compose.yml             # Full local production/dev stack
├── Makefile                       # Common dev, test, and eval targets
├── AGENTS.md                      # Operational playbook & engineering guide for AI agents
└── LICENSE                        # GNU Affero General Public License v3.0
```

---

## License

Vouch is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [`LICENSE`](LICENSE) for the full text.

If you modify Vouch and run it as a network service, AGPL-3.0 requires making the corresponding source code of your modified version available to users interacting with it over a network.
