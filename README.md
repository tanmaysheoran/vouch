# Vouch — End-to-End Financial PDF Intelligence, Mapping & Formula Validation System

**Vouch** is a local-first, single-DB-container, model-agnostic financial PDF ingestion and intelligence platform. It processes hundreds of multi-page financial PDFs in parallel using a **Rust + `pdf_oxide` + `fastembed`** ingestion lane and an **async Python + `LiteLLM` + `Instructor` + AI Formula Inference** extraction lane backed by **PostgreSQL 16 (`pgvector`)** as both ledger and `SKIP LOCKED` job queue.

## Architecture Highlights

- **Single-Container Database (`pgvector/pgvector:pg16`):**
  - `staging.*`: Durable `FOR UPDATE SKIP LOCKED` job queue, structural document graph (`nodes` + `edges` for sections, tables, `CONTINUES_TABLE`, `REFERENCES_FOOTNOTE`, scanned pages), raw audit extractions, entity aliases, and formula discovery logs.
  - `core.*`: Domain-agnostic canonical financial ledger (`entities`, `metric_definitions`, `metric_observations`, `line_item_tables`, `line_item_rows`, `metric_formulas`, `formula_evaluations`).
- **Two-Stage Hybrid Compute:**
  - **Rust Worker (`rust-ingestor`):** Rayon parallel PDF parsing via `pdf_oxide`, zero-digit boilerplate elimination, financial-signal `±2` sentence windowing, table proxy synthesis, scanned-page PNG rendering, and local CPU ONNX embeddings (`fastembed`).
  - **Python Worker (`python-worker`):** Semaphore-bounded `asyncio` worker using `pgvector` + 1-hop graph retrieval, `LiteLLM` + `Instructor` extraction, Layer A Pydantic math tie-outs, Layer B active formula enforcement, automatic fallback/vision retries, and hybrid `pgvector` + SQL guardrail entity resolution.
- **AI Formula Discovery & Evolution:**
  - Automatically analyzes discovered metrics and observed data to infer accounting/financial formulas via a safe AST `Decimal` evaluator.
  - Deterministically back-tests candidates against historical data and auto-promotes at `>= 95%` pass rate across `>= 3` samples, versioning and superseding older formulas as new metrics are discovered while respecting human overrides.
- **Pluggable Local & Cloud Embeddings:**
  - Defaults to Azure AI Foundry `text-embedding-3-large` (1536 dimensions).
  - The `.env.example` template selects local CPU `fastembed` as an explicit override.
  - Swappable via `config/models.yaml` or env vars to `ollama`, `openai_compatible`, or `litellm`.

## Quickstart (End-to-End Docker)

1. Copy environment template and add your API key (or configure local Ollama in `config/models.yaml`):
   ```bash
   cp .env.example .env
   ```
2. Start the full stack (`postgres`, `rust-ingestor`, `api`, `python-worker`):
   ```bash
   docker compose up --build -d
   ```
   *(Postgres binds to host port `5435` by default to avoid conflicts with local 5432/5433 instances; FastAPI binds to `8000`.)*
3. Check health:
   ```bash
   curl -sf http://localhost:8000/health | python3 -m json.tool
   ```
4. Ingest PDFs:
   ```bash
   curl -X POST http://localhost:8000/api/v1/ingest -F "files=@report.pdf"
   ```
5. Query & export:
   - Schema: `GET /api/v1/schema`
   - Mapped Data: `GET /api/v1/data?verified_only=true&include_provenance=true`
   - CSV / Frictionless ZIP: `GET /api/v1/export?format=csv&include_schema=true`
   - Multi-tab Excel: `GET /api/v1/export?format=xlsx`
   - Executive PDF (via `pdf_oxide`): `GET /api/v1/export?format=pdf`
   - Formula Governance: `GET /api/v1/formulas`, `POST /api/v1/formulas/discover`, `PATCH /api/v1/formulas/{id}/override`

## Swapping Models or Embeddings

Edit `config/models.yaml`:
- **LLM:** Primary extraction, fallback reasoning, triage, vision, and formula discovery default to GPT-6.2 Sol via `openai/sol-6-2` (Azure OpenAI-compatible deployment `sol-6-2`). Override each role with `llm.primary_model`, `llm.fallback_reasoning_model`, `llm.triage_model`, `llm.vision_model`, or `llm.formula_inference_model`. Python also accepts an alternate YAML path through `VOUCH_CONFIG_PATH`.
- **Usage:** Stored LLM costs are token-rate estimates at the requested deployment's catalog rate, without cache discounts. A null `cost_usd` means an exact rate or usage was unavailable. The `sol-6-2` alias has no exact entry in the bundled catalog; canonical GPT-6.2 Sol rates can be used for budgeting, but the deployment's billing is unverified.
- **Embeddings:** Set `embeddings.provider` to `local_fastembed`, `ollama`, `openai_compatible`, or `litellm`. If switching to a model with a different vector dimension, run `db/scripts/alter_embedding_dim.sql` and trigger `POST /api/v1/admin/reindex-embeddings`.

## Running Verification Tests

Tests never touch the stack started by `docker compose up`. They run in an isolated,
mock-only stack defined in `stacks/test.yml` (compose project `vouch_test`, its own
volumes, an internal network with no internet access, no published ports, no API keys,
`MOCK_LLM_MODE=true` and the mock embedder at 1536 dimensions). The database is created
fresh for every run and removed afterwards.

```bash
# Rust unit tests (dependencies and test binary are compiled into the image; no database)
make rust-test

# Python unit, Formula Engine, API/Export & E2E pipeline tests against a fresh mock stack
make python-test

# Both
make test

# Remove anything left behind by an interrupted run
make test-down
```

## Evaluation

`make eval` scores the pipeline against synthetic fixtures with known values in the same
isolated mock stack, and records per-stage timings. A separate, explicitly opt-in target
(`make eval-real CONFIRM_REAL_API_SPEND=yes`) runs the same harness against the real LLM
and embeddings. See [eval/README.md](eval/README.md).
