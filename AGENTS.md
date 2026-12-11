# AGENTS.md — Instructions for AI Agents

This file guides AI agents both when **operating Vouch as a financial-intelligence tool** (Part 1) and when **developing or modifying the Vouch codebase** (Part 2).

---

## Part 1: Operating Vouch (API & Workflow Playbook)

Use this section when a user asks you to extract, verify, audit, or export financial data from PDFs or statement images using a running Vouch instance (default base URL: `http://localhost:8000`).

### 1.1 Preflight Check

Always check `/health` first to confirm Vouch is up, Postgres + `pgvector` are healthy, and whether `mock_llm_mode` is enabled:

```bash
curl -sf http://localhost:8000/health
```

If `mock_llm_mode` is `true`, extracted values are synthetic mock outputs — warn the user before treating them as real financial numbers.

### 1.2 Standard End-to-End Ingestion Workflow

1. **Ingest** one or more `.pdf`, `.png`, `.jpg`, `.jpeg`, or `.webp` files:
   ```bash
   curl -sf -X POST http://localhost:8000/api/v1/ingest -F "files=@/path/to/filing.pdf"
   ```
   Or submit a directory accessible inside the API container:
   ```bash
   curl -sf -X POST http://localhost:8000/api/v1/ingest \
     -H "Content-Type: application/json" \
     -d '{"directory_path": "/data/inbox"}'
   ```
   Note the returned `batch_id` and `doc_ids`. If `skipped_count > 0`, the file's SHA-256 hash was already ingested — query `/api/v1/data` directly instead of re-uploading.

2. **Wait for completion** by polling `GET /api/v1/batches/{batch_id}` (or `GET /api/v1/jobs/{doc_id}`):
   - Non-terminal statuses: `pending`, `ingesting`, `parsed`, `extracting`
   - Terminal statuses: `mapped`, `failed`
   - Do not query `/api/v1/data` as final until all documents in the batch reach a terminal status.

3. **Discover available entities and metrics** before filtering:
   ```bash
   curl -sf http://localhost:8000/api/v1/schema
   ```
   Use the returned `entity_id` UUIDs and exact `canonical_code` strings (do not guess metric codes).

4. **Query verified observations with provenance**:
   ```bash
   curl -sf "http://localhost:8000/api/v1/data?min_verification_level=1&include_provenance=true&page_size=200"
   ```
   **Trust levels (`verification_level`)**:
   - `2` (**tied**): Highest confidence — value, on-page label, column period header, currency, and sign verified *and* reconciled by a table total or active accounting formula.
   - `1` (**verified**): Value, on-page label, column period header, currency, and sign verified.
   - `0` (**unverified**): Check `unverified_reasons` before relying on or quoting the number.

   Always cite source filename, `source_page`, period bounds, currency, and `verification_level` when reporting figures to users.

5. **Check quarantined items** if expected tables/figures are missing:
   ```bash
   curl -sf http://localhost:8000/api/v1/review
   ```
   Never call `POST /api/v1/review/{extraction_id}/approve` without human confirmation or explicit instruction from the user.

6. **Export deliverables** when requested:
   - CSV: `GET /api/v1/export?format=csv&min_verification_level=1`
   - Frictionless ZIP (CSV + schema): `GET /api/v1/export?format=csv&include_schema=true`
   - Multi-tab Excel: `GET /api/v1/export?format=xlsx`
   - Executive PDF: `GET /api/v1/export?format=pdf`

### 1.3 Formula Governance Rules for Agents

- Inspect existing formulas with `GET /api/v1/formulas`.
- Trigger discovery via `POST /api/v1/formulas/discover`.
- Custom formulas (`POST /api/v1/formulas`) must:
  - Reference only existing `canonical_code` values from `core.metric_definitions`
  - Not reference `target_metric_code` in `expression`
  - Use only `+`, `-`, `*`, `/`, unary `+`/`-`, numeric constants, and whitelisted functions (`abs`, `min`, `max`, `round`, `sum`)
- Never override (`PATCH /api/v1/formulas/{id}/override`) or deprecate human-overridden formulas unless explicitly instructed by the user.

### 1.4 Quick Endpoint Summary

| Goal | Endpoint |
| :--- | :--- |
| Health & queue counts | `GET /health` |
| Ingest files / directory | `POST /api/v1/ingest` |
| Poll batch / job | `GET /api/v1/batches/{batch_id}`, `GET /api/v1/jobs/{doc_id}` |
| List entities, metrics, formulas | `GET /api/v1/schema` |
| Query ledger facts | `GET /api/v1/data` |
| Export CSV / ZIP / XLSX / PDF | `GET /api/v1/export` |
| Manage formulas | `GET/POST /api/v1/formulas`, `POST /api/v1/formulas/discover`, `POST /api/v1/formulas/{id}/backtest`, `PATCH /api/v1/formulas/{id}/override`, `POST /api/v1/formulas/{id}/deprecate`, `GET /api/v1/formulas/{id}/evaluations` |
| Inspect / approve quarantined bundles | `GET /api/v1/review`, `POST /api/v1/review/{id}/approve` |
| Re-embed after dimension/model change | `POST /api/v1/admin/reindex-embeddings` |

---

## Part 2: Developing & Modifying Vouch (Codebase Guide)

Use this section when modifying code, schemas, prompts, tests, or evaluations inside this repository.

### 2.1 Architecture Map

- **`rust-ingestor/`** (Lane 1, CPU-bound):
  - `src/main.rs` — `vouch-ingestor` CLI (`daemon` and `ingest`), `SKIP LOCKED` job claiming, Rayon parse pool
  - `src/parser.rs`, `src/table_layout.rs` — `pdf_oxide` layout parsing, pipe-table merging, `pdfimages` figure detection, `pdftoppm` scan fallback
  - `src/filter.rs`, `src/graph.rs` — zero-digit boilerplate elimination, `±2` sentence financial windowing, structural edges (`CONTAINS`, `CONTINUES_TABLE`, `REFERENCES_FOOTNOTE`)
  - `src/embeddings.rs`, `src/db.rs`, `src/config.rs` — pluggable batch embeddings and bulk `UNNEST` inserts
- **`python-pipeline/`** (Lane 2, async I/O & verification):
  - `shared/config.py`, `shared/db.py`, `shared/embeddings.py`, `shared/embedding_replay.py`, `shared/migrate.py`
  - `extractor/retrieval.py` — `pgvector` + 1-hop graph expansion into deterministic 1–2 page bundles
  - `extractor/llm_client.py`, `extractor/llm_replay.py` — `LiteLLM` + `Instructor` wrapper + deterministic cassette record/replay
  - `extractor/schemas.py` — Pydantic structured extraction schemas and Layer A rules
  - `extractor/facts.py` — **deterministic cell-level fact synthesis and verification** (`quote`, `page`, `on_page`, `table_total`, `formula`, `currency`, `verification_level`)
  - `extractor/resolver.py`, `extractor/promoter.py` — hybrid entity/metric resolution and atomic promotion to `core.*`
  - `extractor/formula_engine/` — `evaluator.py` (safe `Decimal` AST), `discovery.py` (bounded discovery), `observations.py` (grain-aware observation loading), `backtester.py`, `validator.py`
  - `extractor/worker.py` — continuous `asyncio` worker loop, fallback/vision retries, idle formula discovery
  - `api/` — FastAPI app and route modules (`routes_ingest`, `routes_schema`, `routes_data`, `routes_export`, `routes_formulas`, `routes_review`)
  - `exporters/` — `csv_exporter.py`, `xlsx_exporter.py`, `pdf_exporter.py`
- **`db/`**:
  - `init.sql` — authoritative baseline schema for fresh databases (`staging.*`, `core.*`, `VECTOR(1536)` HNSW indexes)
  - `migrations/NNNN_description.sql` — ordered, idempotent (`IF NOT EXISTS`) SQL migrations tracked by SHA-256 checksum in `staging.schema_migrations`
  - `scripts/alter_embedding_dim.sql` — helper for changing `VECTOR(N)` dimensions
- **`eval/` & `stacks/`**:
  - `stacks/test.yml`, `stacks/replay.yml`, `stacks/eval-real.yml` — isolated Compose stacks
  - `eval/harness.py`, `eval/client.py`, `eval/fixtures.py`, `eval/corpus.py` — accuracy, timing, and replay evaluation harness

### 2.2 Non-Negotiable Engineering Invariants

1. **Never touch the live stack from tests or evals.**
   Always use `make test`, `make rust-test`, `make python-test`, or `make eval` (isolated `vouch_test` stack in `stacks/test.yml`). Never point tests at `docker-compose.yml`'s `vouch_postgres`.
2. **Never edit an already-applied migration.**
   `shared/migrate.py` verifies SHA-256 checksums against `staging.schema_migrations` and refuses modified migrations. Always add a new numbered `db/migrations/NNNN_<name>.sql` file (idempotent with `IF NOT EXISTS`) **and** keep `db/init.sql` in sync for fresh installs.
3. **Keep number parsing and verification deterministic in `extractor/facts.py`.**
   Do not delegate arithmetic, sign normalization, scale multiplication, or on-page checking back to an LLM. One printed table cell maps to one deterministic fact identity.
4. **Never use `eval()` or `exec()` for formulas.**
   All formula parsing and execution must go through `SafeFormulaEvaluator` (`Decimal` AST) in `extractor/formula_engine/evaluator.py`.
5. **Respect reported grain in formula back-testing.**
   Formula observations must only be compared within compatible entity, currency, period, and scope grain (`extractor/formula_engine/observations.py`, `backtester.py`).
6. **Keep Rust and Python embedding configs & replay parity aligned.**
   Changes to embedding providers, defaults, or replay keys in `python-pipeline/shared/embeddings.py` must remain consistent with `rust-ingestor/src/embeddings.rs`.
7. **Never run paid API evals without explicit user permission.**
   `make eval-real` requires `CONFIRM_REAL_API_SPEND=yes`. Use `make test`, `make eval` (mock), or `--replay` cassettes for offline verification.
8. **Never commit secrets or local data.**
   `.env`, `claude-key.txt`, `ai-azure.txt`, `notes.txt`, `data/`, `sample_pdfs/`, and `models/` are git-ignored and must stay untracked.
9. **Watch Docker build contexts.**
   `rust-ingestor/Dockerfile` and `python-pipeline/Dockerfile` build with their own subdirectories as context — do not reference files outside those directories (e.g., `../LICENSE`) inside `Cargo.toml`, `pyproject.toml`, or either `Dockerfile`.

### 2.3 Verification Commands After Code Changes

Run the relevant checks before finishing a task:

```bash
# Rust changes
make rust-test

# Python, SQL migration, API, or exporter changes
make python-test

# Full test suite
make test

# Deterministic mock evaluation + baseline comparison
make eval
python3 eval/harness.py compare data/eval_runs/<run-id>/original eval/baselines/mock/original
python3 eval/harness.py compare data/eval_runs/<run-id>/new eval/baselines/mock/new

# Compare semantic observations and formulas across two replay runs
python3 eval/harness.py ledger-diff <run-a>/<suite> <run-b>/<suite>

# Clean up after interrupted runs
make test-down
```

See [`docs/INSTALLATION_AND_USAGE.md`](docs/INSTALLATION_AND_USAGE.md) for user setup and [`eval/README.md`](eval/README.md) for the full evaluation harness specification.
