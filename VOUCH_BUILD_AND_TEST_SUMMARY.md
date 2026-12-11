# Vouch — Build, Optimization, Verification & Live Deployment Summary

**Project Location:** `/home/tanmay-dev-server/Documents/code/personal/vouch/`  
**Live API:** `http://0.0.0.0:8000` (Swagger UI: [`http://127.0.0.1:8000/docs`](http://127.0.0.1:8000/docs))

---

## 1. Executive Summary & Current Live State

**Vouch** is a local-first, end-to-end Dockerized, 100% model-agnostic financial PDF and image intelligence platform. It ingests large multi-page financial PDFs and standalone financial statement images, constructs a structural document graph, extracts tabular and prose metrics without hallucinations, discovers and validates cross-metric mathematical formulas with AI + deterministic AST back-testing, resolves entity aliases safely across filings, and serves clean mapped data via a REST API and CSV/ZIP/XLSX/PDF exporters.

### Current Live Corpus Snapshot (Hosted on `0.0.0.0:8000`)

| Metric | Verified Live Value |
| :--- | :--- |
| **Documents Mapped** | **6 / 6** (`5` real financial reports totaling `1,135` pages + `1` synthetic PNG `acme_balance_sheet_q4_2025.png`, `1,136` pages total) |
| **Failed / Quarantined Documents** | **0** failed, **0** `needs_human_review` |
| **Structural Graph Nodes** | **11,847** nodes (`9,390` embedded with `1536`-dim Azure `text-embedding-3-large`) |
| **Verified Metric Observations** | **385 / 385** math-verified (`100%`) |
| **Discovered Canonical Metrics** | **319** metric definitions |
| **Resolved Canonical Entities** | **47** entities |
| **Structured Core Tables** | **43** `core.line_item_tables` (**476** `core.line_item_rows`) |
| **AI-Inferred Validation Formulas** | **22** formulas discovered; **1** auto-promoted `active` (`total_assets = total_current_assets + total_non_current_assets` at `3/3 = 100%`) |
| **Total Run 2 LLM Extraction Cost** | **$0.10771** across `61` extraction bundles |

---

## 2. Design Decisions & Core Constraints

### Single-Container Database & Zero-Broker Queue
- Runs a single PostgreSQL 16 + `pgvector` container (`pgvector/pgvector:pg16`) named `vouch_postgres`.
- Bound to host port **`5435`** (`0.0.0.0:5435->5432`) to avoid colliding with existing host Postgres containers on ports `5432` and `5433`.
- Uses `SELECT ... FOR UPDATE SKIP LOCKED` on `staging.documents` as a durable, crash-safe multi-worker queue—eliminating Redis, Celery, RabbitMQ, and Neo4j.
- Enforces SHA-256 `file_hash` idempotency so re-ingesting duplicate files skips already-mapped work cleanly.

### Domain-Agnostic Canonical `core` Ledger
Rather than hardcoding a narrow fund/disbursement schema, `core` models any financial filing dynamically through 7 canonical tables:
- `core.entities` — issuers, funds, companies, pension systems
- `core.metric_definitions` — dynamically discovered metric catalog with `VECTOR(1536)` HNSW embeddings
- `core.metric_observations` — normalized observations with period bounds (`period_start`, `period_end`, `period_granularity`), currency/unit scale, provenance (`source_extraction_id`, `source_page`), and strict period/entity/currency SQL guardrails
- `core.line_item_tables` & `core.line_item_rows` — multi-column tabular disclosures preserved intact
- `core.metric_formulas` & `core.formula_evaluations` — versioned AI-inferred accounting formulas and evaluation audit trail

### Two-Layer Anti-Hallucination Math Validation
1. **Layer A (`python-pipeline/extractor/schemas.py`):** Pydantic `@model_validator` rules check horizontal/vertical table tie-outs, normalize parenthetical negatives (`(2.5) -> -2.5`), and standardize numeric scales (`lakhs`, `crores`, `millions`, `billions`, etc.).
2. **Layer B (`python-pipeline/extractor/formula_engine/validator.py` + `evaluator.py`):** A safe `Decimal` AST evaluator enforces active inferred formulas against extracted numbers without `eval()`.
3. **Failure Handling:** Validation failures automatically retry the bundle using `fallback_reasoning_model` or multimodal `vision_model` with rendered page images. Repeated failures quarantine rows in `staging.raw_extractions` (`needs_human_review = true`) without polluting `core`.

### AI Formula Inference, Back-Testing & Evolution
- `discovery.py` proposes candidate accounting identities from newly discovered metrics and existing observations.
- `backtester.py` deterministically evaluates candidates using currency-aware slicing against historical `core.metric_observations`.
- Formulas achieving `>= 95%` pass rate across `>= 3` samples auto-promote to `active`; newly discovered metrics evolve formulas cleanly via `supersedes_formula_id`.
- Human edits via `PATCH /api/v1/formulas/{id}/override` lock formulas against automatic overwrite.

### 100% Model-Agnostic LLM & Dual Local/Cloud Pluggable Embeddings
- **LLMs:** All extraction, reasoning fallback, vision fallback, and formula discovery route through `litellm` + `instructor` + `pydantic`, driven purely by `config/models.yaml` (supports Azure AI Foundry, Anthropic Claude, OpenAI, Gemini, local OpenAI-compatible endpoints, and `MOCK_LLM_MODE=true`).
- **Embeddings:** Unified pluggable abstraction across Rust (`rust-ingestor/src/embeddings.rs`) and Python (`python-pipeline/shared/embeddings.py`) supporting `local_fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim CPU ONNX), `ollama`, `openai_compatible`, `azure_foundry` (`text-embedding-3-large`, 1536-dim), `litellm`, and `mock`.

---

## 3. Architecture & Verified Repository Layout

### Two-Lane Hybrid Compute Architecture

```text
  PDFs / PNGs / JPGs / WEBP
             │
             ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  Lane 1: Rust Ingestor Pool (vouch_rust_ingestor, CPU-bound)        │
  │  • SHA-256 deduplication & SKIP LOCKED claiming (tokio::JoinSet, 8) │
  │  • pdf_oxide 0.3.78 layout-aware text & pipe-table merging          │
  │  • pdfimages -list figure detection (image_figure nodes)            │
  │  • pdftoppm scan fallback for near-empty/image pages & standalone   │
  │    images (.png, .jpg, .jpeg, .webp)                                │
  │  • Zero-digit boilerplate filter + ±2 sentence financial window     │
  │  • Structural graph (REFERENCES_FOOTNOTE, CONTINUES_TABLE edges)    │
  │  • Pluggable batch embeddings (global Semaphore(10), batch_size 64) │
  │  • 500-row bulk UNNEST Postgres inserts -> status = 'parsed'        │
  └──────────────────────────────────┬──────────────────────────────────┘
                                     │
                                     ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  Single-Container PostgreSQL 16 + pgvector (vouch_postgres:5435)    │
  │  • staging (7 tables): batches, documents, nodes, edges,            │
  │    raw_extractions, entity_aliases, formula_discovery_runs          │
  │  • core (7 tables): entities, metric_definitions,                   │
  │    metric_observations, line_item_tables, line_item_rows,           │
  │    metric_formulas, formula_evaluations                             │
  │  • 3 HNSW vector indexes (VECTOR(1536) after dim migration)         │
  └──────────────────────────────────┬──────────────────────────────────┘
                                     │
                                     ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  Lane 2: Python AI Extraction & API (vouch_python_worker + vouch_api│
  │  • Continuous asyncio.Task pool (MAX_CONCURRENT_DOCS=8,             │
  │    MAX_CONCURRENT_LLM_CALLS=16, DB pool max_size=30)                │
  │  • Controlled 1–2 page window retrieval + 1-hop graph expansion     │
  │  • Smart on-demand pdftoppm JPEG page rendering for vision prompts  │
  │  • LiteLLM + Instructor structured extraction + 2-layer math checks │
  │  • Hybrid vector + SQL guardrail entity resolution + atomic promote │
  │  • AI formula discovery + deterministic back-testing (advisory lock)│
  │  • FastAPI (0.0.0.0:8000): JSON API + CSV / ZIP / 4-tab XLSX /      │
  │    Landscape pdf_oxide DocumentBuilder PDF exports                  │
  └─────────────────────────────────────────────────────────────────────┘
```

### Database Schema Summary
- **`staging` schema (7 tables):** `batches`, `documents`, `nodes` (`section | table | prose_snippet | footnote | scanned_page | image_figure`), `edges` (`CONTAINS | REFERENCES_FOOTNOTE | CONTINUES_TABLE`), `raw_extractions`, `entity_aliases`, `formula_discovery_runs`.
- **`core` schema (7 tables):** `entities`, `metric_definitions`, `metric_observations`, `line_item_tables`, `line_item_rows`, `metric_formulas`, `formula_evaluations`.
- **HNSW Indexes (3):** `idx_staging_nodes_embedding_hnsw`, `idx_staging_entity_aliases_embedding_hnsw`, `idx_core_metric_definitions_embedding_hnsw` (initially created as `VECTOR(384)`, migrated to `VECTOR(1536)` via `db/scripts/alter_embedding_dim.sql`).

### Verified Repository Tree
*(Secret files `.env`, `claude-key.txt`, and `ai-azure.txt` live locally outside container images via `.dockerignore` and are never embedded in builds or documentation.)*

```text
.
├── Makefile
├── README.md
├── config/
│   └── models.yaml
├── db/
│   ├── init.sql
│   └── scripts/
│       └── alter_embedding_dim.sql
├── docker-compose.yml
├── fetch_samples.sh
├── notes.txt
├── python-pipeline/
│   ├── Dockerfile
│   ├── pyproject.toml
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── routes_data.py
│   │   ├── routes_export.py
│   │   ├── routes_formulas.py
│   │   ├── routes_ingest.py
│   │   ├── routes_review.py
│   │   └── routes_schema.py
│   ├── exporters/
│   │   ├── __init__.py
│   │   ├── csv_exporter.py
│   │   ├── pdf_exporter.py
│   │   └── xlsx_exporter.py
│   ├── extractor/
│   │   ├── __init__.py
│   │   ├── formula_engine/
│   │   │   ├── __init__.py
│   │   │   ├── backtester.py
│   │   │   ├── discovery.py
│   │   │   ├── evaluator.py
│   │   │   └── validator.py
│   │   ├── llm_client.py
│   │   ├── promoter.py
│   │   ├── resolver.py
│   │   ├── retrieval.py
│   │   ├── schemas.py
│   │   └── worker.py
│   ├── shared/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── db.py
│   │   └── embeddings.py
│   └── tests/
│       ├── __init__.py
│       ├── conftest.py
│       ├── fixtures/
│       │   ├── __init__.py
│       │   └── generate_pdfs.py
│       ├── test_api_exports.py
│       ├── test_e2e_pipeline.py
│       ├── test_embeddings.py
│       ├── test_entity_resolver.py
│       ├── test_formula_engine.py
│       └── test_math_validation.py
├── rust-ingestor/
│   ├── Cargo.toml
│   ├── Dockerfile
│   └── src/
│       ├── config.rs
│       ├── db.rs
│       ├── embeddings.rs
│       ├── filter.rs
│       ├── graph.rs
│       ├── main.rs
│       └── parser.rs
└── sample_pdfs/
    ├── adb-financial-report-2025.pdf
    ├── calpers_acfr_2024.pdf
    ├── infosys-ar-26.pdf
    ├── mff-ar-2025-progress-report.pdf
    └── ril_integrated_ar_2025_26.pdf
```

---

## 4. Chronological Build, Testing & Optimization Journey

### Phase 1 — Greenfield Implementation & Synthetic E2E Baseline (`MOCK_LLM_MODE=true`)
- Built the complete Docker Compose stack (`vouch_postgres`, `vouch_rust_ingestor`, `vouch_python_worker`, `vouch_api`) plus automated `rust-test` and `python-test` profiles.
- Created a synthetic PDF fixture generator (`python-pipeline/tests/fixtures/generate_pdfs.py`) using `pdf_oxide` that builds 3 multi-page financial PDFs featuring unit scales (`in $ millions`), intentional parenthetical negatives `(2.5)`, scattered prose drawdowns, distant cross-page footnotes, multi-page table continuations, and fund aliases (`Apex Infra Fund II` vs `Apex Infrastructure Fd. 2`).
- Verified baseline tests offline:
  - `rust-test`: **`7 passed; 0 failed`**
  - `python-test` (all 6 test suites + E2E Docker flow): **`12 passed in 18.66s`** (`24` promoted observations, `gross_profit` & `operating_income` formulas auto-promoted, SHA-256 skip verified, all 4 export formats validated).

### Phase 2 — Real-PDF Test Run 1 (`anthropic/claude-sonnet-5-5` + Local CPU `fastembed` 384-dim)
- Tested against 5 real annual/financial reports in `sample_pdfs/` totaling **`1,135` pages** (`~50 MB`):
  - `adb-financial-report-2025.pdf` (`258` pages, `9.2 MB`)
  - `calpers_acfr_2024.pdf` (`254` pages, `20.3 MB`)
  - `infosys-ar-26.pdf` (`383` pages, `8.9 MB`)
  - `mff-ar-2025-progress-report.pdf` (`93` pages, `3.8 MB`)
  - `ril_integrated_ar_2025_26.pdf` (`147` pages, `9.7 MB`)
- **Hardening applied for Run 1:**
  - Stripped `\0` NUL bytes during PDF parsing (`parser.rs`) to prevent Postgres UTF-8 errors.
  - Bounded `retrieval.py` via `pgvector` top-K probes instead of pulling entire node sets on 300+ page reports.
  - Added Indian numbering unit scales (`lakhs`, `crores`) in `schemas.py` for Infosys and Reliance reports.
  - Enabled `litellm.drop_params = True` + `max_tokens: 16384` for `claude-sonnet-5-5` (`thinking_always_on: true`, which rejects forced `tool_choice`).
  - Added currency-aware formula slicing (`backtester.py`, `validator.py`, `discovery.py`, `worker.py`) and Postgres advisory locks (`pg_advisory_xact_lock(42001)`, `pg_advisory_lock(42002)`) to prevent deadlocks across concurrent workers.
  - Increased FastAPI `UploadFile` `max_part_size` to `100 MiB` (`routes_ingest.py`) and sanitized XLSX cell/currency values.
- **Run 1 Outcome (Batch `dceb07b7-6016-4ce2-9614-812763bff783`):**
  - `5 / 5` documents `mapped` (`0` failed, `0` quarantined), SHA-256 duplicate skip verified (`enqueued_count: 0, skipped_count: 1`).
  - Rust CPU parsing + local `fastembed` (`BAAI/bge-small-en-v1.5`) took **~11.5 minutes** (`12,866` nodes, `9,772` embedded). Python Claude Sonnet 5.5 extraction took **45s** across `49` bundles (`$0.6171` extraction + `$0.0485` formula discovery).
  - Produced **`45`** math-verified observations, **`5`** core tables (`23` rows), **`8`** entities, **`29`** metrics, and **`3`** candidate formulas (`total_assets = total_current_assets + total_non_current_assets` at `2/2 = 100%`, below the `>= 3` sample promotion threshold).
- **Real-PDF Gaps Surfaced in Run 1:**
  1. `calpers_acfr_2024.pdf` (`523` fragmented 1-row tables -> `0` observations) and `mff-ar-2025-progress-report.pdf` (`287` fragmented 1-row tables -> `0` observations) split blank-line-separated visual rows into isolated headless nodes, so Claude Sonnet 5.5 rightly refused to guess entity/period mappings.
  2. Local CPU ONNX embedding was the primary runtime bottleneck (`~11.5m`).
  3. Embedded charts/tables inside images were not flagged as extractable figures.
  4. Landscape/wide tables exported via `Pdf.from_markdown()` clipped columns 3–5 off portrait pages.

### Phase 3 — Azure AI Foundry (`openai/gpt-6-luna` + `text-embedding-3-large`), Controlled Extraction, High Parallelism & Landscape PDF Fix (Run 2)
- **Provider Migration (While Keeping Anthropic & Local Backends Pluggable):**
  - Configured Azure AI Foundry OpenAI v1 endpoint (`https://data-extraction-dev.openai.azure.com/openai/v1` with `AZURE_AI_API_KEY` env var) in `config/models.yaml`, `.env`, and `docker-compose.yml`.
  - Switched LLM extraction, reasoning, vision, and formula discovery to `openai/gpt-6-luna` (`supports_vision: true`, `max_input_tokens: 922,000`, `max_output_tokens: 128,000`) and embeddings to `azure_foundry` (`text-embedding-3-large`, `1536` dims).
  - Migrated Postgres vector columns and HNSW indexes to `VECTOR(1536)` via `db/scripts/alter_embedding_dim.sql` and extended `staging.nodes` `node_type` constraint with `'image_figure'`.
- **Controlled Parsing, Image Support & Bundling:**
  - Upgraded `rust-ingestor/src/parser.rs`: added `clean_pipe_table` to merge blank-line/spacer-separated rows back into cohesive Markdown tables, dropped empty junk tables, tightened all-caps heading detection (rejecting `CA %`, `DIN:`, etc.), integrated `pdfimages -list` to detect substantive figures (`width >= 220`, `height >= 140`, `area >= 50,000` -> `image_figure` nodes), and added standalone image ingestion (`.png`, `.jpg`, `.jpeg`, `.webp`).
  - Upgraded `python-pipeline/extractor/retrieval.py`: built controlled 1–2 page window bundles (`max_bundles_per_doc: 12`, `max_pages_per_bundle: 2`, `max_chars_per_bundle: 24000`) pulling full page headers/tables together so fragmented financial tables always retain column headers.
  - Upgraded `python-pipeline/extractor/llm_client.py`: added smart on-demand `pdftoppm -jpeg` rendering (`vision.attach_page_images: smart`, `max_images_per_bundle: 2`, `render_dpi: 130`) attached directly to `gpt-6-luna` multimodal prompts when a bundle covers scanned pages or `image_figure` nodes.
- **High-Throughput Parallelism Overhaul:**
  - Rust: replaced sequential batch loops with continuous `tokio::JoinSet` workers (`RUST_INGESTOR_WORKERS=8`), replaced 1-row SQL inserts with 500-row bulk `UNNEST` inserts, and introduced a single global `Arc<Semaphore>` (`concurrency: 10`, `batch_size: 64`) for embeddings.
  - Python & DB: continuous `asyncio.Task` worker pool (`MAX_CONCURRENT_DOCS=8`, `MAX_CONCURRENT_LLM_CALLS=16`), DB pool `max_size=30`, Postgres `max_connections=150`.
- **Landscape PDF Export Rewrite:**
  - Rewrote `python-pipeline/exporters/pdf_exporter.py` using `pdf_oxide.DocumentBuilder` on **Landscape US Letter (`792 × 612 pts`)** with fixed-width `StreamingTable` (`645 pt` usable table width), repeating table headers across page breaks, cell wrapping (`_wrap_cell`), and right-aligned numeric values.
  - Visually verified zero clipping on rendered PNG previews (`page-01.png`, `page-09.png`, `page-10.png`).
- **Mid-Run Failure Diagnosis & Resolution (`infosys-ar-26.pdf` & `ril_integrated_ar_2025_26.pdf`):**
  - Diagnosed 2 failures on initial Run 2 dispatch: 5 parallel Rust documents × 8 per-doc embedding tasks = `40` simultaneous `128 × 1536` HTTP requests to Azure AI Foundry exceeded the 90s `reqwest` total timeout mid-body, and `resp.json().await?` sat outside the retry loop (`error decoding response body`).
  - Fixed by sharing one global embedding `Arc<Semaphore>` (`concurrency: 10`), reducing `batch_size` from `128` to `64`, tuning HTTP timeouts (`150s` request timeout, `15s` connect timeout, `30s` TCP keepalive), and moving `resp.bytes().await` + `serde_json::from_slice` inside a 5-attempt exponential retry loop in `rust-ingestor/src/embeddings.rs`. Re-queued both failed documents and confirmed `6/6` clean mappings.

---

## 5. Comprehensive Catalog of Issues Found & Resolved

| # | Issue / Symptom | Component | Root Cause | Resolution |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Rust crate compile failure (`rustc 1.85` too old) | `rust-ingestor/Dockerfile` | `pdf_oxide 0.3.78` and `uuid 1.29.3` require Rust `>= 1.89` | Switched Docker builder image to `rust:1-bookworm`. |
| 2 | Rust `regex` panic on `(?<=[.!?])\s+` | `rust-ingestor/src/filter.rs` | Standard Rust `regex` crate forbids look-behind assertions | Replaced regex split with pure-Rust byte-scanning `split_sentences()`. |
| 3 | Synthetic `Pdf.from_html` malformed tables & missing breaks | `python-pipeline/tests/fixtures/generate_pdfs.py` | HTML-to-PDF collapsed `<td>` cells and ignored page breaks | Switched fixtures to `Pdf.from_markdown` + `Pdf.merge` and normalized fenced code blocks / inline `\| \|` joins in `parser.rs`. |
| 4 | `claude-sonnet-5-5` `UnsupportedParamsError` | `python-pipeline/extractor/llm_client.py` | `claude-sonnet-5-5` (`thinking_always_on: true`) rejects forced `tool_choice` | Enabled `litellm.drop_params = True`, `max_tokens: 16384`, `reasoning_effort`, and explicit tool instructions. |
| 5 | `LocalFastEmbedder` hang on first embed | `python-pipeline/shared/embeddings.py` | `embed()` called `_ensure_model()` (locking `self._lock`) while already holding `self._lock` | Moved `model = await self._ensure_model()` before `async with self._lock:`. |
| 6 | NUL byte UTF-8 errors on Postgres `TEXT` insert | `rust-ingestor/src/parser.rs` | Raw PDF text spans occasionally contained `\0` | Stripped `\0` bytes across all extracted node text fields. |
| 7 | `calpers_acfr_2024.pdf` (`523` tables) & `mff-ar-2025` (`287` tables) yielded `0` obs | `rust-ingestor/src/parser.rs`, `extractor/retrieval.py` | Blank-line spacing split rows from column headers; retrieval lacked full-page context | Added `clean_pipe_table` row merging + controlled 1–2 page window bundling (`0 -> 46` CalPERS obs; `0 -> 68` MFF obs). |
| 8 | XLSX export crash on `None` keys & XML control chars | `python-pipeline/exporters/xlsx_exporter.py` | `sorted()` hit `None` currency/metric keys; raw control chars broke `openpyxl` | Normalized keys with `str(val or "")` and stripped illegal XML control characters. |
| 9 | Portrait `Pdf.from_markdown()` clipped columns 3–5 | `python-pipeline/exporters/pdf_exporter.py` | Markdown tables rendered as un-wrapped fixed monospace text overflowing portrait width | Rewrote with `pdf_oxide.DocumentBuilder`, Landscape US Letter (`792 × 612 pts`), fixed-width `StreamingTable` (`645 pt`), cell wrapping, and repeating headers. |
| 10 | Concurrent worker deadlocks during entity/formula promotion | `python-pipeline/extractor/promoter.py`, `discovery.py` | Parallel tasks mutated shared aliases/formulas concurrently | Added Postgres advisory locks (`42001`, `42002`). |
| 11 | `infosys-ar-26.pdf` & `ril_integrated_ar_2025_26.pdf` failed on Azure embed | `rust-ingestor/src/embeddings.rs` | Per-doc semaphores spawned `~40` concurrent `128×1536` calls timing out mid-body; JSON decode outside retry loop | Shared global `Semaphore(10)`, `batch_size=64`, `150s` timeout + TCP keepalive, and full body-read/JSON-parse inside 5-attempt retry loop. |
| 12 | Slow audit query (`task-591`) on 4-way join | Audit verification SQL | Multi-table `COUNT(DISTINCT)` created Cartesian product | Replaced with fast per-table CTE aggregation (`< 1s` execution). |

*(Also noted during endpoint audit: review queue endpoint is exposed at `GET /api/v1/review`, not `/api/v1/review/queue`; Docker/host network calls ran with `BypassSandbox: true` per terminal sandbox rules.)*

---

## 6. Verification Results & Benchmarks

### Automated Test & Smoke Suites
- **Rust Unit Tests (`cargo test` via `rust-test` profile):** **`9 passed; 0 failed`** (`0.02s`) — verifies digit boilerplate filter, `±2` sentence windowing, parenthetical negative parsing, `clean_pipe_table` multi-row merging, junk table/heading filtering, footnote & table-continuation graph edges, SHA-256 determinism, and embedding vectors.
- **Python Unit Tests (`pytest` via `python-test` profile across 5 unit suites):** **`12 passed in 10.26s`** — verifies embeddings, Layer A math validation & quarantine, Layer B safe AST formula engine & evolution, entity resolver aliasing/guardrails, and CSV/ZIP/XLSX/PDF exporters.
- **Synthetic End-to-End Pipeline (`MOCK_LLM_MODE=true`):** **`12 passed in 18.66s`** — end-to-end 3-PDF ingest via `/api/v1/ingest`, SHA-256 skip check, `24` promoted observations, `gross_profit` & `operating_income` formula auto-promotion, and `/api/v1/export`.
- **Azure AI Foundry 4-Part Live Smoke Test:**
  1. **Embeddings (`text-embedding-3-large`):** `3 × 1536` vectors, financial semantic similarity `0.5336`.
  2. **Text Extraction (`openai/gpt-6-luna`):** `3` verified observations (`$0.00046`).
  3. **Vision PNG Extraction (`openai/gpt-6-luna`):** `3` verified observations from PNG (`$0.00043`).
  4. **Formula Discovery (`openai/gpt-6-luna`):** Inferred `gross_profit = revenue - cost_of_revenue` (`$0.00015`).

### Run 1 vs Run 2 Side-by-Side Comparison

| Dimension | Run 1 (Baseline) | Run 2 (Upgraded & Live) | Change / Impact |
| :--- | :--- | :--- | :--- |
| **LLM Model** | `anthropic/claude-sonnet-5-5` | `openai/gpt-6-luna` (Azure AI Foundry) | Switched to multimodal Azure deployment |
| **Embeddings** | Local CPU `fastembed` (`BAAI/bge-small-en-v1.5`, `384`-dim) | Azure `text-embedding-3-large` (`1536`-dim) | Pluggable cloud/local; much higher recall |
| **Documents Mapped** | `5 / 5` real PDFs (`1,135` pages) | `6 / 6` (`5` PDFs + `1` PNG, `1,136` pages) | Added image ingestion + `image_figure` vision |
| **Structural Nodes** | `12,866` (`9,772` embedded in `~11.5m` CPU) | `11,847` (`9,390` embedded; cleaner merged tables) | CalPERS tables `523 -> 237`; MFF tables `287 -> 125` |
| **Extraction Bundles** | `49` (`45s` LLM time) | `61` (up to `12` controlled 1–2p windows/doc + vision) | Header-intact controlled bundling |
| **Verified Observations** | `45` | **`385`** (`385 / 385` math-verified) | **8.5x** more verified observations |
| **Core Tables (Rows)** | `5` tables (`23` rows) | **`43`** tables (**`476`** rows) | CalPERS `0 -> 17` tables; MFF `0 -> 8` tables |
| **Canonical Entities** | `8` | **`47`** | **5.9x** increase |
| **Canonical Metrics** | `29` | **`319`** | **11.0x** increase |
| **Inferred Formulas** | `3` candidates (`0` active; `total_assets` at `2/2`) | **`22`** discovered (`1` **`active`** at `3/3 = 100%`) | `total_assets = total_current_assets + total_non_current_assets` auto-promoted |
| **Total Extraction LLM Cost** | `$0.6171` (+ `$0.0485` discovery) | **`$0.10771`** | **~5.7x cheaper** with **8.5x** output |
| **Failed / Quarantined** | `0` failed, `0` quarantined | **`0`** failed, **`0`** quarantined | `100%` clean promotion into `core` |

### Run 2 Per-Document Breakdown (`Batch a4fd8509-3dc9-42f4-92e7-f3a44d18b91e`)

| Document | Pages | Nodes (`tables` / `img_fig` / `scan`) | Embedded | Bundles | Verified Obs | Core Tables | LLM Cost | Rust Parse / Embed / DB Timing |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `acme_balance_sheet_q4_2025.png` | 1 | `1` (`0` / `0` / `1`) | `0` | `1` | **6** | `1` | `$0.00068` | Standalone image -> vision direct |
| `adb-financial-report-2025.pdf` | 258 | `1,778` (`21` / `43` / `0`) | `1,478` | `12` | **87** | `6` | `$0.01871` | `parse 4.6s`, `db 3.7s` |
| `calpers_acfr_2024.pdf` | 254 | `1,334` (`237` / `4` / `0`) | `685` | `12` | **46** | `17` | `$0.02597` | `parse 7.3s`, `db 1.8s` |
| `infosys-ar-26.pdf` | 383 | `3,922` (`44` / `22` / `1`) | `3,289` | `12` | **80** | `9` | `$0.01753` | `parse 7.2s`, `embed 108.6s`, `db 8.3s` |
| `mff-ar-2025-progress-report.pdf` | 93 | `406` (`125` / `3` / `0`) | `353` | `12` | **68** | `8` | `$0.02565` | `parse 2.5s`, `embed 5.1s`, `db 0.77s` (`8.35s` total) |
| `ril_integrated_ar_2025_26.pdf` | 147 | `4,406` (`10` / `19` / `1`) | `3,585` | `12` | **98** | `2` | `$0.01917` | `parse 7.1s`, `embed 59.3s`, `db 10.2s` |
| **Total** | **1,136** | **11,847** | **9,390** | **61** | **385** | **43** | **$0.10771** | All `6/6` `mapped` |

### Verified Export Outputs
Generated and verified in `/home/tanmay-dev-server/.gemini/antigravity-cli/brain/cc41d159-4458-43d1-ad5a-c76653e4d35d/scratch/exports/`:
- **`vouch_export.csv`:** Flat denormalized CSV containing all **`385`** mapped & verified observation rows with entity, period, value, scale, and provenance columns.
- **`vouch_export.zip` (`?format=csv&include_schema=true`):** Streamed ZIP archive bundling `data.csv` with Frictionless Table Schema `schema.json` (**23** typed field definitions).
- **`vouch_export.xlsx` (`112,841` bytes):** Multi-sheet workbook with 4 tabs:
  - `Schema_Dictionary` (`344 × 4`)
  - `Mapped_Data` (`386 × 18`)
  - `Period_Rollup_Summary` (`351 × 8`)
  - `Audit_Provenance` (`386 × 11`)
- **`vouch_report.pdf` (`191,358` bytes):** **10-page Landscape (`792 × 612 pts`)** executive report built with `pdf_oxide.DocumentBuilder`, verified visually via rendered `pdftoppm` PNGs (`page-01.png`, `page-09.png`, `page-10.png`) showing crisp typography, repeating table headers, wrapped text, right-aligned numbers, and zero right-edge clipping.

---

## 7. Live Hosting, API Reference & Operations

### Docker Containers at the Time of the Recorded Run

| Container | Role / Configuration | Binding / Status |
| :--- | :--- | :--- |
| `vouch_postgres` | PostgreSQL 16 + `pgvector` (`VECTOR(1536)`, `max_connections=150`) | `0.0.0.0:5435->5432` (Healthy) |
| `vouch_api` | Async FastAPI server (`MOCK_LLM_MODE=false`, `azure_foundry` + `openai/gpt-6-luna`) | `0.0.0.0:8000->8000`, `:::8000->8000` (Up) |
| `vouch_python_worker` | Continuous `asyncio.Task` extraction/mapping/formula pool (`8` docs, `16` LLM concurrency) | Running |
| `vouch_rust_ingestor` | Continuous `tokio::JoinSet` PDF/image ingestor (`8` workers, `batch_size=64`, `emb_concurrency=10`) | Running |

### Live Network URLs
- **Localhost:** `http://127.0.0.1:8000/docs` (and `http://0.0.0.0:8000/docs`)
- **LAN IP:** `http://192.168.29.68:8000/docs` (`200 OK` verified)
- **Tailscale IP:** `http://100.64.73.80:8000/docs`

### REST API Endpoint Reference

| Method & Path | Purpose |
| :--- | :--- |
| `GET /health` | Database, `pgvector`, active LLM/embedding provider, and queue health check |
| `GET /api/v1/schema` | Machine-readable JSON Schema covering canonical tables, data types, period enums, and lineage |
| `GET /api/v1/data` | Paginated, filterable query over `core.metric_observations` with optional provenance (`include_provenance`) |
| `POST /api/v1/ingest` | Upload multipart PDF/image files (up to `100 MiB`/file) or pass a directory path to enqueue jobs; returns `batch_id` |
| `GET /api/v1/batches/{batch_id}` | Batch progress summary across queued/mapped documents |
| `GET /api/v1/jobs/{doc_id}` | Single-document pipeline status, node counts, and validation summary |
| `GET /api/v1/export` | Filtered download supporting `format=csv` (`include_schema=true` -> ZIP), `format=xlsx` (4-tab), and `format=pdf` (landscape report) |
| `GET/POST/PATCH /api/v1/formulas/*` | Inspect, trigger discovery/back-testing, deprecate, or human-override AI-inferred validation formulas |
| `GET /api/v1/review` | Inspect/resolve any quarantined extraction bundles (`needs_human_review = true`) |
| `POST /internal/embed` & `POST /api/v1/admin/reindex-embeddings` | Internal embedding helper and vector re-indexing endpoint |

### Quick-Start & Verification Commands

```bash
# Start full stack (Postgres + API on 0.0.0.0:8000 + Rust & Python workers)
docker compose up -d --build

# Check health & live metrics
curl -s http://127.0.0.1:8000/health
curl -s "http://127.0.0.1:8000/api/v1/data?limit=5&include_provenance=true"

# Download exports
curl -sL "http://127.0.0.1:8000/api/v1/export?format=csv&include_schema=true" -o vouch_export.zip
curl -sL "http://127.0.0.1:8000/api/v1/export?format=xlsx" -o vouch_export.xlsx
curl -sL "http://127.0.0.1:8000/api/v1/export?format=pdf" -o vouch_report.pdf

# Run test suites
docker compose --profile test run --rm --build rust-test
MOCK_LLM_MODE=true docker compose --profile test run --rm --build python-test
```
