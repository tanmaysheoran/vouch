-- Vouch Financial Intelligence Platform
-- PostgreSQL 16 + pgvector schema (staging + core + formula engine)
--
-- This file only runs on an empty data volume. Every schema change must also be added
-- as an idempotent migration in db/migrations/ (applied by the `migrate` service), so
-- fresh and upgraded databases end up identical.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE SCHEMA IF NOT EXISTS staging;
CREATE SCHEMA IF NOT EXISTS core;

-- =============================================================================
-- STAGING SCHEMA: Job Queue, Structural Document Graph, Raw Audit & Aliases
-- =============================================================================

CREATE TABLE IF NOT EXISTS staging.batches (
    batch_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_type TEXT NOT NULL CHECK (source_type IN ('upload', 'directory', 'inbox')),
    source_ref TEXT,
    total_files INT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS staging.documents (
    doc_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    batch_id UUID REFERENCES staging.batches(batch_id) ON DELETE SET NULL,
    file_hash TEXT UNIQUE NOT NULL,
    filename TEXT NOT NULL,
    file_path TEXT NOT NULL,
    page_count INT NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (
        status IN ('pending', 'ingesting', 'parsed', 'extracting', 'mapped', 'failed')
    ),
    worker_id TEXT,
    attempt_count INT NOT NULL DEFAULT 0,
    locked_at TIMESTAMPTZ,
    error_log TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    stage_timings JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_staging_documents_status_created
    ON staging.documents (status, created_at);

CREATE INDEX IF NOT EXISTS idx_staging_documents_batch
    ON staging.documents (batch_id);

CREATE TABLE IF NOT EXISTS staging.nodes (
    node_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id UUID NOT NULL REFERENCES staging.documents(doc_id) ON DELETE CASCADE,
    page_num INT NOT NULL,
    node_type TEXT NOT NULL CHECK (
        node_type IN ('section', 'table', 'prose_snippet', 'footnote', 'scanned_page', 'image_figure')
    ),
    parent_node_id UUID REFERENCES staging.nodes(node_id) ON DELETE SET NULL,
    section_path TEXT,
    raw_content TEXT NOT NULL DEFAULT '',
    proxy_text TEXT NOT NULL DEFAULT '',
    extracted_numbers JSONB NOT NULL DEFAULT '[]'::jsonb,
    embedding VECTOR(1536),
    embedding_model TEXT NOT NULL DEFAULT 'text-embedding-3-large',
    image_path TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    reading_order INT
);

CREATE INDEX IF NOT EXISTS idx_staging_nodes_doc_page
    ON staging.nodes (doc_id, page_num);

CREATE INDEX IF NOT EXISTS idx_staging_nodes_type
    ON staging.nodes (doc_id, node_type);

CREATE INDEX IF NOT EXISTS idx_staging_nodes_embedding_hnsw
    ON staging.nodes USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS staging.edges (
    edge_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id UUID NOT NULL REFERENCES staging.documents(doc_id) ON DELETE CASCADE,
    source_node_id UUID NOT NULL REFERENCES staging.nodes(node_id) ON DELETE CASCADE,
    target_node_id UUID NOT NULL REFERENCES staging.nodes(node_id) ON DELETE CASCADE,
    edge_type TEXT NOT NULL CHECK (
        edge_type IN ('CONTAINS', 'REFERENCES_FOOTNOTE', 'CONTINUES_TABLE')
    ),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_staging_edges_doc
    ON staging.edges (doc_id);

CREATE INDEX IF NOT EXISTS idx_staging_edges_source
    ON staging.edges (source_node_id);

CREATE INDEX IF NOT EXISTS idx_staging_edges_target
    ON staging.edges (target_node_id);

CREATE TABLE IF NOT EXISTS staging.raw_extractions (
    extraction_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id UUID NOT NULL REFERENCES staging.documents(doc_id) ON DELETE CASCADE,
    node_ids UUID[] NOT NULL DEFAULT '{}',
    model_used TEXT NOT NULL,
    fallback_used BOOLEAN NOT NULL DEFAULT FALSE,
    prompt_tokens INT NOT NULL DEFAULT 0,
    completion_tokens INT NOT NULL DEFAULT 0,
    cost_usd NUMERIC(12, 6) NOT NULL DEFAULT 0,
    raw_json JSONB NOT NULL,
    math_verified BOOLEAN NOT NULL DEFAULT FALSE,
    formula_verified BOOLEAN NOT NULL DEFAULT TRUE,
    validation_errors JSONB NOT NULL DEFAULT '[]'::jsonb,
    needs_human_review BOOLEAN NOT NULL DEFAULT FALSE,
    reviewed_by TEXT,
    reviewed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    attempt TEXT NOT NULL DEFAULT 'primary'
);

CREATE INDEX IF NOT EXISTS idx_staging_raw_extractions_doc
    ON staging.raw_extractions (doc_id);

CREATE INDEX IF NOT EXISTS idx_staging_raw_extractions_review
    ON staging.raw_extractions (needs_human_review)
    WHERE needs_human_review = TRUE;

CREATE TABLE IF NOT EXISTS staging.entity_aliases (
    alias_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    entity_type TEXT NOT NULL,
    raw_name TEXT NOT NULL,
    normalized_name TEXT NOT NULL,
    canonical_id UUID NOT NULL,
    embedding VECTOR(1536),
    embedding_model TEXT NOT NULL DEFAULT 'text-embedding-3-large',
    confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    is_verified BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (entity_type, normalized_name)
);

CREATE INDEX IF NOT EXISTS idx_staging_entity_aliases_embedding_hnsw
    ON staging.entity_aliases USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS staging.rejected_facts (
    rejected_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id UUID NOT NULL REFERENCES staging.documents(doc_id) ON DELETE CASCADE,
    extraction_id UUID REFERENCES staging.raw_extractions(extraction_id) ON DELETE CASCADE,
    fact JSONB NOT NULL,
    reasons TEXT[] NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_staging_rejected_facts_doc
    ON staging.rejected_facts (doc_id);

CREATE TABLE IF NOT EXISTS staging.formula_discovery_runs (
    run_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    trigger_reason TEXT NOT NULL,
    new_metrics_detected TEXT[] NOT NULL DEFAULT '{}',
    candidates_proposed INT NOT NULL DEFAULT 0,
    formulas_promoted INT NOT NULL DEFAULT 0,
    formulas_superseded INT NOT NULL DEFAULT 0,
    model_used TEXT,
    cost_usd NUMERIC(12, 6) NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'completed',
    error_log TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    prompt_tokens INT NOT NULL DEFAULT 0,
    completion_tokens INT NOT NULL DEFAULT 0,
    timings JSONB NOT NULL DEFAULT '{}'::jsonb
);

-- =============================================================================
-- CORE SCHEMA: Domain-Agnostic Financial Ledger & AI Formula Engine
-- =============================================================================

CREATE TABLE IF NOT EXISTS core.entities (
    entity_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    canonical_name TEXT UNIQUE NOT NULL,
    entity_type TEXT NOT NULL DEFAULT 'unknown',
    parent_entity_id UUID REFERENCES core.entities(entity_id) ON DELETE SET NULL,
    default_currency TEXT,
    identifiers JSONB NOT NULL DEFAULT '{}'::jsonb,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    normalized_name TEXT
);

CREATE INDEX IF NOT EXISTS idx_core_entities_normalized_name
    ON core.entities (normalized_name);

CREATE TABLE IF NOT EXISTS core.metric_definitions (
    metric_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    canonical_code TEXT UNIQUE NOT NULL,
    display_name TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'custom',
    value_type TEXT NOT NULL DEFAULT 'currency',
    expected_sign TEXT NOT NULL DEFAULT 'either',
    aggregation_method TEXT NOT NULL DEFAULT 'sum',
    description TEXT NOT NULL DEFAULT '',
    aliases TEXT[] NOT NULL DEFAULT '{}',
    embedding VECTOR(1536),
    embedding_model TEXT NOT NULL DEFAULT 'text-embedding-3-large',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_core_metric_definitions_embedding_hnsw
    ON core.metric_definitions USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS core.metric_observations (
    observation_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    entity_id UUID NOT NULL REFERENCES core.entities(entity_id) ON DELETE CASCADE,
    counterparty_entity_id UUID REFERENCES core.entities(entity_id) ON DELETE SET NULL,
    metric_id UUID NOT NULL REFERENCES core.metric_definitions(metric_id) ON DELETE RESTRICT,
    value_raw NUMERIC NOT NULL,
    unit_scale TEXT NOT NULL DEFAULT 'units',
    scale_multiplier NUMERIC NOT NULL DEFAULT 1,
    value_normalized NUMERIC NOT NULL,
    currency TEXT,
    period_start DATE NOT NULL,
    period_end DATE NOT NULL,
    period_granularity TEXT NOT NULL CHECK (
        period_granularity IN (
            'point_in_time', 'day', 'month', 'quarter', 'half_year', 'year', 'inception_to_date'
        )
    ),
    period_label_raw TEXT,
    statement_section TEXT,
    line_item_context JSONB NOT NULL DEFAULT '{}'::jsonb,
    source_extraction_id UUID NOT NULL REFERENCES staging.raw_extractions(extraction_id) ON DELETE CASCADE,
    source_doc_id UUID NOT NULL REFERENCES staging.documents(doc_id) ON DELETE CASCADE,
    source_page INT NOT NULL DEFAULT 1,
    math_verified BOOLEAN NOT NULL DEFAULT FALSE,
    formula_check_status TEXT NOT NULL DEFAULT 'unchecked' CHECK (
        formula_check_status IN ('unchecked', 'passed', 'failed', 'overridden', 'not_applicable')
    ),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    fact_key TEXT NOT NULL DEFAULT ('adhoc:' || gen_random_uuid()::text),
    line_label TEXT,
    dimensions JSONB NOT NULL DEFAULT '{}'::jsonb,
    scope TEXT,
    value_type TEXT,
    origin TEXT NOT NULL DEFAULT 'legacy',
    checks JSONB NOT NULL DEFAULT '{}'::jsonb,
    needs_review BOOLEAN NOT NULL DEFAULT FALSE,
    review_reasons TEXT[] NOT NULL DEFAULT '{}',
    display_label TEXT,
    printed_key TEXT,
    verification_level SMALLINT NOT NULL DEFAULT 0,
    unverified_reasons TEXT[] NOT NULL DEFAULT '{}',
    scope_name TEXT,
    unit TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_core_metric_obs_fact_value
    ON core.metric_observations (fact_key, value_normalized);

CREATE INDEX IF NOT EXISTS idx_core_metric_obs_doc
    ON core.metric_observations (source_doc_id);

CREATE INDEX IF NOT EXISTS idx_core_metric_obs_printed
    ON core.metric_observations (source_doc_id, printed_key);

CREATE INDEX IF NOT EXISTS idx_core_metric_obs_entity_period
    ON core.metric_observations (entity_id, period_start, period_end, period_granularity);

CREATE INDEX IF NOT EXISTS idx_core_metric_obs_metric
    ON core.metric_observations (metric_id);

CREATE TABLE IF NOT EXISTS core.line_item_tables (
    table_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    entity_id UUID NOT NULL REFERENCES core.entities(entity_id) ON DELETE CASCADE,
    table_title TEXT NOT NULL,
    statement_section TEXT,
    currency TEXT,
    unit_scale TEXT NOT NULL DEFAULT 'units',
    scale_multiplier NUMERIC NOT NULL DEFAULT 1,
    period_start DATE,
    period_end DATE,
    period_granularity TEXT,
    column_headers JSONB NOT NULL DEFAULT '[]'::jsonb,
    reported_totals JSONB NOT NULL DEFAULT '{}'::jsonb,
    source_extraction_id UUID NOT NULL REFERENCES staging.raw_extractions(extraction_id) ON DELETE CASCADE,
    source_doc_id UUID NOT NULL REFERENCES staging.documents(doc_id) ON DELETE CASCADE,
    source_page INT NOT NULL DEFAULT 1,
    math_verified BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    table_key TEXT NOT NULL DEFAULT ('adhoc:' || gen_random_uuid()::text)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_core_line_item_tables_key
    ON core.line_item_tables (table_key);

CREATE TABLE IF NOT EXISTS core.line_item_rows (
    row_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    table_id UUID NOT NULL REFERENCES core.line_item_tables(table_id) ON DELETE CASCADE,
    row_index INT NOT NULL,
    line_label TEXT NOT NULL,
    metric_id UUID REFERENCES core.metric_definitions(metric_id) ON DELETE SET NULL,
    counterparty_entity_id UUID REFERENCES core.entities(entity_id) ON DELETE SET NULL,
    is_total_row BOOLEAN NOT NULL DEFAULT FALSE,
    values_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    row_total NUMERIC,
    footnote_refs TEXT[] NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS core.metric_formulas (
    formula_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL,
    target_metric_code TEXT NOT NULL REFERENCES core.metric_definitions(canonical_code) ON DELETE CASCADE,
    expression TEXT NOT NULL,
    input_metric_codes TEXT[] NOT NULL,
    scope_type TEXT NOT NULL DEFAULT 'global' CHECK (
        scope_type IN ('global', 'entity_type', 'entity')
    ),
    scope_value TEXT,
    period_alignment TEXT NOT NULL DEFAULT 'same_period' CHECK (
        period_alignment IN ('same_period', 'prior_period_delta', 'ytd_sum_of_quarters')
    ),
    tolerance_rel DOUBLE PRECISION NOT NULL DEFAULT 0.005,
    tolerance_abs DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    status TEXT NOT NULL DEFAULT 'candidate' CHECK (
        status IN ('candidate', 'active', 'overridden', 'deprecated', 'rejected')
    ),
    origin TEXT NOT NULL DEFAULT 'ai_inferred' CHECK (
        origin IN ('ai_inferred', 'human_defined', 'seed_accounting')
    ),
    version INT NOT NULL DEFAULT 1,
    supersedes_formula_id UUID REFERENCES core.metric_formulas(formula_id) ON DELETE SET NULL,
    rationale TEXT NOT NULL DEFAULT '',
    backtest_sample_count INT NOT NULL DEFAULT 0,
    backtest_pass_count INT NOT NULL DEFAULT 0,
    backtest_pass_rate DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    last_backtested_at TIMESTAMPTZ,
    backtest_grain_version INT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_core_metric_formulas_status_target
    ON core.metric_formulas (status, target_metric_code);

CREATE TABLE IF NOT EXISTS core.formula_evaluations (
    evaluation_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    formula_id UUID NOT NULL REFERENCES core.metric_formulas(formula_id) ON DELETE CASCADE,
    entity_id UUID NOT NULL REFERENCES core.entities(entity_id) ON DELETE CASCADE,
    period_start DATE NOT NULL,
    period_end DATE NOT NULL,
    period_granularity TEXT NOT NULL,
    target_observation_id UUID REFERENCES core.metric_observations(observation_id) ON DELETE SET NULL,
    expected_value NUMERIC,
    actual_value NUMERIC,
    abs_diff NUMERIC,
    rel_diff DOUBLE PRECISION,
    passed BOOLEAN NOT NULL,
    input_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
    triggered_retry BOOLEAN NOT NULL DEFAULT FALSE,
    evaluated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_core_formula_evals_formula
    ON core.formula_evaluations (formula_id, evaluated_at DESC);
