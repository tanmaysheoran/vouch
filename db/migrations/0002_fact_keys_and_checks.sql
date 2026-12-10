-- Facts are identified by fact_key (document, entity, counterparty, row label, breakdown,
-- scope, period, currency, value type; computed by the worker) instead of the old unique key
-- on (entity, counterparty, metric, period, currency, statement_section), under which several
-- figures could overwrite each other. A fact seen twice with the same value is one row; the
-- same fact_key with a different value is a second row and both are marked for review.
-- Rows that existed before keep a unique legacy key, so the new index cannot fail on them.

ALTER TABLE core.metric_observations
    ADD COLUMN IF NOT EXISTS fact_key TEXT,
    ADD COLUMN IF NOT EXISTS line_label TEXT,
    ADD COLUMN IF NOT EXISTS dimensions JSONB NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS scope TEXT,
    ADD COLUMN IF NOT EXISTS value_type TEXT,
    ADD COLUMN IF NOT EXISTS origin TEXT NOT NULL DEFAULT 'legacy',
    ADD COLUMN IF NOT EXISTS checks JSONB NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS needs_review BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS review_reasons TEXT[] NOT NULL DEFAULT '{}';

UPDATE core.metric_observations SET fact_key = 'legacy:' || observation_id::text WHERE fact_key IS NULL;

ALTER TABLE core.metric_observations
    ALTER COLUMN fact_key SET DEFAULT ('adhoc:' || gen_random_uuid()::text),
    ALTER COLUMN fact_key SET NOT NULL;

DROP INDEX IF EXISTS core.idx_core_metric_obs_unique;

CREATE UNIQUE INDEX IF NOT EXISTS idx_core_metric_obs_fact_value
    ON core.metric_observations (fact_key, value_normalized);

CREATE INDEX IF NOT EXISTS idx_core_metric_obs_doc
    ON core.metric_observations (source_doc_id);

-- Tables were inserted again on every retry; table_key makes the insert idempotent.
ALTER TABLE core.line_item_tables
    ADD COLUMN IF NOT EXISTS table_key TEXT;

UPDATE core.line_item_tables SET table_key = 'legacy:' || table_id::text WHERE table_key IS NULL;

ALTER TABLE core.line_item_tables
    ALTER COLUMN table_key SET DEFAULT ('adhoc:' || gen_random_uuid()::text),
    ALTER COLUMN table_key SET NOT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS idx_core_line_item_tables_key
    ON core.line_item_tables (table_key);

-- One extraction row per model call; 'attempt' says which (primary, fallback, vision).
ALTER TABLE staging.raw_extractions
    ADD COLUMN IF NOT EXISTS attempt TEXT NOT NULL DEFAULT 'primary';

-- Facts that failed a deterministic check after the retry: kept for review, never in core.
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
