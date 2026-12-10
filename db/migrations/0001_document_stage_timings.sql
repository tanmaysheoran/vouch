-- Per-document stage timings written by the Rust ingestor ("rust") and the Python worker ("python").
ALTER TABLE staging.documents
    ADD COLUMN IF NOT EXISTS stage_timings JSONB NOT NULL DEFAULT '{}'::jsonb;
