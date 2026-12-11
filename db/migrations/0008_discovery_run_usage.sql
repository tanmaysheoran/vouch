-- Formula discovery runs once when the worker is idle (no longer after every document); record its
-- token use and stage timings per run.
ALTER TABLE staging.formula_discovery_runs
    ADD COLUMN IF NOT EXISTS prompt_tokens INT NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS completion_tokens INT NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS timings JSONB NOT NULL DEFAULT '{}'::jsonb;
