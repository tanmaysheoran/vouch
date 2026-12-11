-- A live completion may have usage but no exact rate for its deployment.
ALTER TABLE staging.raw_extractions ALTER COLUMN cost_usd DROP NOT NULL;
ALTER TABLE staging.formula_discovery_runs ALTER COLUMN cost_usd DROP NOT NULL;
