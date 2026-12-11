-- Where a number is printed (page, row, column, period end, value). Two readings of one cell
-- that disagree on the table title, scope, currency or period type get different fact keys but
-- the same printed key; the promoter stores the cell once and flags disagreements.
ALTER TABLE core.metric_observations
    ADD COLUMN IF NOT EXISTS printed_key TEXT;

CREATE INDEX IF NOT EXISTS idx_core_metric_obs_printed
    ON core.metric_observations (source_doc_id, printed_key);
