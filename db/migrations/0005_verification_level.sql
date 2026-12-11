-- 0 unverified, 1 verified (value, label on page, period against header, currency, sign),
-- 2 tied (verified and a table total or an active formula ties); see extractor/facts.verification.
-- unverified_reasons says what a row lacks. Rows stored before this migration stay at 0.
ALTER TABLE core.metric_observations
    ADD COLUMN IF NOT EXISTS verification_level SMALLINT NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS unverified_reasons TEXT[] NOT NULL DEFAULT '{}';
