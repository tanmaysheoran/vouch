-- NULL is untested; 0 queues a pre-upgrade automatic promotion for a local re-test.
-- Version 1 is written only by the compatible-grain backtester.
ALTER TABLE core.metric_formulas
    ADD COLUMN IF NOT EXISTS backtest_grain_version INT;

UPDATE core.metric_formulas
SET status = 'candidate',
    backtest_grain_version = 0,
    backtest_sample_count = 0,
    backtest_pass_count = 0,
    backtest_pass_rate = 0,
    last_backtested_at = NULL,
    updated_at = now()
WHERE status = 'active'
  AND origin = 'ai_inferred'
  AND COALESCE(backtest_grain_version, 0) < 1;
