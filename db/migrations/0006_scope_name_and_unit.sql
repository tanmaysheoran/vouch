-- Whose figure a row is and in what unit. scope is always filled (consolidated, standalone,
-- segment, subsidiary, fund, project, other_entity, external, unknown); scope_name names the
-- segment, subsidiary, fund, project or other organisation; unit is the unit of a quantity or
-- count (tonnes, barrels, subscribers, bps) or the denominator of a price per unit.
ALTER TABLE core.metric_observations
    ADD COLUMN IF NOT EXISTS scope_name TEXT,
    ADD COLUMN IF NOT EXISTS unit TEXT;
