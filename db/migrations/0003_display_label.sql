-- How a stored row names itself: the label printed on the page, qualified with its heading or
-- table title when the label alone ('Other', 'Total') does not identify it. The metric
-- definition's display name is a grouping name and no longer stands in for the row's label.
ALTER TABLE core.metric_observations
    ADD COLUMN IF NOT EXISTS display_label TEXT;
