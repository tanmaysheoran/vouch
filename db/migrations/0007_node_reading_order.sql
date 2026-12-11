-- The position in which the parser emitted a node within its document (reading order). Readers
-- order nodes by page then reading_order, never by random node id or insert time, so a parsed
-- document always yields the same bundles and prompts. Rows from before stay NULL (sorted last).
ALTER TABLE staging.nodes
    ADD COLUMN IF NOT EXISTS reading_order INT;
