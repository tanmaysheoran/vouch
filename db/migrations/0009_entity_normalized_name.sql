-- Entity lookup by normalized name through an index, instead of reading every entity on every
-- lookup. Rows created before this column existed keep NULL and are normalized by the resolver.
ALTER TABLE core.entities
    ADD COLUMN IF NOT EXISTS normalized_name TEXT;

CREATE INDEX IF NOT EXISTS idx_core_entities_normalized_name
    ON core.entities (normalized_name);
