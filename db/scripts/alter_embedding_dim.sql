-- Migration helper when changing embedding model dimensions (e.g., 384 -> 1536).
-- Replace :new_dim (default example 1536) before running via psql -v new_dim=1536 -f alter_embedding_dim.sql

\set ON_ERROR_STOP on
\if :{?new_dim}
\else
\set new_dim 1536
\endif

DROP INDEX IF EXISTS staging.idx_staging_nodes_embedding_hnsw;
DROP INDEX IF EXISTS staging.idx_staging_entity_aliases_embedding_hnsw;
DROP INDEX IF EXISTS core.idx_core_metric_definitions_embedding_hnsw;

UPDATE staging.nodes SET embedding = NULL;
UPDATE staging.entity_aliases SET embedding = NULL;
UPDATE core.metric_definitions SET embedding = NULL;

ALTER TABLE staging.nodes ALTER COLUMN embedding TYPE vector(:new_dim);
ALTER TABLE staging.entity_aliases ALTER COLUMN embedding TYPE vector(:new_dim);
ALTER TABLE core.metric_definitions ALTER COLUMN embedding TYPE vector(:new_dim);

CREATE INDEX idx_staging_nodes_embedding_hnsw
    ON staging.nodes USING hnsw (embedding vector_cosine_ops);
CREATE INDEX idx_staging_entity_aliases_embedding_hnsw
    ON staging.entity_aliases USING hnsw (embedding vector_cosine_ops);
CREATE INDEX idx_core_metric_definitions_embedding_hnsw
    ON core.metric_definitions USING hnsw (embedding vector_cosine_ops);
