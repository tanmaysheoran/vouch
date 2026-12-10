from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from pydantic import BaseModel

from api.routes_data import router as data_router
from api.routes_export import router as export_router
from api.routes_formulas import router as formulas_router
from api.routes_ingest import router as ingest_router
from api.routes_review import router as review_router
from api.routes_schema import router as schema_router
from extractor.llm_client import ModelAgnosticLLMClient
from shared.config import load_config
from shared.db import create_db_pool, vector_to_pg_literal
from shared.embeddings import create_embedder


class EmbedRequest(BaseModel):
    texts: list[str]


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    app.state.cfg = cfg
    app.state.pool = await create_db_pool(cfg.database_url)
    app.state.embedder = create_embedder(cfg.embeddings)
    app.state.llm_client = ModelAgnosticLLMClient(
        cfg.llm, mock_mode=cfg.mock_llm_mode, vision_cfg=cfg.vision
    )
    try:
        yield
    finally:
        await app.state.pool.close()


app = FastAPI(
    title="Vouch Financial Intelligence API",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(schema_router)
app.include_router(data_router)
app.include_router(ingest_router)
app.include_router(export_router)
app.include_router(formulas_router)
app.include_router(review_router)


@app.get("/health")
async def health(request: Request) -> dict[str, Any]:
    pool = request.app.state.pool
    cfg = request.app.state.cfg
    async with pool.acquire() as conn:
        pgvector_ok = await conn.fetchval(
            "SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'vector')"
        )
        queue_rows = await conn.fetch(
            "SELECT status, COUNT(*) AS cnt FROM staging.documents GROUP BY status"
        )
    return {
        "status": "ok",
        "db": "connected",
        "pgvector": bool(pgvector_ok),
        "embedding_provider": cfg.embeddings.provider,
        "embedding_model": cfg.embeddings.model,
        "mock_llm_mode": cfg.mock_llm_mode,
        "queue": {r["status"]: r["cnt"] for r in queue_rows},
    }


@app.post("/internal/embed")
async def internal_embed(request: Request, body: EmbedRequest) -> dict[str, Any]:
    embedder = request.app.state.embedder
    vectors = await embedder.embed(body.texts)
    return {"model": embedder.model_name, "embeddings": vectors}


@app.post("/api/v1/admin/reindex-embeddings")
async def reindex_embeddings(request: Request) -> dict[str, Any]:
    pool = request.app.state.pool
    embedder = request.app.state.embedder
    updated = {"nodes": 0, "aliases": 0, "metrics": 0}

    async with pool.acquire() as conn:
        nodes = await conn.fetch(
            """
            SELECT node_id, node_type, raw_content, proxy_text
            FROM staging.nodes
            WHERE node_type IN ('table', 'prose_snippet', 'footnote')
              AND embedding_model <> $1
            """,
            embedder.model_name,
        )
        if nodes:
            texts = [
                (n["proxy_text"] if n["node_type"] == "table" else n["raw_content"]) or ""
                for n in nodes
            ]
            vecs = await embedder.embed(texts)
            for n, vec in zip(nodes, vecs):
                await conn.execute(
                    "UPDATE staging.nodes SET embedding = $2::vector, embedding_model = $3 WHERE node_id = $1",
                    n["node_id"],
                    vector_to_pg_literal(vec),
                    embedder.model_name,
                )
            updated["nodes"] = len(nodes)

        aliases = await conn.fetch(
            "SELECT alias_id, normalized_name FROM staging.entity_aliases WHERE embedding_model <> $1",
            embedder.model_name,
        )
        if aliases:
            vecs = await embedder.embed([a["normalized_name"] for a in aliases])
            for a, vec in zip(aliases, vecs):
                await conn.execute(
                    "UPDATE staging.entity_aliases SET embedding = $2::vector, embedding_model = $3 WHERE alias_id = $1",
                    a["alias_id"],
                    vector_to_pg_literal(vec),
                    embedder.model_name,
                )
            updated["aliases"] = len(aliases)

        metrics = await conn.fetch(
            "SELECT metric_id, display_name, canonical_code, category FROM core.metric_definitions WHERE embedding_model <> $1",
            embedder.model_name,
        )
        if metrics:
            vecs = await embedder.embed(
                [f"{m['display_name']} {m['canonical_code']} {m['category']}" for m in metrics]
            )
            for m, vec in zip(metrics, vecs):
                await conn.execute(
                    "UPDATE core.metric_definitions SET embedding = $2::vector, embedding_model = $3 WHERE metric_id = $1",
                    m["metric_id"],
                    vector_to_pg_literal(vec),
                    embedder.model_name,
                )
            updated["metrics"] = len(metrics)

    return {"embedding_model": embedder.model_name, "reindexed": updated}
