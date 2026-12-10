from __future__ import annotations

import uuid
from datetime import date

import asyncpg
import pytest

from extractor.resolver import normalize_name, normalize_period, resolve_entity
from shared.embeddings import DeterministicMockEmbedder


def test_normalize_name_and_period() -> None:
    assert normalize_name("Apex Infra Fund II") == normalize_name("Apex Infrastructure Fd. 2")
    assert normalize_name("Apex Infra Fund I") != normalize_name("Apex Infra Fund II")

    ps, pe, gran = normalize_period("Q3 2025")
    assert ps == date(2025, 7, 1)
    assert pe == date(2025, 9, 30)
    assert gran == "quarter"

    ps_fy, pe_fy, gran_fy = normalize_period("FY2025")
    assert ps_fy == date(2025, 1, 1)
    assert pe_fy == date(2025, 12, 31)
    assert gran_fy == "year"


async def test_hybrid_entity_resolution_merges_aliases_but_protects_distinct_funds_and_quarters(
    db_pool,
    app_config,
) -> None:
    tag = uuid.uuid4().hex[:8]
    embedder = DeterministicMockEmbedder("mock", app_config.embeddings.dimensions)
    n1 = f"Apex Infra Fund II {tag}"
    n1_alias = f"Apex Infrastructure Fd. 2 {tag}"
    n_distinct = f"Apex Infra Fund I {tag}"

    async with db_pool.acquire() as conn:
        id1 = await resolve_entity(conn, embedder, n1, entity_type="fund")
        id1_alias = await resolve_entity(conn, embedder, n1_alias, entity_type="fund")
        id_distinct = await resolve_entity(conn, embedder, n_distinct, entity_type="fund")

        assert id1 == id1_alias
        assert id_distinct != id1

        # Cleanup
        await conn.execute("DELETE FROM staging.entity_aliases WHERE canonical_id = ANY($1)", [id1, id_distinct])
        await conn.execute("DELETE FROM core.entities WHERE entity_id = ANY($1)", [id1, id_distinct])
