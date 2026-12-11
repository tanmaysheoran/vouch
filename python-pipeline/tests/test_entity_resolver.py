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


class _IdenticalVectorEmbedder(DeterministicMockEmbedder):
    """Every name gets the same vector (similarity 1.0), so only the guardrail can keep names apart."""

    async def embed(self, texts):
        return [self._hash_embed("same") for _ in texts]


def test_entity_guardrail_keeps_names_with_different_words_apart() -> None:
    from extractor.resolver import _passes_entity_sql_guardrail as ok

    def same(a: str, b: str) -> bool:
        return ok(normalize_name(a), "company", normalize_name(b), "company")

    assert same("Apex Infra Fund II", "Apex Infrastructure Fd. 2")
    assert same("Capital Blue Owl", "Blue Owl Capital")
    assert not same("Blue Owl Capital Inc.", "Blue Owl Capital Corporation")
    assert not same("Barclays Bank PLC", "Barclays PLC")
    assert not same("Growth Fund A", "Growth Fund B")
    assert not same("Apex Infra Fund II", "Apex Infra Fund III")
    assert not same("Meridian Holdings", "Meridian Water Holdings")


def test_consolidation_suffix_names_the_same_entity() -> None:
    assert normalize_name("3M Company and Subsidiaries") == normalize_name("3M Company")
    assert normalize_name("Wipro Limited and its subsidiaries") == normalize_name("Wipro Ltd.")
    assert normalize_name("Acme Corp. & Consolidated Subsidiaries") == normalize_name("Acme Corporation")
    assert normalize_name("Subsidiaries Holdings Inc") == "subsidiaries holdings incorporated"


async def test_similarity_alone_cannot_merge_distinct_names(db_pool, app_config) -> None:
    tag = uuid.uuid4().hex[:8]
    embedder = _IdenticalVectorEmbedder("mock-identical", app_config.embeddings.dimensions)
    names = [
        f"Blue Owl Capital Inc. {tag}",
        f"Blue Owl Capital Corporation {tag}",
        f"Barclays Bank PLC {tag}",
        f"Barclays PLC {tag}",
        f"Growth Fund A {tag}",
        f"Growth Fund B {tag}",
    ]
    async with db_pool.acquire() as conn:
        ids = [await resolve_entity(conn, embedder, n, entity_type="company") for n in names]
        assert len(set(ids)) == len(names)
        # the alias case still resolves to one entity
        a = await resolve_entity(conn, embedder, f"Apex Infra Fund II {tag}", entity_type="fund")
        b = await resolve_entity(conn, embedder, f"Apex Infrastructure Fd. 2 {tag}", entity_type="fund")
        assert a == b
        ids += [a]
        await conn.execute("DELETE FROM staging.entity_aliases WHERE canonical_id = ANY($1)", ids)
        await conn.execute("DELETE FROM core.entities WHERE entity_id = ANY($1)", ids)


async def test_non_latin_entity_names_resolve_instead_of_failing(db_pool, app_config) -> None:
    # No Latin tag here: normalize_name drops non-Latin characters, so a tag would be all that is left
    embedder = DeterministicMockEmbedder("mock", app_config.embeddings.dimensions)
    async with db_pool.acquire() as conn:
        first = await resolve_entity(conn, embedder, "トヨタ自動車株式会社", entity_type="company")
        again = await resolve_entity(conn, embedder, "トヨタ自動車株式会社", entity_type="company")
        other = await resolve_entity(conn, embedder, "Газпром", entity_type="company")
        assert first == again
        assert other != first
        await conn.execute("DELETE FROM staging.entity_aliases WHERE canonical_id = ANY($1)", [first, other])
        await conn.execute("DELETE FROM core.entities WHERE entity_id = ANY($1)", [first, other])


async def test_two_workers_resolving_one_new_name_at_once_create_one_entity(db_pool, app_config) -> None:
    import asyncio

    tag = uuid.uuid4().hex[:6]
    embedder = DeterministicMockEmbedder("mock", app_config.embeddings.dimensions)

    async def resolve(name: str):
        async with db_pool.acquire() as conn:
            return await resolve_entity(conn, embedder, name, entity_type="company")

    for _ in range(3):
        ids = await asyncio.gather(*(resolve(n) for n in (f"Zeta{tag} Holdings Ltd", f"Zeta{tag} Holdings Limited",
                                                             f"Zeta{tag} Holdings Ltd.", f"zeta{tag} holdings limited")))
        assert len(set(ids)) == 1
    async with db_pool.acquire() as conn:
        assert await conn.fetchval("SELECT count(*) FROM core.entities WHERE canonical_name ILIKE $1",
                                   f"zeta{tag}%") == 1
        assert await conn.fetchval("SELECT normalized_name FROM core.entities WHERE canonical_name ILIKE $1",
                                   f"zeta{tag}%") == f"zeta{tag} holdings limited"
