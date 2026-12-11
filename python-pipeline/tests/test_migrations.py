from __future__ import annotations

import asyncio
import json
import uuid
from datetime import date
from decimal import Decimal
from pathlib import Path

import asyncpg
import pytest

from extractor.formula_engine.backtester import BACKTEST_GRAIN_VERSION
from extractor.formula_engine.validator import validate_slice_against_active_formulas
from extractor.worker import prepare_formula_backtests, run_discovery_when_idle
from shared.migrate import apply_migrations

DB_SQL = Path("/app/db") if Path("/app/db/init.sql").exists() else Path(__file__).resolve().parents[2] / "db"


async def test_migrations_upgrade_old_schema_once_with_concurrent_runners(app_config, tmp_path) -> None:
    mig_dir = tmp_path / "migrations"
    mig_dir.mkdir()
    (mig_dir / "0001_add_col.sql").write_text(
        "ALTER TABLE staging.documents ADD COLUMN IF NOT EXISTS stage_timings JSONB NOT NULL DEFAULT '{}'::jsonb;"
    )
    (mig_dir / "0002_add_index.sql").write_text(
        "CREATE INDEX IF NOT EXISTS idx_mig_test ON staging.documents (filename);"
    )

    db_name = f"vouch_migtest_{uuid.uuid4().hex[:8]}"
    admin = await asyncpg.connect(dsn=app_config.database_url)
    await admin.execute(f"CREATE DATABASE {db_name}")
    test_dsn = app_config.database_url.rsplit("/", 1)[0] + f"/{db_name}"
    try:
        setup = await asyncpg.connect(dsn=test_dsn)
        # A database created before the migration existed
        await setup.execute(
            "CREATE SCHEMA staging; CREATE TABLE staging.documents (doc_id UUID PRIMARY KEY, filename TEXT);"
        )
        await setup.execute("INSERT INTO staging.documents VALUES ($1, 'old.pdf')", uuid.uuid4())

        c1 = await asyncpg.connect(dsn=test_dsn)
        c2 = await asyncpg.connect(dsn=test_dsn)
        applied1, applied2 = await asyncio.gather(
            apply_migrations(c1, Path(mig_dir)), apply_migrations(c2, Path(mig_dir))
        )
        assert sorted(applied1 + applied2) == ["0001_add_col.sql", "0002_add_index.sql"]
        assert not (applied1 and applied2)

        assert await setup.fetchval("SELECT stage_timings::text FROM staging.documents") == "{}"
        assert await setup.fetchval("SELECT count(*) FROM staging.schema_migrations") == 2
        assert await apply_migrations(c1, Path(mig_dir)) == []

        # An edited, already-applied migration is refused
        (mig_dir / "0001_add_col.sql").write_text("SELECT 1;")
        try:
            await apply_migrations(c1, Path(mig_dir))
            raise AssertionError("changed migration was not detected")
        except RuntimeError as exc:
            assert "changed after being applied" in str(exc)
        for c in (setup, c1, c2):
            await c.close()
    finally:
        await admin.execute(f"DROP DATABASE IF EXISTS {db_name} WITH (FORCE)")
        await admin.close()


async def test_stack_schema_has_migrations_recorded(db_pool) -> None:
    async with db_pool.acquire() as conn:
        versions = await conn.fetch("SELECT version FROM staging.schema_migrations ORDER BY version")
        assert [r["version"] for r in versions][:1] == ["0001"]
        assert [r["version"] for r in versions].count("0010") == 1
        assert await conn.fetchval(
            """SELECT data_type FROM information_schema.columns
               WHERE table_schema = 'core' AND table_name = 'metric_formulas'
                 AND column_name = 'backtest_grain_version'"""
        ) == "integer"
        assert await conn.fetchval(
            """
            SELECT data_type FROM information_schema.columns
            WHERE table_schema = 'staging' AND table_name = 'documents' AND column_name = 'stage_timings'
            """
        ) == "jsonb"
        # Every document the stack has finished carries both ingestor and worker timings
        rows = await conn.fetch(
            "SELECT filename, stage_timings FROM staging.documents WHERE status = 'mapped' AND file_path LIKE '/data/%'"
        )
        for r in rows:
            timings = json.loads(r["stage_timings"])
            assert {"rust", "python"} <= set(timings), r["filename"]
            assert timings["python"]["summary"]["status"] == "mapped"


async def test_upgrade_retests_automatic_promotions_without_discovery(app_config, tmp_path) -> None:
    db_name = f"vouch_formula_upgrade_{uuid.uuid4().hex[:8]}"
    admin = await asyncpg.connect(app_config.database_url)
    await admin.execute(f"CREATE DATABASE {db_name}")
    dsn = app_config.database_url.rsplit("/", 1)[0] + f"/{db_name}"
    conn = await asyncpg.connect(dsn)
    try:
        await conn.execute((DB_SQL / "init.sql").read_text())
        await conn.execute("ALTER TABLE core.metric_formulas DROP COLUMN backtest_grain_version")
        previous = tmp_path / "previous"
        previous.mkdir()
        for path in (DB_SQL / "migrations").glob("000*.sql"):
            (previous / path.name).write_text(path.read_text())
        await apply_migrations(conn, previous)
        migration_file = "0010_formula_backtest_grain.sql"
        migration_sql = (DB_SQL / "migrations" / migration_file).read_text()
        (previous / migration_file).write_text(migration_sql)
        await conn.execute("""
            INSERT INTO core.entities (canonical_name, entity_type) VALUES ('Upgrade Inc', 'company');
            INSERT INTO staging.documents (file_hash, filename, file_path, status)
                VALUES ('upgrade', 'upgrade.pdf', '/saved', 'mapped');
            INSERT INTO staging.raw_extractions (doc_id, model_used, raw_json)
                SELECT doc_id, 'saved', '{}' FROM staging.documents;
            INSERT INTO core.metric_definitions (canonical_code, display_name, category)
                SELECT code, code, 'test' FROM unnest(ARRAY[
                    'sales', 'same_cost', 'other_cost', 'valid_total', 'stale_total', 'protected_total'
                ]) code;
            INSERT INTO core.metric_observations (entity_id, metric_id, value_raw, value_normalized,
                currency, period_start, period_end, period_granularity, source_extraction_id,
                source_doc_id, scope, scope_name, formula_check_status, verification_level)
            SELECT e.entity_id, m.metric_id, v.amount, v.amount, 'USD', make_date(y, 1, 1),
                make_date(y, 12, 31), 'year', x.extraction_id, x.doc_id, v.scope, v.scope_name, 'passed', 2
            FROM unnest(ARRAY[2022, 2023, 2024]) y
            CROSS JOIN (VALUES ('sales', 100, 'consolidated', NULL), ('same_cost', 40, 'consolidated', NULL),
                ('other_cost', 40, 'segment', 'A'), ('valid_total', 60, 'consolidated', NULL),
                ('stale_total', 60, 'consolidated', NULL)) v(code, amount, scope, scope_name)
            JOIN core.metric_definitions m ON m.canonical_code = v.code
            CROSS JOIN core.entities e CROSS JOIN staging.raw_extractions x;
            INSERT INTO core.metric_formulas (name, target_metric_code, expression, input_metric_codes,
                status, origin, backtest_sample_count, backtest_pass_count, backtest_pass_rate, last_backtested_at)
            VALUES
                ('valid', 'valid_total', 'sales - same_cost', ARRAY['sales','same_cost'], 'active', 'ai_inferred', 8, 8, 1, now()),
                ('stale', 'stale_total', 'sales - other_cost', ARRAY['sales','other_cost'], 'active', 'ai_inferred', 8, 8, 1, now()),
                ('approved', 'protected_total', 'sales', ARRAY['sales'], 'overridden', 'ai_inferred', 8, 8, 1, now()),
                ('manual', 'protected_total', 'sales', ARRAY['sales'], 'active', 'human_defined', 8, 8, 1, now()),
                ('seed', 'protected_total', 'sales', ARRAY['sales'], 'active', 'seed_accounting', 8, 8, 1, now());
            UPDATE core.metric_formulas SET supersedes_formula_id =
                (SELECT formula_id FROM core.metric_formulas WHERE name = 'manual') WHERE name = 'valid';
            INSERT INTO core.formula_evaluations (formula_id, entity_id, period_start, period_end,
                period_granularity, target_observation_id, passed)
            SELECT f.formula_id, o.entity_id, o.period_start, o.period_end, o.period_granularity,
                o.observation_id, TRUE
            FROM core.metric_formulas f JOIN core.metric_definitions m ON m.canonical_code = f.target_metric_code
            JOIN core.metric_observations o USING (metric_id)
            WHERE f.name = 'stale';
        """)
        protected = await conn.fetch("SELECT * FROM core.metric_formulas WHERE name IN ('approved','manual','seed') ORDER BY name")
        with pytest.raises(RuntimeError, match="0010 must run before"):
            await prepare_formula_backtests(conn, app_config)
        assert await apply_migrations(conn, previous) == [migration_file]
        reset = await conn.fetch("""
            SELECT status, backtest_grain_version, backtest_sample_count, backtest_pass_count,
                backtest_pass_rate, last_backtested_at
            FROM core.metric_formulas WHERE name IN ('valid', 'stale')
        """)
        assert len(reset) == 2 and all(tuple(row.values()) == ("candidate", 0, 0, 0, 0.0, None) for row in reset)

        async def check_new_facts():
            entity = await conn.fetchval("SELECT entity_id FROM core.entities")
            report = await validate_slice_against_active_formulas(
                conn, entity, "company", "Upgrade Inc", date(2025, 1, 1), date(2025, 12, 31), "year",
                {code: Decimal(value) for code, value in (
                    ("sales", 100), ("same_cost", 40), ("other_cost", 40),
                    ("stale_total", 60), ("valid_total", 60), ("protected_total", 100),
                )},
                currency="USD", scope="consolidated",
            )
            return {ev.formula_name for ev in report.evaluations if ev.passed}

        # Even if an older writer changes status alone, the new validator still blocks stale evidence.
        await conn.execute("UPDATE core.metric_formulas SET status = 'active' WHERE name = 'stale'")
        assert await check_new_facts() == {"approved", "manual", "seed"}
        await conn.execute("UPDATE core.metric_formulas SET status = 'candidate' WHERE name = 'stale'")
        watermark = await prepare_formula_backtests(conn, app_config)
        assert await check_new_facts() == {"valid", "approved", "manual", "seed"}
        tested = {r["name"]: tuple(r.values())[1:] for r in await conn.fetch("""
            SELECT name, status, backtest_sample_count, backtest_grain_version, last_backtested_at
            FROM core.metric_formulas WHERE name IN ('valid', 'stale')
        """)}
        assert tested["valid"][:3] == ("active", 3, BACKTEST_GRAIN_VERSION)
        assert tested["stale"][:3] == ("candidate", 0, BACKTEST_GRAIN_VERSION)

        assert await apply_migrations(conn, previous) == []
        await conn.execute(migration_sql)
        assert await prepare_formula_backtests(conn, app_config) == watermark
        assert await conn.fetchval("SELECT last_backtested_at FROM core.metric_formulas WHERE name = 'stale'") == tested["stale"][3]
        assert await check_new_facts() == {"valid", "approved", "manual", "seed"}
        final_protected = await conn.fetch("""
            SELECT * FROM core.metric_formulas WHERE name IN ('approved','manual','seed') ORDER BY name
        """)
        assert [dict(r) for r in protected] == [
            {k: v for k, v in dict(r).items() if k != "backtest_grain_version"} for r in final_protected
        ]
        assert await conn.fetchval("""
            SELECT count(*) FROM core.metric_observations WHERE formula_check_status = 'passed' AND verification_level = 2
        """) == 15
        assert await conn.fetchval("SELECT count(*) FROM core.formula_evaluations WHERE passed") == 3

        # There is historical data, but the upgrade does not enqueue a paid discovery.
        async with asyncpg.create_pool(dsn, min_size=1, max_size=1) as pool:
            assert await run_discovery_when_idle(pool, app_config, None, watermark) == watermark
        assert await conn.fetchval("SELECT count(*) FROM staging.formula_discovery_runs") == 0
    finally:
        await conn.close()
        await admin.execute(f"DROP DATABASE {db_name} WITH (FORCE)")
        await admin.close()
