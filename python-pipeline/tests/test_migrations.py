from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path

import asyncpg

from shared.migrate import apply_migrations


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
