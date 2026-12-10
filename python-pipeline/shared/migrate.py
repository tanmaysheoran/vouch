"""Applies db/migrations/NNNN_*.sql once each, in order.

Safe to run from several containers at once: runners serialize on an advisory lock and
each migration commits together with its row in staging.schema_migrations. Migrations
must also be idempotent (IF NOT EXISTS) because db/init.sql already contains their
effect on a fresh database, so they run as no-ops there and are only recorded.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
from pathlib import Path

import asyncpg

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("vouch.migrate")

MIGRATION_LOCK_KEY = 42000
MIGRATION_FILE_RE = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")


def discover_migrations(migrations_dir: Path) -> list[tuple[str, str, str]]:
    found: list[tuple[str, str, str]] = []
    for path in sorted(migrations_dir.glob("*.sql")):
        m = MIGRATION_FILE_RE.match(path.name)
        if not m:
            raise ValueError(f"Unexpected migration file name: {path.name}")
        found.append((m.group(1), path.name, path.read_text(encoding="utf-8")))
    versions = [v for v, _, _ in found]
    if len(versions) != len(set(versions)):
        raise ValueError(f"Duplicate migration versions in {migrations_dir}")
    return found


async def apply_migrations(conn: asyncpg.Connection, migrations_dir: Path) -> list[str]:
    migrations = discover_migrations(migrations_dir)
    applied_now: list[str] = []
    await conn.execute("SELECT pg_advisory_lock($1)", MIGRATION_LOCK_KEY)
    try:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS staging.schema_migrations (
                version TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                checksum TEXT NOT NULL,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        rows = await conn.fetch("SELECT version, filename, checksum FROM staging.schema_migrations")
        recorded = {r["version"]: r for r in rows}
        for version, filename, sql in migrations:
            checksum = hashlib.sha256(sql.encode("utf-8")).hexdigest()
            if version in recorded:
                if recorded[version]["checksum"] != checksum:
                    raise RuntimeError(
                        f"Migration {filename} was changed after being applied "
                        f"(recorded as {recorded[version]['filename']}); add a new migration instead"
                    )
                continue
            async with conn.transaction():
                await conn.execute(sql)
                await conn.execute(
                    "INSERT INTO staging.schema_migrations (version, filename, checksum) VALUES ($1, $2, $3)",
                    version,
                    filename,
                    checksum,
                )
            applied_now.append(filename)
            logger.info("Applied migration %s", filename)
    finally:
        await conn.execute("SELECT pg_advisory_unlock($1)", MIGRATION_LOCK_KEY)
    return applied_now


async def main() -> None:
    db_url = os.getenv("DATABASE_URL", "postgresql://vouch:vouch_dev_password@localhost:5435/vouch")
    migrations_dir = Path(os.getenv("VOUCH_MIGRATIONS_DIR", "/app/db/migrations"))
    conn = await asyncpg.connect(dsn=db_url)
    try:
        applied = await apply_migrations(conn, migrations_dir)
    finally:
        await conn.close()
    logger.info("Schema up to date (%d applied now)", len(applied))


if __name__ == "__main__":
    asyncio.run(main())
