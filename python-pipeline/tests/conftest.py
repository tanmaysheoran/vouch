from __future__ import annotations

import os
from typing import AsyncIterator

import asyncpg
import pytest

from shared.config import AppConfig, load_config


@pytest.fixture(scope="session")
def app_config() -> AppConfig:
    return load_config()


@pytest.fixture
async def db_pool(app_config: AppConfig) -> AsyncIterator[asyncpg.Pool]:
    pool = await asyncpg.create_pool(dsn=app_config.database_url, min_size=1, max_size=5)
    try:
        yield pool
    finally:
        await pool.close()


@pytest.fixture
def api_base_url() -> str:
    return os.getenv("API_BASE_URL", "http://api:8000").rstrip("/")
