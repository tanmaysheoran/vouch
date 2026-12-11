from __future__ import annotations

import calendar
import re
from datetime import date
from uuid import UUID

import asyncpg

from shared.db import vector_to_pg_literal
from shared.embeddings import BaseEmbedder

ABBREVIATIONS: dict[str, str] = {
    "fd": "fund",
    "fnd": "fund",
    "infra": "infrastructure",
    "corp": "corporation",
    "inc": "incorporated",
    "ltd": "limited",
    "co": "company",
    "intl": "international",
    "grp": "group",
    "hldgs": "holdings",
    "ptnrs": "partners",
    "mgmt": "management",
    "inv": "investment",
    "i": "1",
    "ii": "2",
    "iii": "3",
    "iv": "4",
    "v": "5",
    "vi": "6",
}

MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

PUNCT_RE = re.compile(r"[^a-z0-9\s]+")
# "3M Company and Subsidiaries" is 3M Company reporting on a consolidated basis; the
# consolidation is carried by the observation's scope, not by a separate entity.
CONSOLIDATION_SUFFIX_RE = re.compile(
    r"[\s,]*(?:and|&)\s+(?:its\s+)?(?:consolidated\s+)?subsidiar(?:y|ies)(?:\s+companies)?\s*$"
)
NUM_TOKEN_RE = re.compile(r"\b\d+\b")
Q_RE = re.compile(r"(?i)\bQ([1-4])\s*[-/]?\s*(20\d{2}|19\d{2}|\d{2})\b")
FY_RE = re.compile(r"(?i)\b(?:FY|Fiscal\s+Year)\s*[-']?(20\d{2}|19\d{2}|\d{2})\b")
H_RE = re.compile(r"(?i)\bH([12])\s*[-/]?\s*(20\d{2}|\d{2})\b")
MONTH_YEAR_RE = re.compile(
    r"(?i)\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s*,?\s*(20\d{2}|19\d{2})\b"
)
ISO_DATE_RE = re.compile(r"\b(20\d{2}|19\d{2})-(\d{2})-(\d{2})\b")


def normalize_name(raw: str) -> str:
    cleaned = PUNCT_RE.sub(" ", CONSOLIDATION_SUFFIX_RE.sub("", raw.lower()))
    tokens = [ABBREVIATIONS.get(tok, tok) for tok in cleaned.split() if tok]
    return " ".join(tokens)


def normalize_metric_code(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    return cleaned or "custom_metric"


def _expand_year(y_str: str) -> int:
    y = int(y_str)
    return 2000 + y if y < 100 else y


def normalize_period(
    label: str,
    period_start: date | None = None,
    period_end: date | None = None,
    granularity: str | None = None,
) -> tuple[date, date, str]:
    if period_start and period_end and granularity:
        return period_start, period_end, granularity

    text = (label or "").strip()
    if m := Q_RE.search(text):
        q = int(m.group(1))
        year = _expand_year(m.group(2))
        start_month = (q - 1) * 3 + 1
        end_month = q * 3
        last_day = calendar.monthrange(year, end_month)[1]
        return date(year, start_month, 1), date(year, end_month, last_day), "quarter"

    if m := H_RE.search(text):
        h = int(m.group(1))
        year = _expand_year(m.group(2))
        if h == 1:
            return date(year, 1, 1), date(year, 6, 30), "half_year"
        return date(year, 7, 1), date(year, 12, 31), "half_year"

    if m := FY_RE.search(text):
        year = _expand_year(m.group(1))
        return date(year, 1, 1), date(year, 12, 31), "year"

    if m := MONTH_YEAR_RE.search(text):
        month = MONTH_MAP[m.group(1).lower()]
        year = _expand_year(m.group(2))
        last_day = calendar.monthrange(year, month)[1]
        return date(year, month, 1), date(year, month, last_day), "month"

    if m := ISO_DATE_RE.search(text):
        d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return d, d, granularity or "day"

    if m := re.search(r"\b(20\d{2}|19\d{2})\b", text):
        year = int(m.group(1))
        return date(year, 1, 1), date(year, 12, 31), granularity or "year"

    if period_start or period_end:
        fallback = period_start or period_end
        return fallback, period_end or fallback, granularity or "point_in_time"
    raise ValueError(f"Cannot determine a period from {label!r}")


def _numeric_tokens(normalized_name: str) -> list[str]:
    return NUM_TOKEN_RE.findall(normalized_name)


def _passes_entity_sql_guardrail(
    candidate_norm: str,
    candidate_type: str,
    existing_norm: str,
    existing_type: str,
) -> bool:
    if candidate_type != existing_type and "unknown" not in (candidate_type, existing_type):
        return False
    c_nums = _numeric_tokens(candidate_norm)
    e_nums = _numeric_tokens(existing_norm)
    # Prevent merging Fund 1 with Fund 2 even if vectors are 0.96 similar
    if c_nums != e_nums:
        return False
    # Similarity alone never merges names whose words differ after normalization (abbreviations
    # and roman numerals are already expanded): "Blue Owl Capital Inc." is not "Blue Owl Capital
    # Corporation", "Barclays Bank PLC" is not "Barclays PLC", "Fund A" is not "Fund B".
    if sorted(candidate_norm.split()) != sorted(existing_norm.split()):
        return False
    return True


def _fallback_normalize_name(raw: str) -> str:
    """For names with no Latin letters or digits (e.g. non-Latin scripts), which
    normalize_name reduces to an empty string."""
    cleaned = re.sub(r"[^\w\s]+", " ", raw.casefold())
    return " ".join(cleaned.split()) or " ".join(raw.casefold().split())


async def _find_entity(
    conn: asyncpg.Connection,
    clean_raw: str,
    norm: str,
    entity_type: str,
    vec: list[float] | None,
    embedder: BaseEmbedder,
    similarity_threshold: float,
) -> tuple[UUID | None, float]:
    # 1. Exact alias lookup
    exact = await conn.fetchrow(
        "SELECT canonical_id FROM staging.entity_aliases WHERE entity_type = $1 AND normalized_name = $2",
        entity_type,
        norm,
    )
    if exact:
        return exact["canonical_id"], -1.0

    # 2. Exact normalized canonical name, through the index (rows from before the column existed
    #    have no normalized name and are normalized here)
    canon_rows = await conn.fetch(
        """
        SELECT entity_id, canonical_name, entity_type, normalized_name FROM core.entities
        WHERE normalized_name = $1 OR normalized_name IS NULL
        ORDER BY created_at, entity_id
        """,
        norm,
    )
    for row in canon_rows:
        row_norm = row["normalized_name"] or normalize_name(row["canonical_name"]) or _fallback_normalize_name(row["canonical_name"])
        if row_norm == norm and _passes_entity_sql_guardrail(norm, entity_type, row_norm, row["entity_type"]):
            return row["entity_id"], 1.0

    # 3. Hybrid pgvector similarity + strict SQL guardrails
    if vec is None:
        vec = (await embedder.embed([norm]))[0]
    sim_rows = await conn.fetch(
        """
        SELECT a.canonical_id, a.normalized_name, a.entity_type, 1 - (a.embedding <=> $1::vector) AS similarity
        FROM staging.entity_aliases a
        WHERE a.embedding IS NOT NULL AND a.embedding_model = $2
        ORDER BY a.embedding <=> $1::vector ASC, a.alias_id
        LIMIT 5
        """,
        vector_to_pg_literal(vec),
        embedder.model_name,
    )
    for sr in sim_rows:
        sim = float(sr["similarity"])
        if sim >= similarity_threshold and _passes_entity_sql_guardrail(
            norm, entity_type, sr["normalized_name"], sr["entity_type"]
        ):
            return sr["canonical_id"], sim
    return None, 0.0


async def resolve_entity(
    conn: asyncpg.Connection,
    embedder: BaseEmbedder,
    raw_name: str,
    entity_type: str = "unknown",
    parent_entity_id: UUID | None = None,
    default_currency: str | None = None,
    similarity_threshold: float = 0.84,
    vec: list[float] | None = None,
) -> UUID:
    """The canonical entity for a name, creating it if none matches.

    Lookups run without a lock. Creating an entity is the one step two workers must not do at
    once for the same name, so it takes a narrow advisory lock (42003), looks again (another
    worker may just have created it), and inserts. Call it outside a long transaction, so a new
    entity is visible to other workers as soon as the lock is released. `vec` is the embedding
    of the normalized name when the caller has embedded names in a batch."""
    clean_raw = raw_name.strip()
    if not clean_raw:
        raise ValueError("Entity name cannot be empty")
    norm = normalize_name(clean_raw) or _fallback_normalize_name(clean_raw)

    found, conf = await _find_entity(conn, clean_raw, norm, entity_type, vec, embedder, similarity_threshold)
    if found is not None:
        if conf >= 0:
            vec = vec if vec is not None else (await embedder.embed([norm]))[0]
            await _upsert_alias(conn, entity_type, clean_raw, norm, found, vec, embedder.model_name, conf)
        return found

    vec = vec if vec is not None else (await embedder.embed([norm]))[0]
    await conn.execute("SELECT pg_advisory_lock(42003)")
    try:
        found, conf = await _find_entity(conn, clean_raw, norm, entity_type, vec, embedder, similarity_threshold)
        if found is not None:
            if conf >= 0:
                await _upsert_alias(conn, entity_type, clean_raw, norm, found, vec, embedder.model_name, conf)
            return found
        entity_id: UUID = await conn.fetchval(
            """
            INSERT INTO core.entities (canonical_name, entity_type, parent_entity_id, default_currency, normalized_name)
            VALUES ($1, $2, $3, $4, $5)
            ON CONFLICT (canonical_name) DO UPDATE
                SET updated_at = now()
            RETURNING entity_id
            """,
            clean_raw,
            entity_type,
            parent_entity_id,
            default_currency,
            norm,
        )
        await _upsert_alias(conn, entity_type, clean_raw, norm, entity_id, vec, embedder.model_name, 1.0)
        return entity_id
    finally:
        await conn.execute("SELECT pg_advisory_unlock(42003)")


async def _upsert_alias(
    conn: asyncpg.Connection,
    entity_type: str,
    raw_name: str,
    normalized_name: str,
    canonical_id: UUID,
    vec: list[float],
    embedding_model: str,
    confidence: float,
) -> None:
    await conn.execute(
        """
        INSERT INTO staging.entity_aliases (
            entity_type, raw_name, normalized_name, canonical_id,
            embedding, embedding_model, confidence
        )
        VALUES ($1, $2, $3, $4, $5::vector, $6, $7)
        ON CONFLICT (entity_type, normalized_name) DO NOTHING
        """,
        entity_type,
        raw_name,
        normalized_name,
        canonical_id,
        vector_to_pg_literal(vec),
        embedding_model,
        confidence,
    )


async def resolve_metric_definition(
    conn: asyncpg.Connection,
    embedder: BaseEmbedder,
    metric_name: str,
    suggested_code: str,
    category: str = "custom",
    value_type: str = "currency",
    vec: list[float] | None = None,
) -> tuple[UUID, str, bool]:
    code = normalize_metric_code(suggested_code or metric_name)
    existing = await conn.fetchrow(
        "SELECT metric_id, canonical_code FROM core.metric_definitions WHERE canonical_code = $1",
        code,
    )
    if existing:
        return existing["metric_id"], existing["canonical_code"], False

    # A name another document used for another code is not looked up: which code would win
    # depended on which document happened to be stored first. The code given is the code.
    if not (suggested_code or "").strip():
        alias_row = await conn.fetchrow(
            "SELECT metric_id, canonical_code FROM core.metric_definitions WHERE $1 = ANY(aliases) "
            "ORDER BY created_at, metric_id LIMIT 1",
            metric_name.strip().lower(),
        )
        if alias_row:
            return alias_row["metric_id"], alias_row["canonical_code"], False

    if vec is None:
        vec = (await embedder.embed([f"{metric_name} {code} {category}"]))[0]
    metric_id: UUID = await conn.fetchval(
        """
        INSERT INTO core.metric_definitions (
            canonical_code, display_name, category, value_type, aliases, embedding, embedding_model
        )
        VALUES ($1, $2, $3, $4, $5, $6::vector, $7)
        ON CONFLICT (canonical_code) DO UPDATE SET updated_at = now()
        RETURNING metric_id
        """,
        code,
        metric_name.strip(),
        category,
        value_type,
        [metric_name.strip().lower()],
        vector_to_pg_literal(vec),
        embedder.model_name,
    )
    return metric_id, code, True
