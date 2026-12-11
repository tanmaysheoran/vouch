from __future__ import annotations

import json
from datetime import date
from typing import Any
from uuid import UUID

import asyncpg
from fastapi import APIRouter, Query, Request

router = APIRouter(prefix="/api/v1", tags=["data"])


def _build_filters(
    entity_id: UUID | None,
    counterparty_id: UUID | None,
    metric_code: str | None,
    category: str | None,
    granularity: str | None,
    period_start: date | None,
    period_end: date | None,
    verified_only: bool,
    min_verification_level: int = 0,
) -> tuple[str, list[Any]]:
    clauses = ["1=1"]
    params: list[Any] = []

    if entity_id is not None:
        params.append(entity_id)
        clauses.append(f"o.entity_id = ${len(params)}")
    if counterparty_id is not None:
        params.append(counterparty_id)
        clauses.append(f"o.counterparty_entity_id = ${len(params)}")
    if metric_code:
        params.append(metric_code)
        clauses.append(f"m.canonical_code = ${len(params)}")
    if category:
        params.append(category)
        clauses.append(f"m.category = ${len(params)}")
    if granularity:
        params.append(granularity)
        clauses.append(f"o.period_granularity = ${len(params)}")
    if period_start is not None:
        params.append(period_start)
        clauses.append(f"o.period_end >= ${len(params)}")
    if period_end is not None:
        params.append(period_end)
        clauses.append(f"o.period_start <= ${len(params)}")
    if verified_only and min_verification_level < 1:
        min_verification_level = 1
    if min_verification_level > 0:
        # 1 verified: value, label on its page, period against its header, currency, sign (see
        # extractor/facts.verification); 2 tied: also a table total or an active formula
        params.append(min_verification_level)
        clauses.append(f"o.verification_level >= ${len(params)}")
        clauses.append("NOT o.needs_review")

    return " AND ".join(clauses), params


async def fetch_mapped_observations(
    conn: asyncpg.Connection,
    *,
    entity_id: UUID | None = None,
    counterparty_id: UUID | None = None,
    metric_code: str | None = None,
    category: str | None = None,
    granularity: str | None = None,
    period_start: date | None = None,
    period_end: date | None = None,
    verified_only: bool = False,
    min_verification_level: int = 0,
    include_provenance: bool = True,
    limit: int | None = None,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    where_sql, params = _build_filters(
        entity_id,
        counterparty_id,
        metric_code,
        category,
        granularity,
        period_start,
        period_end,
        verified_only,
        min_verification_level,
    )

    total_count = await conn.fetchval(
        f"""
        SELECT COUNT(*)
        FROM core.metric_observations o
        JOIN core.metric_definitions m ON m.metric_id = o.metric_id
        WHERE {where_sql}
        """,
        *params,
    )

    prov_cols = ""
    prov_joins = ""
    if include_provenance:
        prov_cols = """
            , d.filename AS source_filename
            , d.file_hash AS source_file_hash
            , o.source_page
            , rx.model_used
            , rx.fallback_used
        """
        prov_joins = """
            JOIN staging.documents d ON d.doc_id = o.source_doc_id
            JOIN staging.raw_extractions rx ON rx.extraction_id = o.source_extraction_id
        """

    limit_sql = ""
    query_params = list(params)
    if limit is not None:
        query_params.append(limit)
        limit_sql += f" LIMIT ${len(query_params)}"
        query_params.append(offset)
        limit_sql += f" OFFSET ${len(query_params)}"

    rows = await conn.fetch(
        f"""
        SELECT
            o.observation_id::text,
            o.entity_id::text,
            e.canonical_name AS entity_name,
            e.entity_type,
            o.counterparty_entity_id::text AS counterparty_id,
            cp.canonical_name AS counterparty_name,
            m.canonical_code AS metric_code,
            COALESCE(o.display_label, o.line_label, m.display_name) AS metric_name,
            m.display_name AS metric_group,
            m.category,
            o.value_raw,
            o.unit_scale,
            o.value_normalized,
            o.currency,
            o.period_start,
            o.period_end,
            o.period_granularity,
            o.period_label_raw,
            o.statement_section,
            o.math_verified,
            o.formula_check_status,
            o.line_label,
            o.dimensions::text AS dimensions,
            o.scope,
            o.scope_name,
            o.unit,
            o.value_type,
            o.checks::text AS checks,
            o.needs_review,
            o.review_reasons,
            o.verification_level,
            o.unverified_reasons
            {prov_cols}
        FROM core.metric_observations o
        JOIN core.entities e ON e.entity_id = o.entity_id
        LEFT JOIN core.entities cp ON cp.entity_id = o.counterparty_entity_id
        JOIN core.metric_definitions m ON m.metric_id = o.metric_id
        {prov_joins}
        WHERE {where_sql}
        ORDER BY o.period_start DESC, e.canonical_name ASC, m.canonical_code ASC
        {limit_sql}
        """,
        *query_params,
    )

    items: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["dimensions"] = json.loads(item["dimensions"] or "{}")
        item["checks"] = json.loads(item["checks"] or "{}")
        item["review_reasons"] = list(item["review_reasons"] or [])
        item["unverified_reasons"] = list(item["unverified_reasons"] or [])
        item["value_raw"] = float(item["value_raw"])
        item["value_normalized"] = float(item["value_normalized"])
        item["period_start"] = item["period_start"].isoformat()
        item["period_end"] = item["period_end"].isoformat()
        items.append(item)
    return items, int(total_count or 0)


@router.get("/data")
async def get_mapped_data(
    request: Request,
    entity_id: UUID | None = Query(None),
    counterparty_id: UUID | None = Query(None),
    metric_code: str | None = Query(None),
    category: str | None = Query(None),
    granularity: str | None = Query(None),
    period_start: date | None = Query(None),
    period_end: date | None = Query(None),
    verified_only: bool = Query(False),
    min_verification_level: int = Query(0, ge=0, le=2),
    include_provenance: bool = Query(True),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
) -> dict[str, Any]:
    pool = request.app.state.pool
    offset = (page - 1) * page_size
    async with pool.acquire() as conn:
        items, total = await fetch_mapped_observations(
            conn,
            entity_id=entity_id,
            counterparty_id=counterparty_id,
            metric_code=metric_code,
            category=category,
            granularity=granularity,
            period_start=period_start,
            period_end=period_end,
            verified_only=verified_only,
            min_verification_level=min_verification_level,
            include_provenance=include_provenance,
            limit=page_size,
            offset=offset,
        )
    return {
        "page": page,
        "page_size": page_size,
        "total": total,
        "items": items,
    }
