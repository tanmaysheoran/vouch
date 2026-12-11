from __future__ import annotations

from datetime import date
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Query, Request
from fastapi.responses import Response

from api.routes_data import fetch_mapped_observations
from exporters.csv_exporter import rows_to_csv_bytes, rows_to_csv_zip_bytes
from exporters.pdf_exporter import rows_to_pdf_bytes
from exporters.xlsx_exporter import rows_to_xlsx_bytes

router = APIRouter(prefix="/api/v1", tags=["export"])


@router.get("/export")
async def export_data(
    request: Request,
    format: Literal["csv", "xlsx", "pdf"] = Query("csv"),
    include_schema: bool = Query(False),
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
) -> Response:
    pool = request.app.state.pool
    async with pool.acquire() as conn:
        rows, _ = await fetch_mapped_observations(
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
            include_provenance=True,
            limit=None,
        )
        metrics = [
            dict(r)
            for r in await conn.fetch(
                "SELECT canonical_code, display_name, category, value_type FROM core.metric_definitions ORDER BY canonical_code"
            )
        ]
        formulas = [
            dict(r)
            for r in await conn.fetch(
                """
                SELECT name, target_metric_code, expression, status, version,
                       backtest_pass_rate, backtest_pass_count, backtest_sample_count, rationale
                FROM core.metric_formulas
                WHERE status IN ('active', 'overridden')
                ORDER BY target_metric_code, version DESC
                """
            )
        ]

    if format == "csv":
        if include_schema:
            payload = rows_to_csv_zip_bytes(rows, include_provenance=include_provenance)
            return Response(
                content=payload,
                media_type="application/zip",
                headers={"Content-Disposition": 'attachment; filename="vouch_export.zip"'},
            )
        payload = rows_to_csv_bytes(rows, include_provenance=include_provenance)
        return Response(
            content=payload,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="vouch_export.csv"'},
        )

    if format == "xlsx":
        payload = rows_to_xlsx_bytes(rows, metrics, formulas)
        return Response(
            content=payload,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="vouch_export.xlsx"'},
        )

    payload = rows_to_pdf_bytes(rows, formulas)
    return Response(
        content=payload,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="vouch_report.pdf"'},
    )
