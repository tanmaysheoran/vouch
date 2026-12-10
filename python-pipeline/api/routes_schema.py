from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api/v1", tags=["schema"])


@router.get("/schema")
async def get_canonical_schema(request: Request) -> dict[str, Any]:
    pool = request.app.state.pool
    async with pool.acquire() as conn:
        metrics = await conn.fetch(
            """
            SELECT canonical_code, display_name, category, value_type, expected_sign, aggregation_method
            FROM core.metric_definitions
            ORDER BY canonical_code
            """
        )
        formulas = await conn.fetch(
            """
            SELECT formula_id::text, name, target_metric_code, expression, input_metric_codes,
                   scope_type, scope_value, period_alignment, status, version, backtest_pass_rate
            FROM core.metric_formulas
            WHERE status IN ('active', 'overridden')
            ORDER BY target_metric_code, version DESC
            """
        )

    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Vouch Canonical Financial Ledger Schema",
        "version": "1.0.0",
        "enums": {
            "period_granularity": [
                "point_in_time",
                "day",
                "month",
                "quarter",
                "half_year",
                "year",
                "inception_to_date",
            ],
            "unit_scale": ["units", "thousands", "millions", "billions"],
            "formula_check_status": [
                "unchecked",
                "passed",
                "failed",
                "overridden",
                "not_applicable",
            ],
            "formula_status": ["candidate", "active", "overridden", "deprecated", "rejected"],
        },
        "canonical_tables": {
            "core.entities": {
                "primary_key": "entity_id",
                "columns": {
                    "entity_id": "uuid",
                    "canonical_name": "string",
                    "entity_type": "string",
                    "parent_entity_id": "uuid|null",
                    "default_currency": "string|null",
                },
            },
            "core.metric_definitions": {
                "primary_key": "metric_id",
                "columns": {
                    "metric_id": "uuid",
                    "canonical_code": "string",
                    "display_name": "string",
                    "category": "string",
                    "value_type": "string",
                    "expected_sign": "string",
                    "aggregation_method": "string",
                },
            },
            "core.metric_observations": {
                "primary_key": "observation_id",
                "columns": {
                    "observation_id": "uuid",
                    "entity_id": "uuid",
                    "counterparty_entity_id": "uuid|null",
                    "metric_id": "uuid",
                    "value_raw": "numeric",
                    "unit_scale": "string",
                    "value_normalized": "numeric",
                    "currency": "string|null",
                    "period_start": "date",
                    "period_end": "date",
                    "period_granularity": "enum(period_granularity)",
                    "math_verified": "boolean (true only when a table total containing the value was checked and tied)",
                    "formula_check_status": "enum(formula_check_status)",
                    "line_label": "string|null (row label or metric name as printed)",
                    "dimensions": "object (breakdowns that distinguish the fact: column, row, group, breakdown)",
                    "scope": "string|null (consolidated, standalone, segment, restated, ...)",
                    "value_type": "string (amount, per_share, percent, ratio, count)",
                    "checks": "object: quote, page, on_page, table_total, formula, currency -> passed/failed/skipped...",
                    "needs_review": "boolean (e.g. conflicting values for the same fact)",
                    "review_reasons": "string[]",
                },
                "provenance_fields": [
                    "source_extraction_id",
                    "source_doc_id",
                    "source_filename",
                    "source_file_hash",
                    "source_page",
                    "model_used",
                    "fallback_used",
                ],
            },
        },
        "discovered_metrics": [dict(m) for m in metrics],
        "active_validation_formulas": [dict(f) for f in formulas],
    }
