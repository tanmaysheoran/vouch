from __future__ import annotations

import json
import time
from decimal import Decimal
from typing import Any
from uuid import UUID

import asyncpg

from extractor.formula_engine.validator import (
    FormulaValidationReport,
    persist_formula_evaluations,
)
from extractor.resolver import (
    normalize_period,
    resolve_entity,
    resolve_metric_definition,
)
from extractor.schemas import UNIT_MULTIPLIERS, ExtractionBundleResult
from shared.embeddings import BaseEmbedder


async def record_raw_extraction(
    conn: asyncpg.Connection,
    doc_id: UUID,
    node_ids: list[UUID],
    usage: dict[str, Any],
    bundle_result: ExtractionBundleResult,
    math_verified: bool,
    formula_verified: bool,
    validation_errors: list[str],
    fallback_used: bool,
    needs_human_review: bool,
) -> UUID:
    return await conn.fetchval(
        """
        INSERT INTO staging.raw_extractions (
            doc_id, node_ids, model_used, fallback_used,
            prompt_tokens, completion_tokens, cost_usd,
            raw_json, math_verified, formula_verified,
            validation_errors, needs_human_review
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9, $10, $11::jsonb, $12)
        RETURNING extraction_id
        """,
        doc_id,
        node_ids,
        usage.get("model_used", "unknown"),
        fallback_used,
        int(usage.get("prompt_tokens", 0)),
        int(usage.get("completion_tokens", 0)),
        Decimal(str(usage.get("cost_usd", 0.0))),
        bundle_result.model_dump_json(),
        math_verified,
        formula_verified,
        json.dumps(validation_errors),
        needs_human_review,
    )


async def promote_bundle_to_core(
    conn: asyncpg.Connection,
    embedder: BaseEmbedder,
    doc_id: UUID,
    extraction_id: UUID,
    bundle_result: ExtractionBundleResult,
    math_verified: bool,
    formula_reports_by_slice: dict[tuple[str, str], FormulaValidationReport] | None = None,
    triggered_retry: bool = False,
    timings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically resolves entities/metrics and promotes verified observations & tables into core.*."""
    newly_discovered_metrics: list[str] = []
    promoted_observations = 0
    promoted_tables = 0
    entity_cache: dict[tuple[str, str], UUID] = {}

    async def _get_entity(name: str, etype: str, currency: str | None = None) -> UUID:
        key = (name.strip().lower(), etype)
        if key not in entity_cache:
            entity_cache[key] = await resolve_entity(
                conn,
                embedder,
                name,
                entity_type=etype,
                default_currency=currency,
            )
        return entity_cache[key]

    entity_type_by_name: dict[str, str] = {}
    for ent in bundle_result.entities:
        if ent.name and ent.name.strip():
            entity_type_by_name[ent.name.strip().lower()] = ent.entity_type or "unknown"
    for obs in bundle_result.observations:
        if obs.entity_name and obs.entity_name.strip():
            entity_type_by_name.setdefault(obs.entity_name.strip().lower(), obs.entity_type or "unknown")

    t_wait = time.perf_counter()
    t_locked = t_wait
    async with conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock(42001)")
        t_locked = time.perf_counter()

        # Pre-resolve explicit entities
        for ent in bundle_result.entities:
            if not ent.name or not ent.name.strip():
                continue
            parent_id = None
            if ent.parent_entity_name and ent.parent_entity_name.strip():
                parent_id = await _get_entity(ent.parent_entity_name, "company")
            key = (ent.name.strip().lower(), ent.entity_type)
            if key not in entity_cache:
                entity_cache[key] = await resolve_entity(
                    conn,
                    embedder,
                    ent.name,
                    entity_type=ent.entity_type,
                    parent_entity_id=parent_id,
                )

        obs_ids_by_slice: dict[tuple[UUID, str], dict[str, UUID]] = {}

        for obs in bundle_result.observations:
            if not obs.entity_name or not obs.entity_name.strip():
                continue
            if not obs.metric_name or not obs.metric_name.strip():
                continue
            if not obs.value_raw.is_finite():
                continue

            entity_id = await _get_entity(obs.entity_name, obs.entity_type, obs.currency)
            counterparty_id: UUID | None = None
            if obs.counterparty_name and obs.counterparty_name.strip():
                counterparty_id = await _get_entity(
                    obs.counterparty_name,
                    obs.counterparty_type or "recipient",
                    obs.currency,
                )

            metric_id, canonical_code, is_new = await resolve_metric_definition(
                conn,
                embedder,
                obs.metric_name,
                obs.suggested_canonical_code,
                category=obs.category,
                value_type=obs.value_type,
            )
            if is_new and canonical_code not in newly_discovered_metrics:
                newly_discovered_metrics.append(canonical_code)

            p_start, p_end, p_gran = normalize_period(
                obs.period_label_raw, obs.period_start, obs.period_end, obs.period_granularity
            )
            if p_start > p_end:
                p_start, p_end = p_end, p_start

            multiplier = UNIT_MULTIPLIERS.get(obs.unit_scale, Decimal("1"))
            val_norm = obs.value_raw * multiplier

            slice_key_str = f"{p_start}:{p_end}:{p_gran}:{obs.currency or ''}"
            slice_report = (formula_reports_by_slice or {}).get(
                (obs.entity_name, slice_key_str)
            )
            formula_status = "not_applicable"
            if slice_report and slice_report.evaluations:
                related = [
                    ev
                    for ev in slice_report.evaluations
                    if ev.target_metric_code == canonical_code
                ]
                if related:
                    formula_status = "passed" if all(e.passed for e in related) else "failed"

            obs_id: UUID = await conn.fetchval(
                """
                INSERT INTO core.metric_observations (
                    entity_id, counterparty_entity_id, metric_id,
                    value_raw, unit_scale, scale_multiplier, value_normalized,
                    currency, period_start, period_end, period_granularity,
                    period_label_raw, statement_section, line_item_context,
                    source_extraction_id, source_doc_id, source_page,
                    math_verified, formula_check_status
                )
                VALUES (
                    $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14::jsonb,
                    $15, $16, $17, $18, $19
                )
                ON CONFLICT (
                    entity_id,
                    COALESCE(counterparty_entity_id, '00000000-0000-0000-0000-000000000000'::uuid),
                    metric_id,
                    period_start,
                    period_end,
                    period_granularity,
                    COALESCE(currency, ''),
                    COALESCE(statement_section, '')
                )
                DO UPDATE SET
                    value_raw = EXCLUDED.value_raw,
                    unit_scale = EXCLUDED.unit_scale,
                    scale_multiplier = EXCLUDED.scale_multiplier,
                    value_normalized = EXCLUDED.value_normalized,
                    source_extraction_id = EXCLUDED.source_extraction_id,
                    source_doc_id = EXCLUDED.source_doc_id,
                    source_page = EXCLUDED.source_page,
                    math_verified = EXCLUDED.math_verified,
                    formula_check_status = EXCLUDED.formula_check_status,
                    updated_at = now()
                RETURNING observation_id
                """,
                entity_id,
                counterparty_id,
                metric_id,
                obs.value_raw,
                obs.unit_scale,
                multiplier,
                val_norm,
                obs.currency,
                p_start,
                p_end,
                p_gran,
                obs.period_label_raw,
                obs.statement_section,
                json.dumps({"footnote_refs": obs.footnote_refs, "raw_display": obs.raw_display}),
                extraction_id,
                doc_id,
                obs.source_page,
                math_verified,
                formula_status,
            )
            promoted_observations += 1
            obs_ids_by_slice.setdefault((entity_id, slice_key_str), {})[canonical_code] = obs_id

        # Persist formula evaluations linked to promoted observations
        if formula_reports_by_slice:
            for (ent_name, slice_key_str), rep in formula_reports_by_slice.items():
                if not rep.evaluations or not ent_name or not ent_name.strip():
                    continue
                etype = entity_type_by_name.get(ent_name.strip().lower(), "unknown")
                eid = await _get_entity(ent_name, etype)
                p_start_s, p_end_s, p_gran, *_ = slice_key_str.split(":", 3)
                from datetime import date

                await persist_formula_evaluations(
                    conn,
                    eid,
                    date.fromisoformat(p_start_s),
                    date.fromisoformat(p_end_s),
                    p_gran,
                    rep.evaluations,
                    obs_ids_by_slice.get((eid, slice_key_str), {}),
                    triggered_retry=triggered_retry,
                )

        # Promote line-item tables
        for tbl in bundle_result.tables:
            if not tbl.entity_name or not tbl.entity_name.strip():
                continue
            etype = entity_type_by_name.get(tbl.entity_name.strip().lower(), "unknown")
            entity_id = await _get_entity(tbl.entity_name, etype, tbl.currency)
            multiplier = UNIT_MULTIPLIERS.get(tbl.unit_scale, Decimal("1"))
            p_start, p_end, p_gran = (
                normalize_period(
                    tbl.period_label_raw, tbl.period_start, tbl.period_end, tbl.period_granularity
                )
                if (tbl.period_label_raw or tbl.period_start)
                else (None, None, None)
            )
            if p_start and p_end and p_start > p_end:
                p_start, p_end = p_end, p_start
            table_id: UUID = await conn.fetchval(
                """
                INSERT INTO core.line_item_tables (
                    entity_id, table_title, statement_section, currency,
                    unit_scale, scale_multiplier, period_start, period_end,
                    period_granularity, column_headers, reported_totals,
                    source_extraction_id, source_doc_id, source_page, math_verified
                )
                VALUES (
                    $1, $2, $3, $4, $5, $6, $7, $8, $9,
                    $10::jsonb, $11::jsonb, $12, $13, $14, $15
                )
                RETURNING table_id
                """,
                entity_id,
                tbl.table_title,
                tbl.statement_section,
                tbl.currency,
                tbl.unit_scale,
                multiplier,
                p_start,
                p_end,
                p_gran,
                json.dumps(tbl.column_headers),
                json.dumps({k: str(v) for k, v in tbl.reported_totals.items()}),
                extraction_id,
                doc_id,
                tbl.source_page,
                math_verified,
            )
            promoted_tables += 1
            for r_idx, row in enumerate(tbl.rows):
                cp_id = None
                if row.counterparty_name:
                    cp_id = await _get_entity(row.counterparty_name, "recipient", tbl.currency)
                m_id = None
                if row.metric_code:
                    m_id, _, _ = await resolve_metric_definition(
                        conn, embedder, row.line_label, row.metric_code
                    )
                await conn.execute(
                    """
                    INSERT INTO core.line_item_rows (
                        table_id, row_index, line_label, metric_id,
                        counterparty_entity_id, is_total_row, values_json,
                        row_total, footnote_refs
                    )
                    VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8, $9)
                    """,
                    table_id,
                    r_idx,
                    row.line_label,
                    m_id,
                    cp_id,
                    row.is_total_row,
                    json.dumps({k: str(v) for k, v in row.values.items()}),
                    row.row_total,
                    row.footnote_refs,
                )

    if timings is not None:
        # held until the transaction, and with it the xact lock, is released
        timings["lock_wait_ms"] = round((t_locked - t_wait) * 1000, 1)
        timings["lock_held_ms"] = round((time.perf_counter() - t_locked) * 1000, 1)

    return {
        "promoted_observations": promoted_observations,
        "promoted_tables": promoted_tables,
        "newly_discovered_metrics": newly_discovered_metrics,
    }
