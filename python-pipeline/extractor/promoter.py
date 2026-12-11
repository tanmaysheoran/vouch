from __future__ import annotations

import json
import time
from datetime import date
from decimal import Decimal
from typing import Any
from uuid import UUID

import asyncpg

from extractor.facts import CandidateFact, fact_key, printed_key, table_key, verification
from extractor.formula_engine.validator import (
    FormulaValidationReport,
    persist_formula_evaluations,
)
from extractor.resolver import resolve_entity, resolve_metric_definition
from extractor.schemas import (
    UNIT_MULTIPLIERS,
    ExtractedEntity,
    ExtractedLineItemTable,
    ExtractionBundleResult,
)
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
    attempt: str = "primary",
) -> UUID:
    return await conn.fetchval(
        """
        INSERT INTO staging.raw_extractions (
            doc_id, node_ids, model_used, fallback_used,
            prompt_tokens, completion_tokens, cost_usd,
            raw_json, math_verified, formula_verified,
            validation_errors, needs_human_review, attempt
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9, $10, $11::jsonb, $12, $13)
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
        attempt,
    )


async def record_rejected_facts(
    conn: asyncpg.Connection,
    doc_id: UUID,
    rejected: list[tuple[CandidateFact, UUID | None]],
) -> None:
    for fact, extraction_id in rejected:
        await conn.execute(
            """
            INSERT INTO staging.rejected_facts (doc_id, extraction_id, fact, reasons)
            VALUES ($1, $2, $3::jsonb, $4)
            """,
            doc_id,
            extraction_id,
            json.dumps(_fact_json(fact), default=str),
            fact.failures,
        )


async def record_rejected_cells(
    conn: asyncpg.Connection,
    doc_id: UUID,
    extraction_id: UUID | None,
    cells: list[dict[str, Any]],
) -> None:
    """Cells that hold digits but could not be read as one number with confidence (a footnote
    marker that cannot be told from the digits, a number run into text): kept with the reason,
    so nothing the model returned disappears without a trace."""
    for cell in cells:
        await conn.execute(
            """
            INSERT INTO staging.rejected_facts (doc_id, extraction_id, fact, reasons)
            VALUES ($1, $2, $3::jsonb, $4)
            """,
            doc_id,
            extraction_id,
            json.dumps({"origin": "table_cell_unread", **{k: v for k, v in cell.items() if k != "reason"}}, default=str),
            [cell["reason"]],
        )


def _fact_json(f: CandidateFact) -> dict[str, Any]:
    return {
        "origin": f.origin, "entity": f.entity_name, "metric_name": f.metric_name, "metric_code": f.metric_code,
        "line_label": f.line_label, "dimensions": f.dimensions, "scope": f.scope,
        "scope_name": f.scope_name, "unit": f.unit, "value_type": f.value_type,
        "value_raw": str(f.value_raw), "unit_scale": f.unit_scale, "value_normalized": str(f.value_normalized),
        "currency": f.currency, "period_label": f.period_label, "period_start": f.period_start.isoformat(),
        "period_end": f.period_end.isoformat(), "granularity": f.granularity, "source_page": f.source_page,
        "raw_display": f.raw_display, "counterparty": f.counterparty_name, "table_title": f.table_title,
        "table_index": f.table_index,
        "row_index": f.row_index, "column_key": f.column_key, "checks": f.checks,
    }


async def promote_bundle_to_core(
    conn: asyncpg.Connection,
    embedder: BaseEmbedder,
    doc_id: UUID,
    facts: list[tuple[CandidateFact, UUID]],
    tables: list[tuple[ExtractedLineItemTable, UUID, bool]] | None = None,
    entities: list[ExtractedEntity] | None = None,
    formula_reports_by_slice: dict[tuple[str, str], FormulaValidationReport] | None = None,
    triggered_retry: bool = False,
    timings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolves entities/metrics and stores checked facts (each with the extraction it came from)
    and their tables in core.*, under one advisory lock.

    Before a fact is inserted, its printed key (facts.printed_key: page, row, column, period end,
    value) is looked up: a cell already stored from another reading (an overlapping bundle) is not
    stored again, and the stored row is flagged readings_disagree if the two readings give it a
    different entity, currency, scope or value type.

    A fact is identified by fact_key (see facts.fact_key). The unique index is on
    (fact_key, value_normalized): the same fact with the same value is stored once, and the
    first row is kept whole, so no row ever mixes fields from two extractions. The same
    fact_key with a different value becomes a second row and every row of that key is marked
    for review as a conflict.
    """
    newly_discovered_metrics: list[str] = []
    inserted = 0
    duplicates = 0
    same_cells = 0
    promoted_tables = 0
    entity_cache: dict[tuple[str, str], UUID] = {}
    metric_cache: dict[tuple[str, str], tuple[UUID, str]] = {}

    async def _get_entity(name: str, etype: str, currency: str | None = None,
                          parent_id: UUID | None = None) -> UUID:
        key = (name.strip().lower(), etype or "unknown")
        if key not in entity_cache:
            entity_cache[key] = await resolve_entity(
                conn, embedder, name, entity_type=etype or "unknown",
                parent_entity_id=parent_id, default_currency=currency,
            )
        return entity_cache[key]

    async def _get_metric(name: str, code: str, category: str, value_type: str) -> tuple[UUID, str]:
        key = (code, name.strip().lower())
        if key not in metric_cache:
            metric_id, canonical_code, is_new = await resolve_metric_definition(
                conn, embedder, name, code, category=category,
                value_type="currency" if value_type in ("amount", "per_share") else value_type,
            )
            if is_new and canonical_code not in newly_discovered_metrics:
                newly_discovered_metrics.append(canonical_code)
            metric_cache[key] = (metric_id, canonical_code)
        return metric_cache[key]

    t_wait = time.perf_counter()
    t_locked = t_wait
    touched_keys: list[str] = []
    obs_ids_by_slice: dict[tuple[UUID, str], dict[str, UUID]] = {}
    async with conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock(42001)")
        t_locked = time.perf_counter()

        for ent in entities or []:
            if ent.name and ent.name.strip():
                parent_id = None
                if ent.parent_entity_name and ent.parent_entity_name.strip():
                    parent_id = await _get_entity(ent.parent_entity_name, "company")
                await _get_entity(ent.name, ent.entity_type, parent_id=parent_id)

        for fact, extraction_id in facts:
            if not fact.entity_name or not fact.entity_name.strip():
                continue
            entity_id = await _get_entity(fact.entity_name, fact.entity_type, fact.currency)
            counterparty_id = None
            if fact.counterparty_name and fact.counterparty_name.strip():
                counterparty_id = await _get_entity(
                    fact.counterparty_name, fact.counterparty_type or "recipient", fact.currency
                )
            metric_id, canonical_code = await _get_metric(
                fact.metric_name or fact.line_label, fact.metric_code, fact.category, fact.value_type
            )
            key = fact_key(doc_id, entity_id, counterparty_id, fact)
            pkey = printed_key(doc_id, fact)
            same_cell = await conn.fetchrow(
                """
                SELECT observation_id, entity_id, currency, scope, value_type
                FROM core.metric_observations
                WHERE source_doc_id = $1 AND printed_key = $2
                LIMIT 1
                """,
                doc_id,
                pkey,
            )
            if same_cell is not None:
                # another reading of a cell already stored: one row; say so if the readings disagree
                same_cells += 1
                disagree = (same_cell["entity_id"] != entity_id
                            or (same_cell["currency"] and fact.currency and same_cell["currency"] != fact.currency)
                            or (same_cell["scope"] and fact.scope and same_cell["scope"] != fact.scope)
                            or same_cell["value_type"] != fact.value_type)
                if disagree:
                    await conn.execute(
                        """
                        UPDATE core.metric_observations
                        SET needs_review = TRUE,
                            review_reasons = CASE WHEN 'readings_disagree' = ANY(review_reasons) THEN review_reasons
                                                  ELSE array_append(review_reasons, 'readings_disagree') END,
                            verification_level = 0,
                            unverified_reasons = array_append(unverified_reasons, 'needs_review'),
                            updated_at = now()
                        WHERE observation_id = $1
                        """,
                        same_cell["observation_id"],
                    )
                continue
            touched_keys.append(key)
            checks = dict(fact.checks)
            level, unverified = verification(checks, needs_review=bool(fact.review_reasons))
            formula_status = {"passed": "passed", "failed": "failed"}.get(checks.get("formula", ""), "not_applicable")
            obs_id = await conn.fetchval(
                """
                INSERT INTO core.metric_observations (
                    entity_id, counterparty_entity_id, metric_id,
                    value_raw, unit_scale, scale_multiplier, value_normalized,
                    currency, period_start, period_end, period_granularity,
                    period_label_raw, statement_section, line_item_context,
                    source_extraction_id, source_doc_id, source_page,
                    math_verified, formula_check_status,
                    fact_key, line_label, dimensions, scope, value_type, origin, checks,
                    needs_review, review_reasons, display_label, printed_key,
                    verification_level, unverified_reasons, scope_name, unit
                )
                VALUES (
                    $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14::jsonb,
                    $15, $16, $17, $18, $19, $20, $21, $22::jsonb, $23, $24, $25, $26::jsonb, $27, $28, $29, $30,
                    $31, $32, $33, $34
                )
                ON CONFLICT (fact_key, value_normalized) DO NOTHING
                RETURNING observation_id
                """,
                entity_id,
                counterparty_id,
                metric_id,
                fact.value_raw,
                fact.unit_scale,
                UNIT_MULTIPLIERS[fact.unit_scale],
                fact.value_normalized,
                fact.currency,
                fact.period_start,
                fact.period_end,
                fact.granularity,
                fact.period_label,
                fact.statement_section,
                json.dumps({"footnote_refs": fact.footnote_refs, "raw_display": fact.raw_display,
                            "column_header": fact.column_header}),
                extraction_id,
                doc_id,
                fact.source_page,
                checks.get("table_total") == "passed",
                formula_status,
                key,
                fact.line_label,
                json.dumps({**fact.dimensions, **({"table": fact.table_title} if fact.table_title else {})}),
                fact.scope,
                fact.value_type,
                fact.origin,
                json.dumps(checks),
                bool(fact.review_reasons),
                list(fact.review_reasons),
                fact.display_label or fact.line_label,
                pkey,
                level,
                unverified,
                fact.scope_name,
                fact.unit,
            )
            if obs_id is None:
                duplicates += 1
                continue
            inserted += 1
            if not fact.dimensions and counterparty_id is None:
                slice_key = f"{fact.period_start}:{fact.period_end}:{fact.granularity}:{fact.currency or ''}"
                obs_ids_by_slice.setdefault((entity_id, slice_key), {})[canonical_code] = obs_id

        conflicts = 0
        if touched_keys:
            conflicts = int(await conn.fetchval(
                """
                WITH conflicting AS (
                    SELECT fact_key
                    FROM core.metric_observations
                    WHERE fact_key = ANY($1::text[])
                    GROUP BY fact_key
                    HAVING COUNT(DISTINCT value_normalized) > 1
                ), updated AS (
                    UPDATE core.metric_observations o
                    SET needs_review = TRUE,
                        review_reasons = CASE WHEN 'conflicting_value' = ANY(o.review_reasons)
                                              THEN o.review_reasons
                                              ELSE array_append(o.review_reasons, 'conflicting_value') END,
                        verification_level = 0,
                        unverified_reasons = CASE WHEN 'needs_review' = ANY(o.unverified_reasons)
                                                  THEN o.unverified_reasons
                                                  ELSE array_append(o.unverified_reasons, 'needs_review') END,
                        updated_at = now()
                    FROM conflicting c
                    WHERE o.fact_key = c.fact_key
                    RETURNING 1
                )
                SELECT COUNT(*) FROM updated
                """,
                list(set(touched_keys)),
            ) or 0)

        if formula_reports_by_slice:
            for (ent_name, slice_key_str), rep in formula_reports_by_slice.items():
                if not rep.evaluations or not ent_name or not ent_name.strip():
                    continue
                eid = entity_cache.get((ent_name.strip().lower(), _type_for(facts, ent_name)))
                if eid is None:
                    eid = await _get_entity(ent_name, _type_for(facts, ent_name))
                p_start_s, p_end_s, p_gran, *_ = slice_key_str.split(":", 3)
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

        for tbl, extraction_id, math_ok in tables or []:
            if not tbl.entity_name or not tbl.entity_name.strip():
                continue
            entity_id = await _get_entity(tbl.entity_name, _type_for(facts, tbl.entity_name), tbl.currency)
            table_id = await conn.fetchval(
                """
                INSERT INTO core.line_item_tables (
                    entity_id, table_title, statement_section, currency,
                    unit_scale, scale_multiplier, period_start, period_end,
                    period_granularity, column_headers, reported_totals,
                    source_extraction_id, source_doc_id, source_page, math_verified, table_key
                )
                VALUES ($1, $2, $3, $4, $5, $6, NULL, NULL, NULL, $7::jsonb, '{}'::jsonb, $8, $9, $10, $11, $12)
                ON CONFLICT (table_key) DO NOTHING
                RETURNING table_id
                """,
                entity_id,
                tbl.table_title,
                tbl.statement_section,
                tbl.currency,
                tbl.unit_scale,
                UNIT_MULTIPLIERS[tbl.unit_scale],
                json.dumps([c.model_dump(mode="json") for c in tbl.columns]),
                extraction_id,
                doc_id,
                tbl.source_page,
                math_ok,
                table_key(doc_id, tbl),
            )
            if table_id is None:
                continue
            promoted_tables += 1
            for r_idx, row in enumerate(tbl.rows):
                cp_id = None
                if row.counterparty_name and row.counterparty_name.strip():
                    cp_id = await _get_entity(row.counterparty_name, "recipient", tbl.currency)
                m_id = None
                if row.metric_code:
                    m_id, _ = await _get_metric(row.label, row.metric_code, "table_line_item", row.value_type)
                await conn.execute(
                    """
                    INSERT INTO core.line_item_rows (
                        table_id, row_index, line_label, metric_id,
                        counterparty_entity_id, is_total_row, values_json,
                        row_total, footnote_refs
                    )
                    VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, NULL, $8)
                    """,
                    table_id,
                    r_idx,
                    row.label,
                    m_id,
                    cp_id,
                    row.is_total,
                    json.dumps(row.cells),
                    row.footnote_refs,
                )

    if timings is not None:
        # held until the transaction, and with it the xact lock, is released
        timings["lock_wait_ms"] = round((t_locked - t_wait) * 1000, 1)
        timings["lock_held_ms"] = round((time.perf_counter() - t_locked) * 1000, 1)

    return {
        "promoted_observations": inserted,
        "duplicate_observations": duplicates,
        "same_cell_readings": same_cells,
        "conflict_rows": conflicts,
        "promoted_tables": promoted_tables,
        "newly_discovered_metrics": newly_discovered_metrics,
    }


def _type_for(facts: list[tuple[CandidateFact, UUID]], name: str) -> str:
    key = name.strip().lower()
    for f, _ in facts:
        if f.entity_name.strip().lower() == key:
            return f.entity_type or "unknown"
    return "unknown"
