from __future__ import annotations

import json
import time
from decimal import Decimal
from typing import Any
from uuid import UUID

import asyncpg

from extractor.facts import CandidateFact, fact_key, printed_key, table_key, verification
from extractor.formula_engine.observations import ObservationSlice, candidate_slice
from extractor.formula_engine.validator import FormulaReports, persist_formula_evaluations
from extractor.resolver import (
    _fallback_normalize_name,
    normalize_metric_code,
    normalize_name,
    resolve_entity,
    resolve_metric_definition,
)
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
    cost_usd = usage.get("cost_usd")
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
        Decimal(str(cost_usd)) if cost_usd is not None else None,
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
    formula_reports_by_slice: FormulaReports | None = None,
    triggered_retry: bool = False,
    timings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolves entities/metrics and stores checked facts (each with the extraction it came from)
    and their tables in core.*.

    Entities and metrics are resolved first, outside any transaction, with the bundle's names
    embedded in one batch; only creating a new entity takes a (narrow) lock, see resolve_entity.
    The rows are then written in one transaction under a per-document advisory lock (bundles of
    one document share printed cells; different documents do not), with one statement per kind
    of row instead of one per row.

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
    entity_cache: dict[tuple[str, str], UUID] = {}
    metric_cache: dict[tuple[str, str], tuple[UUID, str]] = {}
    t_resolve = time.perf_counter()

    # -- names, in the order they were always resolved (the first mention creates an entity) --
    entity_calls: list[tuple[str, str, str | None, str | None]] = []  # name, type, currency, parent name
    for ent in entities or []:
        if ent.name and ent.name.strip():
            if ent.parent_entity_name and ent.parent_entity_name.strip():
                entity_calls.append((ent.parent_entity_name, "company", None, None))
            entity_calls.append((ent.name, ent.entity_type, None, ent.parent_entity_name))
    metric_calls: list[tuple[str, str, str, str]] = []
    for fact, _ in facts:
        if not fact.entity_name or not fact.entity_name.strip():
            continue
        entity_calls.append((fact.entity_name, fact.entity_type, fact.currency, None))
        if fact.counterparty_name and fact.counterparty_name.strip():
            entity_calls.append((fact.counterparty_name, fact.counterparty_type or "recipient", fact.currency, None))
        metric_calls.append((fact.metric_name or fact.line_label, fact.metric_code, fact.category, fact.value_type))
    for tbl, _, _ in tables or []:
        if not tbl.entity_name or not tbl.entity_name.strip():
            continue
        entity_calls.append((tbl.entity_name, _type_for(facts, tbl.entity_name), tbl.currency, None))
        for row in tbl.rows:
            if row.counterparty_name and row.counterparty_name.strip():
                entity_calls.append((row.counterparty_name, "recipient", tbl.currency, None))
            if row.metric_code:
                metric_calls.append((row.label, row.metric_code, "table_line_item", row.value_type))

    # -- one embedding batch for every name not yet known exactly --
    norms = sorted({_norm(n) for n, *_ in entity_calls})
    known = {r["normalized_name"] for r in await conn.fetch(
        "SELECT normalized_name FROM staging.entity_aliases WHERE normalized_name = ANY($1::text[])", norms)}
    to_embed = [n for n in norms if n not in known]
    codes = sorted({normalize_metric_code(c or n) for n, c, *_ in metric_calls})
    existing_codes = {r["canonical_code"] for r in await conn.fetch(
        "SELECT canonical_code FROM core.metric_definitions WHERE canonical_code = ANY($1::text[])", codes)}
    metric_texts = sorted({f"{n} {normalize_metric_code(c or n)} {cat}" for n, c, cat, _ in metric_calls
                           if normalize_metric_code(c or n) not in existing_codes})
    t_embed = time.perf_counter()
    vectors = await embedder.embed(to_embed + metric_texts) if (to_embed or metric_texts) else []
    vec_by_text = dict(zip(to_embed + metric_texts, vectors))
    embed_ms = (time.perf_counter() - t_embed) * 1000

    async def _get_entity(name: str, etype: str, currency: str | None = None,
                          parent_id: UUID | None = None) -> UUID:
        key = (name.strip().lower(), etype or "unknown")
        if key not in entity_cache:
            norm = _norm(name)
            entity_cache[key] = await resolve_entity(
                conn, embedder, name, entity_type=etype or "unknown",
                parent_entity_id=parent_id, default_currency=currency, vec=vec_by_text.get(norm),
            )
        return entity_cache[key]

    async def _get_metric(name: str, code: str, category: str, value_type: str) -> tuple[UUID, str]:
        key = (code, name.strip().lower())
        if key not in metric_cache:
            ncode = normalize_metric_code(code or name)
            metric_id, canonical_code, is_new = await resolve_metric_definition(
                conn, embedder, name, code, category=category,
                value_type="currency" if value_type in ("amount", "per_share") else value_type,
                vec=vec_by_text.get(f"{name} {ncode} {category}"),
            )
            if is_new and canonical_code not in newly_discovered_metrics:
                newly_discovered_metrics.append(canonical_code)
            metric_cache[key] = (metric_id, canonical_code)
        return metric_cache[key]

    for name, etype, currency, parent_name in entity_calls:
        parent_id = None
        if parent_name and parent_name.strip():
            parent_id = await _get_entity(parent_name, "company")
        await _get_entity(name, etype, currency, parent_id=parent_id)
    for name, code, cat, vt in metric_calls:
        await _get_metric(name, code, cat, vt)

    # -- the rows, prepared in Python in the order a row-by-row insert would have seen them --
    prepared: list[dict[str, Any]] = []
    for fact, extraction_id in facts:
        if not fact.entity_name or not fact.entity_name.strip():
            continue
        entity_id = entity_cache[(fact.entity_name.strip().lower(), fact.entity_type or "unknown")]
        counterparty_id = None
        if fact.counterparty_name and fact.counterparty_name.strip():
            counterparty_id = entity_cache[(fact.counterparty_name.strip().lower(), fact.counterparty_type or "recipient")]
        metric_id, canonical_code = metric_cache[(fact.metric_code, (fact.metric_name or fact.line_label).strip().lower())]
        prepared.append({"fact": fact, "xid": extraction_id, "entity_id": entity_id, "counterparty_id": counterparty_id,
                         "metric_id": metric_id, "code": canonical_code,
                         "key": fact_key(doc_id, entity_id, counterparty_id, fact), "pkey": printed_key(doc_id, fact)})
    resolve_ms = (time.perf_counter() - t_resolve) * 1000

    inserted = duplicates = same_cells = promoted_tables = conflicts = 0
    t_wait = time.perf_counter()
    t_locked = t_wait
    obs_ids_by_slice: dict[tuple[UUID, ObservationSlice], dict[tuple[str, Decimal], UUID]] = {}
    async with conn.transaction():
        # bundles of one document share printed cells; documents do not
        await conn.execute("SELECT pg_advisory_xact_lock(42001, hashtext($1))", str(doc_id))
        t_locked = time.perf_counter()

        existing = {r["printed_key"]: r for r in await conn.fetch(
            """
            SELECT DISTINCT ON (printed_key) printed_key, observation_id, entity_id, currency, scope, value_type
            FROM core.metric_observations
            WHERE source_doc_id = $1 AND printed_key = ANY($2::text[])
            ORDER BY printed_key, created_at, observation_id
            """,
            doc_id, sorted({p["pkey"] for p in prepared}),
        )}
        stored: dict[str, dict[str, Any]] = {}  # printed key -> attributes of the row that will hold it
        disagreements_existing: list[UUID] = []
        to_insert: list[dict[str, Any]] = []
        seen_values: set[tuple[str, Decimal]] = set()
        for p in prepared:
            fact = p["fact"]
            first = existing.get(p["pkey"])
            if first is None and p["pkey"] in stored:
                first = stored[p["pkey"]]
            if first is not None:
                same_cells += 1
                disagree = (first["entity_id"] != p["entity_id"]
                            or (first["currency"] and fact.currency and first["currency"] != fact.currency)
                            or (first["scope"] and fact.scope and first["scope"] != fact.scope)
                            or first["value_type"] != fact.value_type)
                if disagree:
                    if "row" in first:
                        first["row"]["disagree"] += 1
                    else:
                        disagreements_existing.append(first["observation_id"])
                continue
            if (p["key"], fact.value_normalized) in seen_values:
                duplicates += 1
                continue
            seen_values.add((p["key"], fact.value_normalized))
            p["disagree"] = 0
            to_insert.append(p)
            stored[p["pkey"]] = {"entity_id": p["entity_id"], "currency": fact.currency, "scope": fact.scope,
                                 "value_type": fact.value_type, "row": p}

        rows = []
        for p in to_insert:
            fact = p["fact"]
            checks = dict(fact.checks)
            level, unverified = verification(checks, needs_review=bool(fact.review_reasons))
            review = list(fact.review_reasons)
            if p["disagree"]:
                if "readings_disagree" not in review:
                    review.append("readings_disagree")
                level = 0
                unverified = unverified + ["needs_review"] * p["disagree"]
            formula_status = {"passed": "passed", "failed": "failed"}.get(checks.get("formula", ""), "not_applicable")
            rows.append((
                p["entity_id"], p["counterparty_id"], p["metric_id"], fact.value_raw, fact.unit_scale,
                UNIT_MULTIPLIERS[fact.unit_scale], fact.value_normalized, fact.currency, fact.period_start,
                fact.period_end, fact.granularity, fact.period_label, fact.statement_section,
                json.dumps({"footnote_refs": fact.footnote_refs, "raw_display": fact.raw_display,
                            "column_header": fact.column_header}),
                p["xid"], doc_id, fact.source_page, checks.get("table_total") == "passed", formula_status,
                p["key"], fact.line_label,
                json.dumps({**fact.dimensions, **({"table": fact.table_title} if fact.table_title else {})}),
                fact.scope, fact.value_type, fact.origin, json.dumps(checks), bool(review), review,
                fact.display_label or fact.line_label, p["pkey"], level, unverified, fact.scope_name, fact.unit,
            ))
        returned: dict[tuple[str, Decimal], UUID] = {}
        if rows:
            cols = list(zip(*rows))
            types = ["uuid", "uuid", "uuid", "numeric", "text", "numeric", "numeric", "text", "date", "date", "text",
                     "text", "text", "jsonb", "uuid", "uuid", "int4", "bool", "text", "text", "text", "jsonb", "text",
                     "text", "text", "jsonb", "bool", "text", "text", "text", "int2", "text", "text", "text"]
            array_cols = {27, 31}  # review_reasons, unverified_reasons: arrays of text per row
            params = []
            selects = []
            for i, (col, t) in enumerate(zip(cols, types)):
                if i in array_cols:
                    params.append([json.dumps(list(v)) for v in col])
                    selects.append(f"ARRAY(SELECT jsonb_array_elements_text(u.c{i}::jsonb))")
                    types[i] = "text"
                else:
                    params.append(list(col))
                    selects.append(f"u.c{i}")
            unnest = ", ".join(f"${i + 1}::{t}[]" for i, t in enumerate(types))
            names = ", ".join(f"c{i}" for i in range(len(types)))
            for r in await conn.fetch(
                f"""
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
                SELECT {", ".join(selects)}
                FROM UNNEST({unnest}) AS u({names})
                ON CONFLICT (fact_key, value_normalized) DO NOTHING
                RETURNING observation_id, fact_key, value_normalized
                """,
                *params,
            ):
                returned[(r["fact_key"], Decimal(r["value_normalized"]))] = r["observation_id"]
        for p in to_insert:
            obs_id = returned.get((p["key"], Decimal(p["fact"].value_normalized)))
            if obs_id is None:
                duplicates += 1
                continue
            inserted += 1
            fact = p["fact"]
            grain = candidate_slice(fact) if formula_reports_by_slice else None
            if grain is not None and p["counterparty_id"] is None:
                obs_ids_by_slice.setdefault((p["entity_id"], grain), {}).setdefault(
                    (p["code"], fact.value_normalized), obs_id)
        if disagreements_existing:
            await conn.executemany(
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
                [(oid,) for oid in disagreements_existing],
            )

        touched_keys = sorted({p["key"] for p in to_insert})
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
                touched_keys,
            ) or 0)

        if formula_reports_by_slice:
            for (ent_name, ent_type, grain), rep in formula_reports_by_slice.items():
                if not rep.evaluations or not ent_name or not ent_name.strip():
                    continue
                eid = entity_cache.get((ent_name.strip().lower(), ent_type))
                if eid is None:
                    eid = await resolve_entity(conn, embedder, ent_name, entity_type=ent_type)
                await persist_formula_evaluations(
                    conn,
                    eid,
                    grain.start,
                    grain.end,
                    grain.granularity,
                    rep.evaluations,
                    observation_id_by_metric={
                        ev.target_metric_code: obs_id
                        for ev in rep.evaluations
                        if (obs_id := obs_ids_by_slice.get((eid, grain), {}).get(
                            (ev.target_metric_code, ev.actual_value))) is not None
                    },
                    triggered_retry=triggered_retry,
                )

        for tbl, extraction_id, math_ok in tables or []:
            if not tbl.entity_name or not tbl.entity_name.strip():
                continue
            entity_id = entity_cache[(tbl.entity_name.strip().lower(), _type_for(facts, tbl.entity_name))]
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
            await conn.executemany(
                """
                INSERT INTO core.line_item_rows (
                    table_id, row_index, line_label, metric_id,
                    counterparty_entity_id, is_total_row, values_json,
                    row_total, footnote_refs
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, NULL, $8)
                """,
                [
                    (
                        table_id, r_idx, row.label,
                        metric_cache[(row.metric_code, row.label.strip().lower())][0] if row.metric_code else None,
                        entity_cache[(row.counterparty_name.strip().lower(), "recipient")]
                        if row.counterparty_name and row.counterparty_name.strip() else None,
                        row.is_total, json.dumps(row.cells), row.footnote_refs,
                    )
                    for r_idx, row in enumerate(tbl.rows)
                ],
            )

    if timings is not None:
        timings["resolve_ms"] = round(resolve_ms, 1)
        timings["embed_ms"] = round(embed_ms, 1)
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


def _norm(name: str) -> str:
    clean = name.strip()
    return normalize_name(clean) or _fallback_normalize_name(clean)


def _type_for(facts: list[tuple[CandidateFact, UUID]], name: str) -> str:
    key = name.strip().lower()
    for f, _ in facts:
        if f.entity_name.strip().lower() == key:
            return f.entity_type or "unknown"
    return "unknown"
