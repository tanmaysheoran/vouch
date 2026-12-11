from __future__ import annotations

import json
import logging
import time
from collections import Counter
from typing import Any, Literal
from uuid import UUID

import asyncpg
from pydantic import BaseModel, Field

from extractor.formula_engine.backtester import backtest_all_candidates, backtest_formula, is_within_tolerance
from extractor.formula_engine.evaluator import FormulaEvaluationError, FormulaSyntaxError, SafeFormulaEvaluator
from extractor.formula_engine.observations import SLICE_COLUMNS, observation_groups, observation_slice

logger = logging.getLogger(__name__)
FORMULA_DISCOVERY_LOCK = 42002
MAX_CONTEXT_METRICS = 180
MAX_CONTEXT_FORMULAS = 40
MAX_SAMPLE_SLICES = 24
MAX_METRICS_PER_SLICE = 34
MAX_CANDIDATE_SLICES = MAX_SAMPLE_SLICES * 6
MAX_SUPPORTED_IDENTITIES = 12

# These are ordinary same-period accounting checks to look for up front. Their
# evidence helps the model find identities even when they span many sample rows.
ACCOUNTING_IDENTITIES = (
    ("gross_profit", "revenue - abs(cost_of_revenue)"),
    ("operating_income", "gross_profit - abs(operating_expenses)"),
    ("net_income", "profit_before_tax - abs(tax_expense)"),
    ("net_income", "profit_attributable_to_equity_holders + profit_attributable_to_noncontrolling_interests"),
    ("total_assets", "total_liabilities + total_equity"),
    ("total_liabilities_and_equity", "total_liabilities + total_equity"),
    ("total_equity_and_liabilities", "total_liabilities + total_equity"),
    ("total_net_assets", "total_assets - total_liabilities"),
    ("total_assets", "total_current_assets + total_non_current_assets"),
    ("total_liabilities", "total_current_liabilities + total_non_current_liabilities"),
    ("net_change_in_cash", "operating_cash_flow + investing_cash_flow + financing_cash_flow"),
    ("net_change_in_fiduciary_net_position", "total_additions - total_deductions"),
)


class ProposedFormula(BaseModel):
    name: str
    target_metric_code: str
    expression: str
    scope_type: Literal["global", "entity_type", "entity"] = "global"
    scope_value: str | None = None
    period_alignment: Literal[
        "same_period", "prior_period_delta", "ytd_sum_of_quarters"
    ] = "same_period"
    refines_formula_id: str | None = None
    rationale: str = ""


class FormulaDiscoveryResponse(BaseModel):
    formulas: list[ProposedFormula] = Field(default_factory=list)


async def _supported_identities(conn, min_samples: int) -> tuple[list[dict[str, Any]], set[str]]:
    """Count support over the full ledger, streaming only the fixed identity vocabulary."""
    identities = [(target, expr, {target, *SafeFormulaEvaluator.parse_and_validate(expr)})
                  for target, expr in ACCOUNTING_IDENTITIES]
    codes = sorted({code for _, _, needed in identities for code in needed})
    complete, passing = Counter(), Counter()
    period_outcomes = {}
    current_period = current_slice = None
    values = {}

    def finish_slice():
        for i, (target, expr, needed) in enumerate(identities):
            if needed <= values.keys():
                try:
                    expected = SafeFormulaEvaluator.evaluate(expr, values)
                except FormulaEvaluationError:
                    continue
                passed, _, _ = is_within_tolerance(expected, values[target], 0.005, 1.0)
                period_outcomes[i] = period_outcomes.get(i, True) and passed

    query = observation_groups("m.canonical_code = ANY($1::text[])")
    async for row in conn.cursor(query + f" ORDER BY entity_id, {SLICE_COLUMNS}, metric_code",
                                 codes, prefetch=256):
        grain = observation_slice(row)
        key = (row["entity_id"], grain)
        period = (row["entity_id"], grain.period)
        if key != current_slice:
            finish_slice()
            values.clear()
            current_slice = key
        if period != current_period:
            complete.update(period_outcomes.keys())
            passing.update(i for i, passed in period_outcomes.items() if passed)
            period_outcomes.clear()
            current_period = period
        if row["value_normalized"] is not None:
            values[row["metric_code"]] = row["value_normalized"]
    finish_slice()
    complete.update(period_outcomes.keys())
    passing.update(i for i, passed in period_outcomes.items() if passed)

    hints = [({
        "target_metric_code": target, "expression": expr,
        "complete_slices": complete[i], "passing_slices": passing[i],
    }, needed) for i, (target, expr, needed) in enumerate(identities) if passing[i] >= min_samples]
    selected = sorted(hints, key=lambda h: (-h[0]["passing_slices"], h[0]["target_metric_code"],
                                            h[0]["expression"]))[:MAX_SUPPORTED_IDENTITIES]
    return [hint for hint, _ in selected], {code for _, codes in selected for code in codes}


def _sample_observations(rows, support, min_samples: int) -> list[dict[str, Any]]:
    available = {
        (row["entity_name"], row["entity_type"], observation_slice(row)):
        {code: float(value) for code, value in zip(row["codes"], row["values"])}
        for row in rows
    }
    shown = Counter()
    shown_by_entity = Counter()
    sample = []
    while available and len(sample) < MAX_SAMPLE_SLICES:
        # First give comparable codes repeated examples, then favor distinct entity/period rows.
        # A single dense issuer's latest period cannot consume the entire input budget.
        def priority(key):
            metrics = available[key]
            new_support = sum(
                (2 if support[c] >= min_samples else 1) for c in metrics if shown[c] < min_samples
            )
            return (-new_support / (1 + shown_by_entity[key[0]] / 2), key)

        key = min(available, key=priority)
        metrics = available.pop(key)
        shown.update(metrics.keys())
        shown_by_entity[key[0]] += 1
        entity, entity_type, grain = key
        sample.append({
            "entity": entity, "entity_type": entity_type, "period_start": grain.start.isoformat(),
            "period_end": grain.end.isoformat(), "period_granularity": grain.granularity,
            "currency": grain.currency, "scope": grain.scope, "scope_name": grain.scope_name,
            "unit": grain.unit, "value_type": grain.value_type, "metrics": metrics,
        })
    return sample


async def _build_discovery_context(conn: asyncpg.Connection, min_samples: int) -> dict[str, Any]:
    existing_formulas = await conn.fetch(
        """
        SELECT formula_id::text, name, target_metric_code, expression, status, version,
               scope_type, COALESCE(scope_value, '') AS scope_value, period_alignment
        FROM core.metric_formulas
        WHERE status IN ('active', 'overridden', 'candidate')
        ORDER BY CASE WHEN status = 'candidate' THEN 1 ELSE 0 END,
                 target_metric_code, expression, scope_type, scope_value, period_alignment, version DESC, name
        LIMIT $1
        """, MAX_CONTEXT_FORMULAS,
    )
    async with conn.transaction():
        hints, hint_codes = await _supported_identities(conn, min_samples)
        # Rank codes against all comparable independent periods, not an arbitrary prefix of rows.
        metrics = await conn.fetch(
            f"""
            WITH grouped AS ({observation_groups()}), comparable AS (
                SELECT *, count(*) OVER (PARTITION BY entity_id, {SLICE_COLUMNS}) AS width
                FROM grouped WHERE value_normalized IS NOT NULL
            ), support AS (
                SELECT metric_code, count(DISTINCT (entity_id, period_start, period_end,
                    period_granularity)) AS comparable_slices,
                    count(DISTINCT entity_type) AS entity_types, count(DISTINCT entity_id) AS entities
                FROM comparable WHERE width >= 2 GROUP BY metric_code
            )
            SELECT m.canonical_code, m.display_name, m.category, m.value_type, s.comparable_slices
            FROM support s JOIN core.metric_definitions m ON m.canonical_code = s.metric_code
            ORDER BY (s.metric_code = ANY($1::text[])) DESC, (s.comparable_slices >= $2) DESC,
                s.entity_types DESC, s.entities DESC, s.comparable_slices DESC, s.metric_code
            LIMIT $3
            """, sorted(hint_codes), min_samples, MAX_CONTEXT_METRICS,
        )
        support = {m["canonical_code"]: m["comparable_slices"] for m in metrics}
        # Bound slices and cells before transfer. Interleave entities so a dense report
        # cannot crowd out the whole candidate pool.
        rows = await conn.fetch(
            f"""
            WITH grouped AS ({observation_groups('m.canonical_code = ANY($1::text[])')}), cells AS (
                SELECT grouped.*, ranked.position,
                    row_number() OVER (PARTITION BY entity_id, {SLICE_COLUMNS}
                                       ORDER BY ranked.position) AS cell_number
                FROM grouped JOIN unnest($1::text[]) WITH ORDINALITY AS ranked(code, position)
                    ON grouped.metric_code = ranked.code
                WHERE value_normalized IS NOT NULL
            ), slices AS (
                SELECT entity_id, entity_name, entity_type, {SLICE_COLUMNS},
                       array_agg(metric_code ORDER BY position) AS codes,
                       array_agg(value_normalized ORDER BY position) AS values,
                       count(*) AS width, min(position) AS best_rank
                FROM cells WHERE cell_number <= $2
                GROUP BY entity_id, entity_name, entity_type, {SLICE_COLUMNS}
                HAVING count(*) >= 2
            ), diversified AS (
                SELECT *, row_number() OVER (PARTITION BY entity_id ORDER BY width DESC,
                    best_rank, {SLICE_COLUMNS}) AS entity_slot FROM slices
            )
            SELECT * FROM diversified ORDER BY entity_slot, width DESC, best_rank,
                entity_name, {SLICE_COLUMNS} LIMIT $3
            """, list(support), MAX_METRICS_PER_SLICE, MAX_CANDIDATE_SLICES,
        )
    sample_matrix = _sample_observations(rows, support, min_samples)
    shown = {c for s_ in sample_matrix for c in s_["metrics"]} | hint_codes
    return {
        "metrics": sorted((dict(m) for m in metrics if m["canonical_code"] in shown),
                          key=lambda m: m["canonical_code"]),
        "existing_formulas": [dict(f) for f in existing_formulas],
        "min_backtest_samples": min_samples,
        "supported_identities": hints,
        "sample_observations": sample_matrix,
    }


async def discover_and_evolve_formulas(
    conn: asyncpg.Connection,
    llm_client: Any,
    trigger_reason: str = "new_metrics",
    new_metrics_detected: list[str] | None = None,
    min_samples: int = 3,
    min_pass_rate: float = 0.95,
    timings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t_wait = time.perf_counter()
    await conn.execute("SELECT pg_advisory_lock($1)", FORMULA_DISCOVERY_LOCK)
    t_locked = time.perf_counter()
    try:
        return await _discover_and_evolve_formulas_locked(
            conn=conn,
            llm_client=llm_client,
            trigger_reason=trigger_reason,
            new_metrics_detected=new_metrics_detected,
            min_samples=min_samples,
            min_pass_rate=min_pass_rate,
            timings=timings,
        )
    finally:
        await conn.execute("SELECT pg_advisory_unlock($1)", FORMULA_DISCOVERY_LOCK)
        if timings is not None:
            timings["lock_wait_ms"] = _ms(t_locked - t_wait)
            timings["lock_held_ms"] = _ms(time.perf_counter() - t_locked)


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


async def _discover_and_evolve_formulas_locked(
    conn: asyncpg.Connection,
    llm_client: Any,
    trigger_reason: str = "new_metrics",
    new_metrics_detected: list[str] | None = None,
    min_samples: int = 3,
    min_pass_rate: float = 0.95,
    timings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if timings is None:
        timings = {}
    timings.setdefault("backtest_ms", 0.0)
    new_metrics = list(new_metrics_detected or [])
    t0 = time.perf_counter()
    context = await _build_discovery_context(conn, min_samples)
    timings["context_ms"] = _ms(time.perf_counter() - t0)
    known_codes = {m["canonical_code"] for m in context["metrics"]}

    if len(known_codes) < 2 or not context["sample_observations"]:
        t0 = time.perf_counter()
        cand_stats = await backtest_all_candidates(
            conn, min_samples=min_samples, min_pass_rate=min_pass_rate
        )
        timings["backtest_ms"] = round(timings["backtest_ms"] + _ms(time.perf_counter() - t0), 1)
        await conn.execute(
            "INSERT INTO staging.formula_discovery_runs (trigger_reason, new_metrics_detected, status) "
            "VALUES ($1, $2, 'skipped')",
            trigger_reason, new_metrics,
        )
        return {
            "candidates_proposed": 0,
            "formulas_promoted": cand_stats["promoted"],
            "formulas_superseded": cand_stats["superseded"],
            "skipped": "insufficient_metrics_or_observations",
        }

    # First re-test existing candidates on newly landed data
    t0 = time.perf_counter()
    cand_stats = await backtest_all_candidates(
        conn, min_samples=min_samples, min_pass_rate=min_pass_rate
    )
    timings["backtest_ms"] = round(timings["backtest_ms"] + _ms(time.perf_counter() - t0), 1)
    promoted_total = cand_stats["promoted"]
    superseded_total = cand_stats["superseded"]

    t0 = time.perf_counter()
    try:
        proposal_resp, usage = await llm_client.infer_formulas(context)
        timings["llm_ms"] = _ms(time.perf_counter() - t0)
    except Exception as exc:
        timings["llm_ms"] = _ms(time.perf_counter() - t0)
        logger.exception("Formula discovery LLM call failed: %s", exc)
        await conn.execute(
            """
            INSERT INTO staging.formula_discovery_runs (
                trigger_reason, new_metrics_detected, status, error_log
            ) VALUES ($1, $2, 'failed', $3)
            """,
            trigger_reason,
            new_metrics,
            str(exc),
        )
        return {
            "candidates_proposed": 0,
            "formulas_promoted": promoted_total,
            "formulas_superseded": superseded_total,
            "error": str(exc),
        }

    existing_sig_rows = await conn.fetch(
        """
        SELECT target_metric_code, expression, scope_type, COALESCE(scope_value, '') AS sv, period_alignment, status
        FROM core.metric_formulas
        WHERE status IN ('candidate', 'active', 'overridden', 'rejected')
        """
    )
    existing_sigs = {
        (
            r["target_metric_code"],
            r["expression"].replace(" ", ""),
            r["scope_type"],
            r["sv"],
            r["period_alignment"],
        )
        for r in existing_sig_rows
    }

    proposed_count = 0
    proposed_ids: list[str] = []

    for prop in proposal_resp.formulas:
        if prop.target_metric_code not in known_codes:
            continue
        try:
            input_codes = SafeFormulaEvaluator.parse_and_validate(prop.expression)
        except FormulaSyntaxError as exc:
            logger.warning("Skipping unsafe proposed formula '%s': %s", prop.expression, exc)
            continue

        if not input_codes or prop.target_metric_code in input_codes:
            continue
        inputs = [
            code[:-5] if prop.period_alignment == "prior_period_delta" and code.endswith("_prev") else code
            for code in input_codes
        ]
        if not all(code in known_codes for code in inputs):
            continue

        sig = (
            prop.target_metric_code,
            prop.expression.replace(" ", ""),
            prop.scope_type,
            prop.scope_value or "",
            prop.period_alignment,
        )
        if sig in existing_sigs:
            continue
        existing_sigs.add(sig)

        supersedes_uuid: UUID | None = None
        next_version = 1
        if prop.refines_formula_id:
            try:
                cand_uuid = UUID(prop.refines_formula_id)
                prev = await conn.fetchrow(
                    "SELECT formula_id, status, version FROM core.metric_formulas WHERE formula_id = $1",
                    cand_uuid,
                )
                # Respect human overrides: never supersede or refine an overridden formula
                if prev and prev["status"] == "overridden":
                    continue
                if prev:
                    supersedes_uuid = prev["formula_id"]
                    next_version = int(prev["version"]) + 1
            except ValueError:
                supersedes_uuid = None

        formula_id: UUID = await conn.fetchval(
            """
            INSERT INTO core.metric_formulas (
                name, target_metric_code, expression, input_metric_codes,
                scope_type, scope_value, period_alignment, status, origin,
                version, supersedes_formula_id, rationale
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, 'candidate', 'ai_inferred', $8, $9, $10)
            RETURNING formula_id
            """,
            prop.name,
            prop.target_metric_code,
            prop.expression,
            input_codes,
            prop.scope_type,
            prop.scope_value,
            prop.period_alignment,
            next_version,
            supersedes_uuid,
            prop.rationale,
        )
        proposed_count += 1
        proposed_ids.append(str(formula_id))

        t0 = time.perf_counter()
        bt = await backtest_formula(
            conn, formula_id, min_samples=min_samples, min_pass_rate=min_pass_rate
        )
        timings["backtest_ms"] = round(timings["backtest_ms"] + _ms(time.perf_counter() - t0), 1)
        if bt["status"] == "active":
            promoted_total += 1
        if bt["superseded_previous"]:
            superseded_total += 1

    await conn.execute(
        """
        INSERT INTO staging.formula_discovery_runs (
            trigger_reason, new_metrics_detected, candidates_proposed,
            formulas_promoted, formulas_superseded, model_used, cost_usd, status,
            prompt_tokens, completion_tokens
        ) VALUES ($1, $2, $3, $4, $5, $6, $7, 'completed', $8, $9)
        """,
        trigger_reason,
        new_metrics,
        proposed_count,
        promoted_total,
        superseded_total,
        usage.get("model_used"),
        usage.get("cost_usd", 0.0),
        int(usage.get("prompt_tokens", 0) or 0),
        int(usage.get("completion_tokens", 0) or 0),
    )

    return {
        "candidates_proposed": proposed_count,
        "proposed_formula_ids": proposed_ids,
        "formulas_promoted": promoted_total,
        "formulas_superseded": superseded_total,
        "context_snapshot": json.dumps({"metric_count": len(known_codes)}),
    }
