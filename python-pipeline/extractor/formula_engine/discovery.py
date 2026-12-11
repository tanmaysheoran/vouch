from __future__ import annotations

import json
import logging
import time
from typing import Any, Literal
from uuid import UUID

import asyncpg
from pydantic import BaseModel, Field

from extractor.formula_engine.backtester import backtest_all_candidates, backtest_formula
from extractor.formula_engine.evaluator import FormulaSyntaxError, SafeFormulaEvaluator

logger = logging.getLogger(__name__)
MAX_CONTEXT_METRICS = 300
MAX_CONTEXT_FORMULAS = 100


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


async def _build_discovery_context(conn: asyncpg.Connection) -> dict[str, Any]:
    metrics = await conn.fetch(
        """
        SELECT canonical_code, display_name, category, value_type
        FROM core.metric_definitions
        ORDER BY canonical_code
        """
    )
    existing_formulas = await conn.fetch(
        """
        SELECT formula_id::text, name, target_metric_code, expression, status, version
        FROM core.metric_formulas
        WHERE status IN ('active', 'overridden', 'candidate')
        ORDER BY created_at DESC, formula_id
        """
    )
    obs_rows = await conn.fetch(
        """
        SELECT
            e.canonical_name AS entity_name,
            e.entity_type,
            o.period_start::text,
            o.period_end::text,
            o.period_granularity,
            COALESCE(o.currency, '') AS currency,
            m.canonical_code,
            o.value_normalized
        FROM core.metric_observations o
        JOIN core.entities e ON e.entity_id = o.entity_id
        JOIN core.metric_definitions m ON m.metric_id = o.metric_id
        WHERE o.counterparty_entity_id IS NULL
        ORDER BY o.period_end DESC, e.canonical_name, m.canonical_code, o.observation_id
        LIMIT 500
        """
    )

    slices: dict[tuple[str, str, str, str, str], dict[str, float]] = {}
    for r in obs_rows:
        key = (
            r["entity_name"],
            r["entity_type"],
            r["period_start"],
            r["period_end"],
            r["currency"],
        )
        slices.setdefault(key, {})[r["canonical_code"]] = float(r["value_normalized"])

    ordered_slices = sorted(slices.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    sample_matrix = [
        {
            "entity": k[0],
            "entity_type": k[1],
            "period_start": k[2],
            "period_end": k[3],
            "currency": k[4],
            "metrics": v,
        }
        for k, v in ordered_slices[:40]
        if len(v) >= 2
    ] or [
        {
            "entity": k[0],
            "entity_type": k[1],
            "period_start": k[2],
            "period_end": k[3],
            "currency": k[4],
            "metrics": v,
        }
        for k, v in ordered_slices[:25]
    ]

    # Bounded: the metrics the sample shows and the existing formulas use, not every code in the
    # ledger (the full list grew with the ledger and was most of discovery's prompt).
    shown = {c for s_ in sample_matrix for c in s_["metrics"]}
    formula_codes = {f["target_metric_code"] for f in existing_formulas}
    wanted = shown | formula_codes
    return {
        "metrics": [dict(m) for m in metrics if m["canonical_code"] in wanted][:MAX_CONTEXT_METRICS],
        "existing_formulas": [dict(f) for f in existing_formulas][:MAX_CONTEXT_FORMULAS],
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
    await conn.execute("SELECT pg_advisory_lock(42002)")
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
        await conn.execute("SELECT pg_advisory_unlock(42002)")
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
    context = await _build_discovery_context(conn)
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
        if not all(code in known_codes for code in input_codes):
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
