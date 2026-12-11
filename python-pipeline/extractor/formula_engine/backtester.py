from __future__ import annotations

from collections import defaultdict
from datetime import date
from decimal import Decimal
from typing import Any
from uuid import UUID

import asyncpg

from extractor.formula_engine.evaluator import FormulaEvaluationError, SafeFormulaEvaluator


def is_within_tolerance(
    expected: Decimal,
    actual: Decimal,
    tolerance_rel: float,
    tolerance_abs: float,
) -> tuple[bool, Decimal, float]:
    abs_diff = abs(expected - actual)
    denom = max(abs(expected), abs(actual))
    rel_diff = float(abs_diff / denom) if denom > 0 else (0.0 if abs_diff == 0 else 1.0)
    allowed = max(Decimal(str(tolerance_abs)), Decimal(str(tolerance_rel)) * denom)
    return abs_diff <= allowed, abs_diff, rel_diff


async def _load_scoped_observations(
    conn: asyncpg.Connection,
    scope_type: str,
    scope_value: str | None,
    metric_codes: list[str] | None = None,
) -> list[asyncpg.Record]:
    """Observations a back-test needs: only the metrics the formula uses (not the whole ledger)."""
    query = """
        SELECT
            o.observation_id,
            o.entity_id,
            e.canonical_name AS entity_name,
            e.entity_type,
            m.canonical_code AS metric_code,
            o.value_normalized,
            o.period_start,
            o.period_end,
            o.period_granularity,
            COALESCE(o.currency, '') AS currency
        FROM core.metric_observations o
        JOIN core.entities e ON e.entity_id = o.entity_id
        JOIN core.metric_definitions m ON m.metric_id = o.metric_id
        WHERE 1=1
    """
    params: list[Any] = []
    if scope_type == "entity_type" and scope_value:
        params.append(scope_value)
        query += f" AND e.entity_type = ${len(params)}"
    elif scope_type == "entity" and scope_value:
        params.append(scope_value)
        query += f" AND (e.canonical_name = ${len(params)} OR e.entity_id::text = ${len(params)})"

    if metric_codes is not None:
        params.append(sorted(set(metric_codes)))
        query += f" AND m.canonical_code = ANY(${len(params)}::text[])"
    # Buckets retain the last value for a code. Use ledger order and stable
    # tie-breaks so replayed rows with new UUIDs choose the same value.
    query += """ ORDER BY e.canonical_name, o.period_end, o.period_start,
        o.period_granularity, o.currency, m.canonical_code, o.created_at,
        o.scope, o.scope_name, o.source_page, o.value_normalized"""
    return await conn.fetch(query, *params)


async def backtest_formula(
    conn: asyncpg.Connection,
    formula_id: UUID,
    min_samples: int = 3,
    min_pass_rate: float = 0.95,
) -> dict[str, Any]:
    formula = await conn.fetchrow(
        "SELECT * FROM core.metric_formulas WHERE formula_id = $1",
        formula_id,
    )
    if not formula:
        raise ValueError(f"Formula {formula_id} not found")

    target_code: str = formula["target_metric_code"]
    expression: str = formula["expression"]
    input_codes: list[str] = list(formula["input_metric_codes"])
    scope_type: str = formula["scope_type"]
    scope_value: str | None = formula["scope_value"]
    period_alignment: str = formula["period_alignment"]
    tol_rel: float = float(formula["tolerance_rel"])
    tol_abs: float = float(formula["tolerance_abs"])
    current_status: str = formula["status"]
    supersedes_id: UUID | None = formula["supersedes_formula_id"]

    needed = [target_code] + [c[:-5] if c.endswith("_prev") else c for c in input_codes]
    rows = await _load_scoped_observations(conn, scope_type, scope_value, needed)

    sample_count = 0
    pass_count = 0
    failures: list[dict[str, Any]] = []

    if period_alignment == "same_period":
        slices: dict[tuple[UUID, date, date, str, str], dict[str, Decimal]] = defaultdict(dict)
        for r in rows:
            key = (
                r["entity_id"],
                r["period_start"],
                r["period_end"],
                r["period_granularity"],
                r["currency"],
            )
            slices[key][r["metric_code"]] = Decimal(str(r["value_normalized"]))

        for key, metric_map in slices.items():
            if target_code not in metric_map or not all(c in metric_map for c in input_codes):
                continue
            try:
                expected = SafeFormulaEvaluator.evaluate(expression, metric_map)
            except FormulaEvaluationError:
                continue
            actual = metric_map[target_code]
            sample_count += 1
            passed, abs_diff, rel_diff = is_within_tolerance(expected, actual, tol_rel, tol_abs)
            if passed:
                pass_count += 1
            else:
                failures.append(
                    {
                        "entity_id": str(key[0]),
                        "period_start": str(key[1]),
                        "period_end": str(key[2]),
                        "currency": key[4],
                        "expected": str(expected),
                        "actual": str(actual),
                        "abs_diff": str(abs_diff),
                        "rel_diff": rel_diff,
                    }
                )

    elif period_alignment == "ytd_sum_of_quarters":
        annual_slices: dict[tuple[UUID, date, date, str], dict[str, Decimal]] = defaultdict(dict)
        quarterly_rows: dict[tuple[UUID, str, str], list[tuple[date, date, Decimal]]] = defaultdict(list)

        for r in rows:
            if r["period_granularity"] == "year":
                annual_slices[(r["entity_id"], r["period_start"], r["period_end"], r["currency"])][
                    r["metric_code"]
                ] = Decimal(str(r["value_normalized"]))
            elif r["period_granularity"] == "quarter":
                quarterly_rows[(r["entity_id"], r["metric_code"], r["currency"])].append(
                    (r["period_start"], r["period_end"], Decimal(str(r["value_normalized"])))
                )

        for (entity_id, p_start, p_end, cur), annual_map in annual_slices.items():
            if target_code not in annual_map:
                continue
            q_sums: dict[str, Decimal] = {}
            all_present = True
            for code in input_codes:
                matching_qs = [
                    val
                    for qs, qe, val in quarterly_rows.get((entity_id, code, cur), [])
                    if qs >= p_start and qe <= p_end
                ]
                if not matching_qs:
                    all_present = False
                    break
                q_sums[code] = sum(matching_qs, Decimal("0"))
            if not all_present:
                continue
            try:
                expected = SafeFormulaEvaluator.evaluate(expression, q_sums)
            except FormulaEvaluationError:
                continue
            actual = annual_map[target_code]
            sample_count += 1
            passed, abs_diff, rel_diff = is_within_tolerance(expected, actual, tol_rel, tol_abs)
            if passed:
                pass_count += 1
            else:
                failures.append(
                    {
                        "entity_id": str(entity_id),
                        "period_start": str(p_start),
                        "period_end": str(p_end),
                        "currency": cur,
                        "expected": str(expected),
                        "actual": str(actual),
                    }
                )

    elif period_alignment == "prior_period_delta":
        by_entity_gran: dict[tuple[UUID, str, str], list[tuple[date, date, dict[str, Decimal]]]] = defaultdict(list)
        period_buckets: dict[tuple[UUID, date, date, str, str], dict[str, Decimal]] = defaultdict(dict)
        for r in rows:
            period_buckets[
                (r["entity_id"], r["period_start"], r["period_end"], r["period_granularity"], r["currency"])
            ][r["metric_code"]] = Decimal(str(r["value_normalized"]))
        for (eid, ps, pe, gran, cur), mmap in sorted(period_buckets.items(), key=lambda x: x[0][2]):
            by_entity_gran[(eid, gran, cur)].append((ps, pe, mmap))

        for (eid, gran, cur), ordered in by_entity_gran.items():
            for idx in range(1, len(ordered)):
                prev_map = ordered[idx - 1][2]
                ps, pe, curr_map = ordered[idx]
                if target_code not in curr_map:
                    continue
                eval_vars: dict[str, Decimal] = {}
                for c in input_codes:
                    if c.endswith("_prev"):
                        base = c[:-5]
                        if base in prev_map:
                            eval_vars[c] = prev_map[base]
                    elif c in curr_map:
                        eval_vars[c] = curr_map[c]
                if not all(c in eval_vars for c in input_codes):
                    continue
                try:
                    expected = SafeFormulaEvaluator.evaluate(expression, eval_vars)
                except FormulaEvaluationError:
                    continue
                actual = curr_map[target_code]
                sample_count += 1
                passed, abs_diff, rel_diff = is_within_tolerance(expected, actual, tol_rel, tol_abs)
                if passed:
                    pass_count += 1
                else:
                    failures.append(
                        {
                            "entity_id": str(eid),
                            "period_start": str(ps),
                            "period_end": str(pe),
                            "expected": str(expected),
                            "actual": str(actual),
                        }
                    )

    pass_rate = (pass_count / sample_count) if sample_count > 0 else 0.0

    # Respect human overrides and manual deprecation
    new_status = current_status
    superseded_old = False
    if current_status not in ("overridden", "deprecated"):
        if sample_count >= min_samples and pass_rate >= min_pass_rate:
            new_status = "active"
        elif sample_count >= min_samples and pass_rate < min_pass_rate:
            new_status = "rejected"
        else:
            new_status = "candidate"

    await conn.execute(
        """
        UPDATE core.metric_formulas
        SET status = $2,
            backtest_sample_count = $3,
            backtest_pass_count = $4,
            backtest_pass_rate = $5,
            last_backtested_at = now(),
            updated_at = now()
        WHERE formula_id = $1
        """,
        formula_id,
        new_status,
        sample_count,
        pass_count,
        pass_rate,
    )

    # Supersede older non-overridden formula when refined version auto-promotes
    if new_status == "active" and supersedes_id is not None:
        res = await conn.execute(
            """
            UPDATE core.metric_formulas
            SET status = 'deprecated', updated_at = now()
            WHERE formula_id = $1 AND status = 'active'
            """,
            supersedes_id,
        )
        superseded_old = res.endswith("1")

    return {
        "formula_id": str(formula_id),
        "previous_status": current_status,
        "status": new_status,
        "sample_count": sample_count,
        "pass_count": pass_count,
        "pass_rate": pass_rate,
        "superseded_previous": superseded_old,
        "failures": failures[:10],
    }


async def backtest_all_candidates(
    conn: asyncpg.Connection,
    min_samples: int = 3,
    min_pass_rate: float = 0.95,
) -> dict[str, int]:
    candidates = await conn.fetch(
        "SELECT formula_id FROM core.metric_formulas WHERE status = 'candidate' ORDER BY created_at ASC"
    )
    promoted = 0
    superseded = 0
    for row in candidates:
        res = await backtest_formula(
            conn, row["formula_id"], min_samples=min_samples, min_pass_rate=min_pass_rate
        )
        if res["status"] == "active":
            promoted += 1
        if res["superseded_previous"]:
            superseded += 1
    return {"checked": len(candidates), "promoted": promoted, "superseded": superseded}
