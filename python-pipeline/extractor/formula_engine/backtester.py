from __future__ import annotations

from collections import defaultdict
from datetime import timedelta
from decimal import Decimal
from typing import Any
from uuid import UUID

import asyncpg

from extractor.formula_engine.evaluator import FormulaEvaluationError, SafeFormulaEvaluator
from extractor.formula_engine.observations import ObservationSlice, observation_groups, observation_slice

BACKTEST_GRAIN_VERSION = 1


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
    filters = []
    params: list[Any] = []
    if scope_type == "entity_type" and scope_value:
        params.append(scope_value)
        filters.append(f"e.entity_type = ${len(params)}")
    elif scope_type == "entity" and scope_value:
        params.append(scope_value)
        filters.append(f"(e.canonical_name = ${len(params)} OR e.entity_id::text = ${len(params)})")

    if metric_codes is not None:
        params.append(sorted(set(metric_codes)))
        filters.append(f"m.canonical_code = ANY(${len(params)}::text[])")
    query = observation_groups(" AND ".join(filters) or "TRUE")
    return await conn.fetch(query + " ORDER BY entity_name, period_end, period_start, metric_code", *params)


def _aligned_values(rows, alignment: str, inputs: list[str]):
    buckets: dict[tuple[UUID, ObservationSlice], dict[str, Decimal]] = defaultdict(dict)
    for row in rows:
        values = buckets[(row["entity_id"], observation_slice(row))]
        if row["value_normalized"] is not None:
            values[row["metric_code"]] = row["value_normalized"]

    if alignment == "same_period":
        for (entity, grain), values in buckets.items():
            yield entity, grain, values, values
        return

    series = defaultdict(list)
    for (entity, grain), values in buckets.items():
        scope = (grain.currency, grain.scope, grain.scope_name, grain.unit, grain.value_type)
        series[(entity, scope)].append((grain, values))
    for (entity, _), points in series.items():
        if alignment == "prior_period_delta":
            by_granularity = defaultdict(list)
            for grain, values in points:
                by_granularity[grain.granularity].append((grain, values))
            for periods in by_granularity.values():
                periods.sort(key=lambda item: (item[0].end, item[0].start))
                end_counts = defaultdict(int)
                for grain, _ in periods:
                    end_counts[grain.end] += 1
                for (prior, before), (current, values) in zip(periods, periods[1:]):
                    if prior.end >= current.start or end_counts[prior.end] > 1 or end_counts[current.end] > 1:
                        continue
                    variables = {
                        code: before[code[:-5]] if code.endswith("_prev") else values[code]
                        for code in inputs
                        if (code[:-5] in before if code.endswith("_prev") else code in values)
                    }
                    yield entity, current, values, variables
        elif alignment == "ytd_sum_of_quarters":
            quarters = sorted((g, v) for g, v in points if g.granularity == "quarter")
            for grain, annual in points:
                if grain.granularity != "year":
                    continue
                overlapping = [(q, v) for q, v in quarters if q.start <= grain.end and q.end >= grain.start]
                if (len(overlapping) != 4 or overlapping[0][0].start != grain.start
                    or overlapping[-1][0].end != grain.end
                    or any(a[0].end + timedelta(days=1) != b[0].start
                           for a, b in zip(overlapping, overlapping[1:]))):
                    continue
                sums = {
                    code: sum(values[code] for _, values in overlapping)
                    for code in inputs if all(code in values for _, values in overlapping)
                }
                yield entity, grain, annual, sums


async def backtest_formula(
    conn: asyncpg.Connection,
    formula_id: UUID,
    min_samples: int = 3,
    min_pass_rate: float = 0.95,
) -> dict[str, Any]:
    async with conn.transaction():
        return await _backtest_formula(conn, formula_id, min_samples, min_pass_rate)


async def _backtest_formula(
    conn: asyncpg.Connection, formula_id: UUID, min_samples: int, min_pass_rate: float,
) -> dict[str, Any]:
    formula = await conn.fetchrow(
        "SELECT * FROM core.metric_formulas WHERE formula_id = $1 FOR UPDATE",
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

    needed = [target_code] + [
        c[:-5] if period_alignment == "prior_period_delta" and c.endswith("_prev") else c
        for c in input_codes
    ]
    rows = await _load_scoped_observations(conn, scope_type, scope_value, needed)

    # Multiple complete grains cannot inflate support for one entity-period.
    outcomes: dict[tuple, bool] = {}
    failures: list[dict[str, Any]] = []
    for entity, grain, values, inputs in _aligned_values(rows, period_alignment, input_codes):
        if target_code not in values or not all(code in inputs for code in input_codes):
            continue
        try:
            expected = SafeFormulaEvaluator.evaluate(expression, inputs)
        except FormulaEvaluationError:
            continue
        actual = values[target_code]
        passed, abs_diff, rel_diff = is_within_tolerance(expected, actual, tol_rel, tol_abs)
        key = (entity, grain.period)
        outcomes[key] = outcomes.get(key, True) and passed
        if not passed and len(failures) < 10:
            failures.append({
                "entity_id": str(entity), "period_start": str(grain.start), "period_end": str(grain.end),
                "currency": grain.currency, "scope": grain.scope, "scope_name": grain.scope_name,
                "unit": grain.unit, "value_type": grain.value_type, "expected": str(expected),
                "actual": str(actual), "abs_diff": str(abs_diff), "rel_diff": rel_diff,
            })
    sample_count = len(outcomes)
    pass_count = sum(outcomes.values())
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
            backtest_grain_version = $6,
            last_backtested_at = now(),
            updated_at = now()
        WHERE formula_id = $1
        """,
        formula_id,
        new_status,
        sample_count,
        pass_count,
        pass_rate,
        BACKTEST_GRAIN_VERSION,
    )

    # An automatic refinement cannot displace human or seed formulas.
    if new_status == "active" and supersedes_id is not None:
        res = await conn.execute(
            """
            UPDATE core.metric_formulas
            SET status = 'deprecated', updated_at = now()
            WHERE formula_id = $1 AND status = 'active' AND origin = 'ai_inferred'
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
    *,
    legacy_promotions_only: bool = False,
) -> dict[str, int]:
    candidates = await conn.fetch(
        """
        SELECT formula_id FROM core.metric_formulas
        WHERE status = 'candidate'
          AND (NOT $1 OR (origin = 'ai_inferred' AND backtest_grain_version = 0))
        ORDER BY created_at, formula_id
        """,
        legacy_promotions_only,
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
