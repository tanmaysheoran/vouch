from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any
from uuid import UUID

import asyncpg

from extractor.formula_engine.backtester import BACKTEST_GRAIN_VERSION, is_within_tolerance
from extractor.formula_engine.evaluator import FormulaEvaluationError, SafeFormulaEvaluator
from extractor.formula_engine.observations import ObservationSlice, observation_groups


@dataclass
class FormulaCheckOutcome:
    formula_id: UUID
    formula_name: str
    target_metric_code: str
    expression: str
    expected_value: Decimal
    actual_value: Decimal
    abs_diff: Decimal
    rel_diff: float
    passed: bool
    input_snapshot: dict[str, str]


@dataclass
class FormulaValidationReport:
    passed: bool = True
    evaluations: list[FormulaCheckOutcome] = field(default_factory=list)
    error_messages: list[str] = field(default_factory=list)


FormulaReports = dict[tuple[str, str, ObservationSlice], FormulaValidationReport]


async def validate_slice_against_active_formulas(
    conn: asyncpg.Connection,
    entity_id: UUID | None,
    entity_type: str,
    entity_name: str,
    period_start: date,
    period_end: date,
    period_granularity: str,
    candidate_metrics: dict[str, Decimal],
    currency: str | None = None,
    *,
    scope: str = "unknown",
    scope_name: str = "",
    unit: str = "",
    value_type: str = "",
    ambiguous_codes: set[str] | None = None,
) -> FormulaValidationReport:
    if not scope or scope == "unknown" or (scope not in ("consolidated", "standalone") and not scope_name):
        return FormulaValidationReport()
    formulas = await conn.fetch(
        """
        SELECT *
        FROM core.metric_formulas
        WHERE (
            status = 'overridden'
            OR (status = 'active' AND (
                origin IN ('human_defined', 'seed_accounting')
                OR (origin = 'ai_inferred' AND backtest_grain_version = $4)
            ))
        )
          AND period_alignment = 'same_period'
          AND (
              scope_type = 'global'
              OR (scope_type = 'entity_type' AND scope_value = $1)
              OR (scope_type = 'entity' AND (scope_value = $2 OR scope_value = $3))
          )
        ORDER BY version DESC
        """,
        entity_type,
        entity_name,
        str(entity_id) if entity_id else "",
        BACKTEST_GRAIN_VERSION,
    )

    if not formulas:
        return FormulaValidationReport(passed=True)

    merged_metrics = dict(candidate_metrics)
    ambiguous = set(ambiguous_codes or ())
    if entity_id is not None:
        needed = sorted({code for formula in formulas for code in (
            formula["target_metric_code"], *formula["input_metric_codes"],
        )})
        existing = await conn.fetch(
            f"""SELECT metric_code, value_normalized FROM (
                {observation_groups('o.entity_id = $1 AND o.period_start = $2 AND o.period_end = $3 '
                                    'AND o.period_granularity = $4 AND m.canonical_code = ANY($10::text[])')}
            ) AS grouped WHERE currency = $5 AND scope = $6 AND scope_name = $7 AND unit = $8
                AND value_type = $9""",
            entity_id, period_start, period_end, period_granularity, currency or "",
            scope, scope_name, unit, value_type, needed,
        )
        for row in existing:
            code, value = row["metric_code"], row["value_normalized"]
            if value is None or (code in candidate_metrics and candidate_metrics[code] != value):
                ambiguous.add(code)
            else:
                merged_metrics[code] = value
    for code in ambiguous:
        merged_metrics.pop(code, None)

    report = FormulaValidationReport(passed=True)
    for f in formulas:
        target = f["target_metric_code"]
        inputs: list[str] = list(f["input_metric_codes"])
        # Only enforce if at least one variable from this formula came from candidate_metrics
        # and all required terms exist
        if target not in merged_metrics or not all(code in merged_metrics for code in inputs):
            continue
        if target not in candidate_metrics and not any(c in candidate_metrics for c in inputs):
            continue

        try:
            expected = SafeFormulaEvaluator.evaluate(f["expression"], merged_metrics)
        except FormulaEvaluationError:
            continue

        actual = merged_metrics[target]
        passed, abs_diff, rel_diff = is_within_tolerance(
            expected,
            actual,
            float(f["tolerance_rel"]),
            float(f["tolerance_abs"]),
        )
        snapshot = {k: str(merged_metrics[k]) for k in inputs}
        outcome = FormulaCheckOutcome(
            formula_id=f["formula_id"],
            formula_name=f["name"],
            target_metric_code=target,
            expression=f["expression"],
            expected_value=expected,
            actual_value=actual,
            abs_diff=abs_diff,
            rel_diff=rel_diff,
            passed=passed,
            input_snapshot=snapshot,
        )
        report.evaluations.append(outcome)
        if not passed:
            report.passed = False
            report.error_messages.append(
                f"Active formula '{f['name']}' ({target} = {f['expression']}) failed: "
                f"expected={expected}, actual={actual}, diff={abs_diff} (inputs={snapshot})"
            )

    return report


async def persist_formula_evaluations(
    conn: asyncpg.Connection,
    entity_id: UUID,
    period_start: date,
    period_end: date,
    period_granularity: str,
    outcomes: list[FormulaCheckOutcome],
    observation_id_by_metric: dict[str, UUID] | None = None,
    triggered_retry: bool = False,
) -> None:
    obs_map = observation_id_by_metric or {}
    for item in outcomes:
        await conn.execute(
            """
            INSERT INTO core.formula_evaluations (
                formula_id, entity_id, period_start, period_end, period_granularity,
                target_observation_id, expected_value, actual_value, abs_diff, rel_diff,
                passed, input_snapshot, triggered_retry
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12::jsonb, $13)
            """,
            item.formula_id,
            entity_id,
            period_start,
            period_end,
            period_granularity,
            obs_map.get(item.target_metric_code),
            item.expected_value,
            item.actual_value,
            item.abs_diff,
            item.rel_diff,
            item.passed,
            _json_dumps(item.input_snapshot),
            triggered_retry,
        )


def _json_dumps(obj: Any) -> str:
    import json

    return json.dumps(obj)
