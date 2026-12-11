from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any
from uuid import UUID

import asyncpg

from extractor.formula_engine.backtester import is_within_tolerance
from extractor.formula_engine.evaluator import FormulaEvaluationError, SafeFormulaEvaluator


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
) -> FormulaValidationReport:
    formulas = await conn.fetch(
        """
        SELECT *
        FROM core.metric_formulas
        WHERE status IN ('active', 'overridden')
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
    )

    if not formulas:
        return FormulaValidationReport(passed=True)

    merged_metrics: dict[str, Decimal] = {}
    if entity_id is not None:
        cur_clause = "AND COALESCE(o.currency, '') = $5" if currency is not None else ""
        query_args: list[Any] = [entity_id, period_start, period_end, period_granularity]
        if currency is not None:
            query_args.append(currency)
        existing = await conn.fetch(
            f"""
            SELECT m.canonical_code, o.value_normalized
            FROM core.metric_observations o
            JOIN core.metric_definitions m ON m.metric_id = o.metric_id
            WHERE o.entity_id = $1
              AND o.period_start = $2
              AND o.period_end = $3
              AND o.period_granularity = $4
              AND o.counterparty_entity_id IS NULL
              AND (o.dimensions - 'table') = '{{}}'::jsonb
              AND NOT o.needs_review
              {cur_clause}
            """,
            *query_args,
        )
        for row in existing:
            merged_metrics[row["canonical_code"]] = Decimal(str(row["value_normalized"]))

    merged_metrics.update(candidate_metrics)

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
