from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

from extractor.formula_engine.backtester import backtest_formula
from extractor.formula_engine.discovery import discover_and_evolve_formulas
from extractor.formula_engine.evaluator import FormulaSyntaxError, SafeFormulaEvaluator

router = APIRouter(prefix="/api/v1/formulas", tags=["formulas"])


class CreateFormulaRequest(BaseModel):
    name: str
    target_metric_code: str
    expression: str
    scope_type: Literal["global", "entity_type", "entity"] = "global"
    scope_value: str | None = None
    period_alignment: Literal[
        "same_period", "prior_period_delta", "ytd_sum_of_quarters"
    ] = "same_period"
    tolerance_rel: float = 0.005
    tolerance_abs: float = 1.0
    rationale: str = ""


class OverrideFormulaRequest(BaseModel):
    expression: str | None = None
    tolerance_rel: float | None = None
    tolerance_abs: float | None = None
    rationale: str | None = None
    status: Literal["overridden", "deprecated"] = "overridden"


@router.get("")
async def list_formulas(
    request: Request,
    status: str | None = Query(None),
    target_metric_code: str | None = Query(None),
    scope_type: str | None = Query(None),
) -> dict[str, Any]:
    pool = request.app.state.pool
    clauses = ["1=1"]
    params: list[Any] = []
    if status:
        params.append(status)
        clauses.append(f"status = ${len(params)}")
    if target_metric_code:
        params.append(target_metric_code)
        clauses.append(f"target_metric_code = ${len(params)}")
    if scope_type:
        params.append(scope_type)
        clauses.append(f"scope_type = ${len(params)}")

    async with pool.acquire() as conn:
        rows = await conn.fetch(
            f"""
            SELECT formula_id::text, name, target_metric_code, expression, input_metric_codes,
                   scope_type, scope_value, period_alignment, tolerance_rel, tolerance_abs,
                   status, origin, version, supersedes_formula_id::text, rationale,
                   backtest_sample_count, backtest_pass_count, backtest_pass_rate,
                   last_backtested_at, created_at
            FROM core.metric_formulas
            WHERE {' AND '.join(clauses)}
            ORDER BY target_metric_code ASC, version DESC, created_at DESC
            """,
            *params,
        )

    items = []
    for r in rows:
        item = dict(r)
        if item["last_backtested_at"]:
            item["last_backtested_at"] = item["last_backtested_at"].isoformat()
        item["created_at"] = item["created_at"].isoformat()
        items.append(item)
    return {"items": items}


@router.post("")
async def create_formula(request: Request, body: CreateFormulaRequest) -> dict[str, Any]:
    try:
        input_codes = SafeFormulaEvaluator.parse_and_validate(body.expression)
    except FormulaSyntaxError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not input_codes or body.target_metric_code in input_codes:
        raise HTTPException(
            status_code=400,
            detail="Formula must reference at least one input metric and cannot reference target_metric_code",
        )

    pool = request.app.state.pool
    cfg = request.app.state.cfg
    async with pool.acquire() as conn:
        known = await conn.fetch(
            "SELECT canonical_code FROM core.metric_definitions WHERE canonical_code = ANY($1)",
            [body.target_metric_code, *input_codes],
        )
        known_set = {r["canonical_code"] for r in known}
        missing = [c for c in [body.target_metric_code, *input_codes] if c not in known_set]
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown metric codes: {', '.join(missing)}",
            )

        formula_id: UUID = await conn.fetchval(
            """
            INSERT INTO core.metric_formulas (
                name, target_metric_code, expression, input_metric_codes,
                scope_type, scope_value, period_alignment, tolerance_rel,
                tolerance_abs, status, origin, rationale
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, 'candidate', 'human_defined', $10)
            RETURNING formula_id
            """,
            body.name,
            body.target_metric_code,
            body.expression,
            input_codes,
            body.scope_type,
            body.scope_value,
            body.period_alignment,
            body.tolerance_rel,
            body.tolerance_abs,
            body.rationale,
        )
        bt = await backtest_formula(
            conn,
            formula_id,
            min_samples=cfg.validation.formula_min_samples,
            min_pass_rate=cfg.validation.formula_min_pass_rate,
        )
    return {"formula_id": str(formula_id), "input_metric_codes": input_codes, "backtest": bt}


@router.post("/discover")
async def trigger_formula_discovery(request: Request) -> dict[str, Any]:
    pool = request.app.state.pool
    cfg = request.app.state.cfg
    llm_client = request.app.state.llm_client
    async with pool.acquire() as conn:
        res = await discover_and_evolve_formulas(
            conn=conn,
            llm_client=llm_client,
            trigger_reason="manual",
            min_samples=cfg.validation.formula_min_samples,
            min_pass_rate=cfg.validation.formula_min_pass_rate,
        )
    return res


@router.post("/{formula_id}/backtest")
async def run_formula_backtest(request: Request, formula_id: UUID) -> dict[str, Any]:
    pool = request.app.state.pool
    cfg = request.app.state.cfg
    async with pool.acquire() as conn:
        try:
            return await backtest_formula(
                conn,
                formula_id,
                min_samples=cfg.validation.formula_min_samples,
                min_pass_rate=cfg.validation.formula_min_pass_rate,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch("/{formula_id}/override")
async def override_formula(
    request: Request, formula_id: UUID, body: OverrideFormulaRequest
) -> dict[str, Any]:
    pool = request.app.state.pool
    async with pool.acquire() as conn:
        existing = await conn.fetchrow(
            "SELECT * FROM core.metric_formulas WHERE formula_id = $1",
            formula_id,
        )
        if not existing:
            raise HTTPException(status_code=404, detail="Formula not found")

        expression = body.expression or existing["expression"]
        try:
            input_codes = SafeFormulaEvaluator.parse_and_validate(expression)
        except FormulaSyntaxError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        await conn.execute(
            """
            UPDATE core.metric_formulas
            SET expression = $2,
                input_metric_codes = $3,
                tolerance_rel = COALESCE($4, tolerance_rel),
                tolerance_abs = COALESCE($5, tolerance_abs),
                rationale = COALESCE($6, rationale),
                status = $7,
                updated_at = now()
            WHERE formula_id = $1
            """,
            formula_id,
            expression,
            input_codes,
            body.tolerance_rel,
            body.tolerance_abs,
            body.rationale,
            body.status,
        )
    return {"formula_id": str(formula_id), "status": body.status, "expression": expression}


@router.post("/{formula_id}/deprecate")
async def deprecate_formula(request: Request, formula_id: UUID) -> dict[str, Any]:
    pool = request.app.state.pool
    async with pool.acquire() as conn:
        res = await conn.execute(
            "UPDATE core.metric_formulas SET status = 'deprecated', updated_at = now() WHERE formula_id = $1",
            formula_id,
        )
        if res.endswith("0"):
            raise HTTPException(status_code=404, detail="Formula not found")
    return {"formula_id": str(formula_id), "status": "deprecated"}


@router.get("/{formula_id}/evaluations")
async def list_formula_evaluations(
    request: Request, formula_id: UUID, limit: int = Query(50, ge=1, le=500)
) -> dict[str, Any]:
    pool = request.app.state.pool
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT ev.evaluation_id::text, ev.entity_id::text, e.canonical_name AS entity_name,
                   ev.period_start, ev.period_end, ev.period_granularity,
                   ev.expected_value, ev.actual_value, ev.abs_diff, ev.rel_diff,
                   ev.passed, ev.input_snapshot, ev.triggered_retry, ev.evaluated_at
            FROM core.formula_evaluations ev
            JOIN core.entities e ON e.entity_id = ev.entity_id
            WHERE ev.formula_id = $1
            ORDER BY ev.evaluated_at DESC
            LIMIT $2
            """,
            formula_id,
            limit,
        )
    items = []
    for r in rows:
        item = dict(r)
        item["period_start"] = item["period_start"].isoformat()
        item["period_end"] = item["period_end"].isoformat()
        item["evaluated_at"] = item["evaluated_at"].isoformat()
        for num_k in ("expected_value", "actual_value", "abs_diff"):
            if item[num_k] is not None:
                item[num_k] = float(item[num_k])
        items.append(item)
    return {"formula_id": str(formula_id), "items": items}
