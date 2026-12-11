from __future__ import annotations

import uuid
from datetime import date
from decimal import Decimal

import pytest

from extractor.formula_engine.backtester import backtest_formula
from extractor.formula_engine.discovery import (
    FormulaDiscoveryResponse,
    ProposedFormula,
    _sample_observations,
    discover_and_evolve_formulas,
)
from extractor.formula_engine.evaluator import FormulaSyntaxError, SafeFormulaEvaluator
from extractor.formula_engine.validator import validate_slice_against_active_formulas
from shared.embeddings import DeterministicMockEmbedder


def test_discovery_hints_require_independent_unambiguous_slices() -> None:
    observations = []
    for year in (2022, 2023, 2024):
        for scope in ("consolidated", "standalone"):
            for code, value in (("gross_profit", 60), ("revenue", 100), ("cost_of_revenue", -40)):
                observations.append({
                    "entity_name": "Example Co", "entity_type": "company",
                    "period_start": f"{year}-01-01", "period_end": f"{year}-12-31",
                    "period_granularity": "year", "currency": "USD", "scope": scope, "scope_name": "",
                    "canonical_code": code, "value_normalized": Decimal(value),
                })
    sample, _, hints = _sample_observations(observations, min_samples=3)
    assert len(sample) == 6
    assert len(hints) == 1
    assert hints[0]["target_metric_code"] == "gross_profit"
    assert hints[0]["complete_slices"] == hints[0]["passing_slices"] == 3
    reversed_sample, _, reversed_hints = _sample_observations(list(reversed(observations)), min_samples=3)
    assert (reversed_sample, reversed_hints) == (sample, hints)
    assert _sample_observations(observations, min_samples=4)[2] == []

    # A repeated breakdown with a distinct value does not supply evidence.
    duplicate = {**observations[-1], "value_normalized": Decimal(-90)}
    consolidated = {**observations[-4], "value_normalized": Decimal(-90)}
    assert _sample_observations(observations + [duplicate, consolidated], min_samples=3)[2] == []


def test_safe_formula_evaluator_blocks_unsafe_ast_and_computes_decimal() -> None:
    assert SafeFormulaEvaluator.parse_and_validate("revenue - cost_of_revenue") == [
        "revenue",
        "cost_of_revenue",
    ]
    val = SafeFormulaEvaluator.evaluate(
        "revenue - cost_of_revenue",
        {"revenue": Decimal("100.50"), "cost_of_revenue": Decimal("40.25")},
    )
    assert val == Decimal("60.25")

    for unsafe in [
        "__import__('os').system('ls')",
        "revenue.__class__",
        "[x for x in revenue]",
        "eval('1+1')",
    ]:
        with pytest.raises(FormulaSyntaxError):
            SafeFormulaEvaluator.parse_and_validate(unsafe)


async def test_formula_discovery_backtest_autopromotion_evolution_and_override(db_pool) -> None:
    tag = uuid.uuid4().hex[:8]
    rev_code = f"rev_{tag}"
    cost_code = f"cost_{tag}"
    gp_code = f"gp_{tag}"
    tax_code = f"tax_{tag}"
    ent_name = f"FormulaTestCorp_{tag}"

    async with db_pool.acquire() as conn:
        doc_id = await conn.fetchval(
            """
            INSERT INTO staging.documents (file_hash, filename, file_path, status)
            VALUES ($1, $2, '/tmp/ft.pdf', 'mapped')
            RETURNING doc_id
            """,
            f"fhash_{tag}",
            f"ft_{tag}.pdf",
        )
        rx_id = await conn.fetchval(
            """
            INSERT INTO staging.raw_extractions (doc_id, model_used, raw_json, math_verified)
            VALUES ($1, 'mock', '{}'::jsonb, TRUE)
            RETURNING extraction_id
            """,
            doc_id,
        )
        ent_id = await conn.fetchval(
            """
            INSERT INTO core.entities (canonical_name, entity_type)
            VALUES ($1, 'company')
            RETURNING entity_id
            """,
            ent_name,
        )

        metric_ids = {}
        for code in (rev_code, cost_code, gp_code, tax_code):
            metric_ids[code] = await conn.fetchval(
                """
                INSERT INTO core.metric_definitions (canonical_code, display_name, category)
                VALUES ($1, $1, 'income_statement')
                RETURNING metric_id
                """,
                code,
            )

        # Insert 2 historical periods first (<3 samples -> stays candidate)
        periods = [
            (date(2025, 1, 1), date(2025, 3, 31), Decimal("100"), Decimal("40"), Decimal("60"), Decimal("5")),
            (date(2025, 4, 1), date(2025, 6, 30), Decimal("120"), Decimal("48"), Decimal("72"), Decimal("6")),
        ]
        for ps, pe, r, c, g, t in periods:
            for code, val in [(rev_code, r), (cost_code, c), (gp_code, g), (tax_code, t)]:
                await conn.execute(
                    """
                    INSERT INTO core.metric_observations (
                        entity_id, metric_id, value_raw, unit_scale, scale_multiplier,
                        value_normalized, currency, period_start, period_end,
                        period_granularity, source_extraction_id, source_doc_id, math_verified
                    )
                    VALUES ($1, $2, $3, 'units', 1, $3, 'USD', $4, $5, 'quarter', $6, $7, TRUE)
                    """,
                    ent_id,
                    metric_ids[code],
                    val,
                    ps,
                    pe,
                    rx_id,
                    doc_id,
                )

        class MockFormulaLLM:
            def __init__(self, phase: int = 1) -> None:
                self.phase = phase

            async def infer_formulas(self, context):
                if self.phase == 1:
                    return (
                        FormulaDiscoveryResponse(
                            formulas=[
                                ProposedFormula(
                                    name=f"GP_{tag}",
                                    target_metric_code=gp_code,
                                    expression=f"{rev_code} - {cost_code}",
                                    scope_type="entity",
                                    scope_value=ent_name,
                                    rationale="Gross profit identity",
                                ),
                                ProposedFormula(
                                    name=f"BadFormula_{tag}",
                                    target_metric_code=gp_code,
                                    expression=f"{rev_code} + {cost_code}",
                                    scope_type="entity",
                                    scope_value=ent_name,
                                    rationale="Intentional mismatch",
                                ),
                            ]
                        ),
                        {"model_used": "mock/formula", "cost_usd": 0.0},
                    )
                prev_id = await conn.fetchval(
                    "SELECT formula_id::text FROM core.metric_formulas WHERE name = $1",
                    f"GP_{tag}",
                )
                return (
                    FormulaDiscoveryResponse(
                        formulas=[
                            ProposedFormula(
                                name=f"GP_v2_{tag}",
                                target_metric_code=gp_code,
                                expression=f"{rev_code} - {cost_code} + 0",
                                scope_type="entity",
                                scope_value=ent_name,
                                refines_formula_id=prev_id,
                                rationale="Refined version",
                            )
                        ]
                    ),
                    {"model_used": "mock/formula", "cost_usd": 0.0},
                )

        # Phase 1 with only 2 samples: good formula stays candidate
        await discover_and_evolve_formulas(conn, MockFormulaLLM(phase=1), min_samples=3, min_pass_rate=0.95)
        f1 = await conn.fetchrow("SELECT * FROM core.metric_formulas WHERE name = $1", f"GP_{tag}")
        assert f1["status"] == "candidate"
        assert f1["backtest_sample_count"] == 2

        # Add 3rd sample -> backtester promotes GP_tag to active & rejects BadFormula_tag
        for code, val in [(rev_code, Decimal("150")), (cost_code, Decimal("50")), (gp_code, Decimal("100")), (tax_code, Decimal("8"))]:
            await conn.execute(
                """
                INSERT INTO core.metric_observations (
                    entity_id, metric_id, value_raw, unit_scale, scale_multiplier,
                    value_normalized, currency, period_start, period_end,
                    period_granularity, source_extraction_id, source_doc_id, math_verified
                )
                VALUES ($1, $2, $3, 'units', 1, $3, 'USD', $4, $5, 'quarter', $6, $7, TRUE)
                """,
                ent_id,
                metric_ids[code],
                val,
                date(2025, 7, 1),
                date(2025, 9, 30),
                rx_id,
                doc_id,
            )

        bt_good = await backtest_formula(conn, f1["formula_id"], min_samples=3, min_pass_rate=0.95)
        assert bt_good["status"] == "active"
        assert bt_good["pass_rate"] == 1.0

        f_bad = await conn.fetchrow("SELECT * FROM core.metric_formulas WHERE name = $1", f"BadFormula_{tag}")
        bt_bad = await backtest_formula(conn, f_bad["formula_id"], min_samples=3, min_pass_rate=0.95)
        assert bt_bad["status"] == "rejected"

        # Layer B active formula catches a bad extraction for Q4 2025
        bad_report = await validate_slice_against_active_formulas(
            conn,
            ent_id,
            "company",
            ent_name,
            date(2025, 10, 1),
            date(2025, 12, 31),
            "quarter",
            {rev_code: Decimal("200"), cost_code: Decimal("80"), gp_code: Decimal("999")},
        )
        assert bad_report.passed is False
        assert len(bad_report.error_messages) == 1

        # Evolve to v2 -> supersedes v1
        await discover_and_evolve_formulas(conn, MockFormulaLLM(phase=2), min_samples=3, min_pass_rate=0.95)
        f1_after = await conn.fetchrow("SELECT status FROM core.metric_formulas WHERE formula_id = $1", f1["formula_id"])
        f2 = await conn.fetchrow("SELECT * FROM core.metric_formulas WHERE name = $1", f"GP_v2_{tag}")
        assert f1_after["status"] == "deprecated"
        assert f2["status"] == "active"
        assert f2["version"] == 2
        assert f2["supersedes_formula_id"] == f1["formula_id"]

        # Human override locks f2 against AI overwrites
        await conn.execute(
            "UPDATE core.metric_formulas SET status = 'overridden' WHERE formula_id = $1",
            f2["formula_id"],
        )
        f2_bt = await backtest_formula(conn, f2["formula_id"], min_samples=3, min_pass_rate=0.95)
        assert f2_bt["status"] == "overridden"

        # Cleanup test artifacts
        await conn.execute("DELETE FROM core.metric_formulas WHERE target_metric_code = $1", gp_code)
        await conn.execute("DELETE FROM core.entities WHERE entity_id = $1", ent_id)
        await conn.execute("DELETE FROM core.metric_definitions WHERE canonical_code = ANY($1)", [rev_code, cost_code, gp_code, tax_code])
        await conn.execute("DELETE FROM staging.documents WHERE doc_id = $1", doc_id)
