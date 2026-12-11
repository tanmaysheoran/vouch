from __future__ import annotations

import uuid
from datetime import date
from decimal import Decimal
from pathlib import Path

import asyncpg
import pytest

from extractor.formula_engine.backtester import backtest_formula
from extractor.formula_engine.discovery import (
    FormulaDiscoveryResponse,
    MAX_CANDIDATE_SLICES,
    MAX_CONTEXT_FORMULAS,
    MAX_CONTEXT_METRICS,
    MAX_METRICS_PER_SLICE,
    MAX_SAMPLE_SLICES,
    ProposedFormula,
    _build_discovery_context,
    discover_and_evolve_formulas,
)
from extractor.formula_engine.evaluator import FormulaSyntaxError, SafeFormulaEvaluator
from extractor.formula_engine.validator import validate_slice_against_active_formulas
from shared.embeddings import DeterministicMockEmbedder


@pytest.fixture
async def formula_ledger(app_config):
    # Discovery scans the whole ledger and recognizes fixed canonical codes.
    # Keep its real vocabulary and isolate it from the end-to-end worker's data.
    db_name = f"vouch_formula_ledger_{uuid.uuid4().hex}"
    admin = await asyncpg.connect(app_config.database_url)
    try:
        await admin.execute(f"CREATE DATABASE {db_name}")
        dsn = app_config.database_url.rsplit("/", 1)[0] + f"/{db_name}"
        conn = await asyncpg.connect(dsn)
        try:
            container_init = Path("/app/db/init.sql")
            init_sql = container_init if container_init.is_file() else Path(__file__).resolve().parents[2] / "db/init.sql"
            await conn.execute(init_sql.read_text())
            doc = await conn.fetchval("""INSERT INTO staging.documents (file_hash, filename, file_path)
                VALUES ('formula-grain-test', 'grain-test.pdf', '/tmp/grain-test.pdf') RETURNING doc_id""")
            extraction = await conn.fetchval("""INSERT INTO staging.raw_extractions (doc_id, model_used, raw_json)
                VALUES ($1, 'test', '{}') RETURNING extraction_id""", doc)
            entity = await conn.fetchval("""INSERT INTO core.entities (canonical_name, entity_type)
                VALUES ('Formula Grain Company', 'company') RETURNING entity_id""")
            await conn.execute("""INSERT INTO core.metric_definitions (canonical_code, display_name, category)
                SELECT code, code, 'income_statement'
                FROM unnest(ARRAY['gross_profit', 'revenue', 'cost_of_revenue']) AS code""")
            yield conn, doc, extraction, entity
        finally:
            await conn.close()
    finally:
        try:
            await admin.execute(f"DROP DATABASE IF EXISTS {db_name} WITH (FORCE)")
        finally:
            await admin.close()


async def test_formulas_do_not_mix_grains_or_count_duplicates(formula_ledger):
    conn, doc, extraction, entity = formula_ledger

    async def put(year, code, value, scope="consolidated", name=None, currency="USD", dimensions="{}", unit=None):
        await conn.execute("""
            INSERT INTO core.metric_observations (entity_id, metric_id, value_raw, value_normalized,
                currency, period_start, period_end, period_granularity, source_extraction_id,
                source_doc_id, scope, scope_name, dimensions, unit, value_type)
            SELECT $1, metric_id, $2, $2, $3, $4, $5, 'year', $6, $7, $8, $9, $10::jsonb, $11, 'amount'
            FROM core.metric_definitions WHERE canonical_code = $12
        """, entity, Decimal(value), currency, date(year, 1, 1), date(year, 12, 31), extraction,
            doc, scope, name, dimensions, unit, code)

    formula = await conn.fetchval("""INSERT INTO core.metric_formulas
        (name, target_metric_code, expression, input_metric_codes, scope_type, period_alignment, status, origin)
        VALUES ('Grain Test', 'gross_profit', 'revenue - abs(cost_of_revenue)',
            ARRAY['revenue', 'cost_of_revenue'], 'global', 'same_period', 'candidate', 'ai_inferred')
        RETURNING formula_id""")
    for year in (2022, 2023, 2024):
        await put(year, "gross_profit", 60)
        await put(year, "revenue", 100)
        await put(year, "cost_of_revenue", -40, "segment", "A")
        await put(year, "cost_of_revenue", -40, currency="EUR")
        await put(year, "cost_of_revenue", -40, dimensions='{"column":"segment A"}')
        await put(year, "cost_of_revenue", -40, unit="per share")
    # Same named scope kind, different names.
    await put(2023, "gross_profit", 60, "segment", "B")
    await put(2023, "revenue", 100, "segment", "B")
    assert (await backtest_formula(conn, formula))["sample_count"] == 0
    assert (await _build_discovery_context(conn, 3))["supported_identities"] == []

    for year in (2022, 2023, 2024):
        await put(year, "cost_of_revenue", -40)
        await put(year, "cost_of_revenue", -40)  # same term, not a second independent sample
    await put(2024, "cost_of_revenue", -90)  # incompatible values in the same grain
    outcome = await backtest_formula(conn, formula)
    assert (outcome["status"], outcome["sample_count"]) == ("candidate", 2)
    assert (await _build_discovery_context(conn, 3))["supported_identities"] == []

    for code, value in (("gross_profit", 60), ("revenue", 100), ("cost_of_revenue", -40)):
        await put(2021, code, value)
        await put(2021, code, value, "standalone")
        await put(2021, code, value, currency="EUR")
    outcome = await backtest_formula(conn, formula)
    assert (outcome["status"], outcome["sample_count"], outcome["pass_count"]) == ("active", 3, 3)
    context = await _build_discovery_context(conn, 3)
    assert context["supported_identities"][0]["passing_slices"] == 3
    assert await _build_discovery_context(conn, 3) == context

    await put(2025, "revenue", 100)
    await put(2025, "cost_of_revenue", -40, "standalone")
    async def validation(**kwargs):
        return await validate_slice_against_active_formulas(
            conn, entity, "company", "Formula Grain Company", date(2025, 1, 1),
            date(2025, 12, 31), "year", {"gross_profit": Decimal(60)}, "USD",
            scope="consolidated", value_type="amount", **kwargs)
    assert not (await validation()).evaluations
    await put(2025, "cost_of_revenue", -40)
    assert (await validation()).evaluations[0].passed
    assert not (await validation(ambiguous_codes={"cost_of_revenue"})).evaluations
    await put(2025, "cost_of_revenue", -90)
    assert not (await validation()).evaluations


async def test_discovery_bounds_large_ledger_input_without_hiding_supported_identity(formula_ledger):
    conn, doc, extraction, entity = formula_ledger
    await conn.execute("""INSERT INTO core.metric_definitions (canonical_code, display_name, category)
        SELECT 'noise_' || n, 'Noise ' || n, 'other' FROM generate_series(1, 240) AS n""")
    await conn.execute("""
        INSERT INTO core.metric_observations (entity_id, metric_id, value_raw, value_normalized,
            period_start, period_end, period_granularity, source_extraction_id, source_doc_id, scope)
        SELECT $1, metric_id, 1, 1, make_date(y, 1, 1), make_date(y, 12, 31), 'year', $2, $3, 'consolidated'
        FROM core.metric_definitions CROSS JOIN generate_series(2010, 2209) AS y
        WHERE canonical_code LIKE 'noise_%'
    """, entity, extraction, doc)
    await conn.execute("""
        INSERT INTO core.metric_observations (entity_id, metric_id, value_raw, value_normalized,
            period_start, period_end, period_granularity, source_extraction_id, source_doc_id, scope)
        SELECT $1, metric_id, v, v, make_date(y, 1, 1), make_date(y, 12, 31), 'year', $2, $3, 'consolidated'
        FROM core.metric_definitions
        JOIN (VALUES ('revenue', 100), ('gross_profit', 60), ('cost_of_revenue', -40)) AS vals(code, v)
             ON canonical_code = code
        CROSS JOIN generate_series(1990, 1992) AS y
    """, entity, extraction, doc)
    class BoundedConnection:
        transaction = staticmethod(conn.transaction)

        def cursor(self, *args, **kwargs):
            assert kwargs["prefetch"] <= 256
            return conn.cursor(*args, **kwargs)

        async def fetch(self, query, *args):
            rows = await conn.fetch(query, *args)
            assert len(rows) <= max(MAX_CONTEXT_METRICS, MAX_CONTEXT_FORMULAS, MAX_CANDIDATE_SLICES)
            assert all(len(r["codes"]) <= MAX_METRICS_PER_SLICE for r in rows if "codes" in r)
            return rows

    context = await _build_discovery_context(BoundedConnection(), 3)
    assert len(context["metrics"]) <= MAX_CONTEXT_METRICS
    assert len(context["sample_observations"]) <= MAX_SAMPLE_SLICES
    assert all(len(s["metrics"]) <= MAX_METRICS_PER_SLICE for s in context["sample_observations"])
    assert context["supported_identities"][0]["passing_slices"] == 3
    assert {"revenue", "gross_profit", "cost_of_revenue"} <= {m["canonical_code"] for m in context["metrics"]}


async def test_period_alignment_preserves_grain_and_requires_complete_quarters(formula_ledger):
    conn, doc, extraction, entity = formula_ledger

    async def put(code, value, start, end, granularity, scope="consolidated"):
        await conn.execute("""
            INSERT INTO core.metric_observations (entity_id, metric_id, value_raw, value_normalized, currency,
                period_start, period_end, period_granularity, source_extraction_id, source_doc_id, scope)
            SELECT $1, metric_id, $2, $2, 'USD', $3, $4, $5, $6, $7, $8
            FROM core.metric_definitions WHERE canonical_code = $9
        """, entity, Decimal(value), date.fromisoformat(start), date.fromisoformat(end),
            granularity, extraction, doc, scope, code)

    async def formula(alignment, expression, inputs, target):
        return await conn.fetchval("""INSERT INTO core.metric_formulas
            (name, target_metric_code, expression, input_metric_codes, scope_type, period_alignment, status, origin)
            VALUES ($1, $2, $3, $4, 'global', $1, 'candidate', 'ai_inferred') RETURNING formula_id
        """, alignment, target, expression, inputs)

    annual = await formula("ytd_sum_of_quarters", "revenue", ["revenue"], "gross_profit")
    await put("gross_profit", 40, "2024-01-01", "2024-12-31", "year")
    for start, end in (("2024-01-01", "2024-03-31"), ("2024-04-01", "2024-06-30"),
                       ("2024-07-01", "2024-09-30")):
        await put("revenue", 10, start, end, "quarter")
    await put("revenue", 10, "2024-10-01", "2024-12-31", "quarter", "standalone")
    assert (await backtest_formula(conn, annual))["sample_count"] == 0
    for _ in range(2):
        await put("revenue", 10, "2024-10-01", "2024-12-31", "quarter")
    assert (await backtest_formula(conn, annual))["pass_count"] == 1
    await put("revenue", 90, "2024-10-01", "2024-12-31", "quarter")
    assert (await backtest_formula(conn, annual))["sample_count"] == 0

    prior = await formula("prior_period_delta", "revenue - revenue_prev",
                          ["revenue", "revenue_prev"], "cost_of_revenue")
    await put("revenue", 100, "2024-01-01", "2024-12-31", "year", "standalone")
    await put("revenue", 140, "2025-01-01", "2025-12-31", "year")
    await put("cost_of_revenue", 40, "2025-01-01", "2025-12-31", "year")
    assert (await backtest_formula(conn, prior))["sample_count"] == 0
    await put("revenue", 100, "2024-01-01", "2024-12-31", "year")
    assert (await backtest_formula(conn, prior))["pass_count"] == 1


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
                        period_granularity, source_extraction_id, source_doc_id, math_verified, scope
                    )
                    VALUES ($1, $2, $3, 'units', 1, $3, 'USD', $4, $5, 'quarter', $6, $7, TRUE, 'consolidated')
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
                    period_granularity, source_extraction_id, source_doc_id, math_verified, scope
                )
                VALUES ($1, $2, $3, 'units', 1, $3, 'USD', $4, $5, 'quarter', $6, $7, TRUE, 'consolidated')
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
            currency="USD", scope="consolidated",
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
