from __future__ import annotations

import json
import uuid
from datetime import date
from decimal import Decimal

from extractor.facts import CandidateFact
from extractor.promoter import promote_bundle_to_core, record_raw_extraction
from extractor.schemas import ExtractionBundleResult
from shared.embeddings import DeterministicMockEmbedder


def _fact(label: str, value: str, *, entity: str, column: str | None = None, page: int = 67,
          display: str | None = None) -> CandidateFact:
    v = Decimal(value)
    return CandidateFact(
        origin="table_cell", entity_name=entity, entity_type="pension_fund", metric_name=label,
        metric_code="investments_at_nav", category="table_line_item", line_label=label, value_type="amount",
        value_raw=v, unit_scale="thousands", value_normalized=v * 1000, currency="USD",
        period_label="June 30, 2024", period_start=date(2024, 6, 30), period_end=date(2024, 6, 30),
        granularity="point_in_time", source_page=page, raw_display=display or f"{v:,}",
        dimensions={"column": column} if column else {}, checks={"quote": "from_cell", "on_page": "passed"},
    )


async def _doc_and_extraction(conn, tag: str):
    doc_id = await conn.fetchval(
        "INSERT INTO staging.documents (file_hash, filename, file_path, status) VALUES ($1, $2, '/tmp/k.pdf', 'extracting') RETURNING doc_id",
        f"keys_{tag}_{uuid.uuid4().hex[:6]}", f"keys_{tag}.pdf",
    )
    rx = await record_raw_extraction(conn, doc_id, [], {"model_used": "test"}, ExtractionBundleResult(),
                                     True, True, [], False, False)
    return doc_id, rx


async def test_fact_keys_keep_distinct_facts_apart_dedupe_repeats_and_flag_conflicts(db_pool, app_config) -> None:
    tag = uuid.uuid4().hex[:8]
    entity = f"CalPERS {tag}"
    embedder = DeterministicMockEmbedder("mock", app_config.embeddings.dimensions)
    async with db_pool.acquire() as conn:
        doc_id, rx1 = await _doc_and_extraction(conn, tag)
        rx2 = await record_raw_extraction(conn, doc_id, [], {"model_used": "test"}, ExtractionBundleResult(),
                                          True, True, [], True, False, attempt="fallback")

        # Four asset classes x two measures under one metric code: eight separate facts
        first = [
            _fact(label, val, entity=entity, column=col, display=disp)
            for label, vals in {
                "Commingled/Pooled Funds": ("25499516", "0"),
                "Private Equity": ("65737642", "7730294"),
                "Real Assets": ("79526922", "43806085"),
                "Private Debt/Other Investments": ("14580708", "22329821"),
            }.items()
            for col, val, disp in (("Fair Value", vals[0], None), ("Unfunded Commitments", vals[1], None))
        ]
        r1 = await promote_bundle_to_core(conn, embedder, doc_id, [(f, rx1) for f in first])
        assert r1["promoted_observations"] == 8 and r1["conflict_rows"] == 0

        # The same facts again (a retry or an overlapping bundle): no new rows, first rows kept whole
        again = [_fact(f.line_label, str(f.value_raw), entity=entity, column=f.dimensions["column"],
                       display=f"quoted again {f.value_raw}") for f in first]
        r2 = await promote_bundle_to_core(conn, embedder, doc_id, [(f, rx2) for f in again])
        assert r2["promoted_observations"] == 0 and r2["same_cell_readings"] == 8

        # The same fact with a different value: a second row, both marked as a conflict
        clash = _fact("Private Equity", "65000000", entity=entity, column="Fair Value")
        r3 = await promote_bundle_to_core(conn, embedder, doc_id, [(clash, rx2)])
        assert r3["promoted_observations"] == 1 and r3["conflict_rows"] == 2

        rows = await conn.fetch(
            """
            SELECT line_label, dimensions::text AS dims, value_raw, source_extraction_id,
                   line_item_context->>'raw_display' AS raw_display, needs_review, review_reasons
            FROM core.metric_observations WHERE source_doc_id = $1
            """,
            doc_id,
        )
        assert len(rows) == 9
        for r in rows:
            if r["line_label"] == "Private Equity" and json.loads(r["dims"]) == {"column": "Fair Value"}:
                assert r["needs_review"] and r["review_reasons"] == ["conflicting_value"]
            else:
                assert not r["needs_review"]
                # every field of a kept row comes from the extraction that created it
                assert r["source_extraction_id"] == rx1
                assert r["raw_display"] == f"{r['value_raw']:,}"

        # Another document reporting the same fact is a separate, sourced row, not an overwrite
        doc2, rx3 = await _doc_and_extraction(conn, tag + "b")
        r4 = await promote_bundle_to_core(conn, embedder, doc2, [(_fact("Private Equity", "65737642", entity=entity, column="Fair Value"), rx3)])
        assert r4["promoted_observations"] == 1 and r4["conflict_rows"] == 0

        await conn.execute("DELETE FROM staging.documents WHERE doc_id = ANY($1)", [doc_id, doc2])


async def test_rows_read_back_with_their_own_label_not_the_first_name_of_their_code(db_pool, app_config) -> None:
    from api.routes_data import fetch_mapped_observations

    tag = uuid.uuid4().hex[:8]
    entity = f"Infosys {tag}"
    embedder = DeterministicMockEmbedder("mock", app_config.embeddings.dimensions)
    async with db_pool.acquire() as conn:
        doc_id, rx = await _doc_and_extraction(conn, tag)
        taxes = [_fact(label, val, entity=entity) for label, val in (("Income Tax", "100"), ("Sales Tax", "1"),
                                                                      ("Service Tax", "267"))]
        for f in taxes:
            f.metric_code = f"disputed_tax_{tag}"
            f.display_label = f.line_label
        await promote_bundle_to_core(conn, embedder, doc_id, [(f, rx) for f in taxes])
        rows, _ = await fetch_mapped_observations(conn, metric_code=f"disputed_tax_{tag}")
        assert sorted(r["metric_name"] for r in rows) == ["Income Tax", "Sales Tax", "Service Tax"]
        assert {r["metric_group"] for r in rows} == {"Income Tax"}  # the code's first name, shown as the group only
        await conn.execute("DELETE FROM staging.documents WHERE doc_id = $1", doc_id)


async def test_two_readings_of_one_printed_cell_are_one_row(db_pool, app_config) -> None:
    tag = uuid.uuid4().hex[:8]
    entity = f"ADB {tag}"
    embedder = DeterministicMockEmbedder("mock", app_config.embeddings.dimensions)
    async with db_pool.acquire() as conn:
        doc_id, rx = await _doc_and_extraction(conn, tag)
        first = _fact("Loans outstanding", "163607", entity=entity, page=14)
        first.column_header, first.table_title = "2025", "Table 3: Selected Financial Data"
        # an overlapping bundle reads the same cell with another title, scope, period type and no currency
        second = _fact("Loans outstanding", "163607", entity=entity, page=14)
        second.column_header, second.table_title, second.scope = "2025", "Selected Financial Data", "consolidated"
        second.period_start, second.granularity, second.currency = date(2024, 1, 1), "year", None
        r = await promote_bundle_to_core(conn, embedder, doc_id, [(first, rx), (second, rx)])
        assert r["promoted_observations"] == 1 and r["same_cell_readings"] == 1
        # a third reading that names another currency is still one row, flagged
        third = _fact("Loans outstanding", "163607", entity=entity, page=14)
        third.column_header, third.currency = "2025", "EUR"
        r = await promote_bundle_to_core(conn, embedder, doc_id, [(third, rx)])
        assert r["promoted_observations"] == 0
        rows = await conn.fetch("SELECT needs_review, review_reasons FROM core.metric_observations WHERE source_doc_id = $1",
                                doc_id)
        assert [(r["needs_review"], list(r["review_reasons"])) for r in rows] == [(True, ["readings_disagree"])]
        await conn.execute("DELETE FROM staging.documents WHERE doc_id = $1", doc_id)
