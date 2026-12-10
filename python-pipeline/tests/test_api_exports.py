from __future__ import annotations

import io
import json
import zipfile

import httpx
import openpyxl
from pdf_oxide import PdfDocument

from exporters.csv_exporter import rows_to_csv_bytes, rows_to_csv_zip_bytes
from exporters.pdf_exporter import rows_to_pdf_bytes
from exporters.xlsx_exporter import rows_to_xlsx_bytes


def test_exporters_produce_valid_csv_zip_xlsx_and_pdf(tmp_path) -> None:
    sample_rows = [
        {
            "observation_id": "obs-1",
            "entity_name": "Apex Infra Fund II",
            "entity_type": "fund",
            "counterparty_name": "SolarGrid Holdings",
            "metric_code": "disbursement_amount",
            "metric_name": "Disbursement Amount",
            "category": "transaction",
            "value_raw": 14.5,
            "unit_scale": "millions",
            "value_normalized": 14500000.0,
            "currency": "USD",
            "period_start": "2025-01-01",
            "period_end": "2025-03-31",
            "period_granularity": "quarter",
            "period_label_raw": "Q1 2025",
            "statement_section": "Disbursements | Tranche A",
            "math_verified": True,
            "formula_check_status": "passed",
            "source_filename": "apex_q1_q2_2025.pdf",
            "source_file_hash": "abc123",
            "source_page": 1,
            "model_used": "anthropic/claude-sonnet-4-5",
            "fallback_used": False,
        }
    ]
    sample_metrics = [
        {
            "canonical_code": "disbursement_amount",
            "display_name": "Disbursement Amount",
            "category": "transaction",
            "value_type": "currency",
        }
    ]
    sample_formulas = [
        {
            "name": "Gross Profit Identity",
            "target_metric_code": "gross_profit",
            "expression": "revenue - cost_of_revenue",
            "status": "active",
            "version": 1,
            "backtest_pass_rate": 1.0,
            "backtest_pass_count": 3,
            "backtest_sample_count": 3,
            "rationale": "Revenue minus COGS",
        }
    ]

    # CSV
    csv_b = rows_to_csv_bytes(sample_rows)
    assert b"Apex Infra Fund II" in csv_b
    assert b"disbursement_amount" in csv_b

    # CSV + Frictionless schema.json ZIP
    zip_b = rows_to_csv_zip_bytes(sample_rows)
    with zipfile.ZipFile(io.BytesIO(zip_b)) as zf:
        names = set(zf.namelist())
        assert names == {"data.csv", "schema.json"}
        schema_doc = json.loads(zf.read("schema.json"))
        assert "fields" in schema_doc

    # XLSX 4-tabs
    xlsx_b = rows_to_xlsx_bytes(sample_rows, sample_metrics, sample_formulas)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_b))
    assert wb.sheetnames == [
        "Schema_Dictionary",
        "Mapped_Data",
        "Period_Rollup_Summary",
        "Audit_Provenance",
    ]
    assert wb["Mapped_Data"].max_row == 2

    # PDF via pdf_oxide
    pdf_b = rows_to_pdf_bytes(sample_rows, sample_formulas)
    assert pdf_b.startswith(b"%PDF")
    out_pdf = tmp_path / "export_check.pdf"
    out_pdf.write_bytes(pdf_b)
    with PdfDocument(str(out_pdf)) as doc:
        assert doc.page_count() >= 1
        txt = doc.extract_text(0)
        assert "Vouch" in txt


async def test_api_schema_and_health_endpoints(api_base_url: str) -> None:
    async with httpx.AsyncClient(base_url=api_base_url, timeout=20.0) as client:
        h = await client.get("/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["status"] == "ok"
        assert h_json["pgvector"] is True

        s = await client.get("/api/v1/schema")
        assert s.status_code == 200
        s_json = s.json()
        assert "canonical_tables" in s_json
        assert "core.metric_observations" in s_json["canonical_tables"]
