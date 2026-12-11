from __future__ import annotations

import asyncio
import io
import time
import zipfile

import httpx
import openpyxl
import pytest

from tests.fixtures.generate_pdfs import generate_synthetic_pdfs


async def test_end_to_end_docker_pipeline(api_base_url: str, db_pool, tmp_path) -> None:
    pdf_paths = generate_synthetic_pdfs(tmp_path / "pdfs")
    assert len(pdf_paths) == 3

    async with httpx.AsyncClient(base_url=api_base_url, timeout=60.0) as client:
        # 1. Ingest all 3 synthetic multi-page PDFs via FastAPI
        files = [
            ("files", (p.name, p.read_bytes(), "application/pdf"))
            for p in pdf_paths
        ]
        ingest_resp = await client.post("/api/v1/ingest", files=files)
        assert ingest_resp.status_code == 200, ingest_resp.text
        ingest_data = ingest_resp.json()
        batch_id = ingest_data["batch_id"]
        doc_ids = ingest_data["doc_ids"]

        # Re-submitting identical PDFs must be skipped via SHA-256 idempotency
        dup_resp = await client.post("/api/v1/ingest", files=files)
        assert dup_resp.status_code == 200
        assert dup_resp.json()["enqueued_count"] == 0
        assert dup_resp.json()["skipped_count"] == 3

        # 2. Poll batch until rust-ingestor + python-worker finish mapping all documents
        deadline = time.monotonic() + 90.0
        batch_status = {}
        if doc_ids:
            while time.monotonic() < deadline:
                b_resp = await client.get(f"/api/v1/batches/{batch_id}")
                assert b_resp.status_code == 200
                batch_status = b_resp.json()
                counts = batch_status.get("status_counts", {})
                assert counts.get("failed", 0) == 0, f"Document failed: {batch_status}"
                if counts.get("mapped", 0) == len(doc_ids):
                    break
                await asyncio.sleep(1.5)
            else:
                pytest.fail(f"Pipeline did not finish within timeout: {batch_status}")

        # 3. Verify structural graph edges (footnote + table continuation) in staging
        async with db_pool.acquire() as conn:
            edge_types = await conn.fetch(
                "SELECT DISTINCT edge_type FROM staging.edges"
            )
            edge_set = {r["edge_type"] for r in edge_types}
            assert "REFERENCES_FOOTNOTE" in edge_set
            assert "CONTINUES_TABLE" in edge_set

            # Verify Apex Infra Fund II and Apex Infrastructure Fd. 2 resolved to ONE entity
            apex_entities = await conn.fetch(
                "SELECT entity_id, canonical_name FROM core.entities WHERE canonical_name ILIKE '%Apex Infra%'"
            )
            assert len(apex_entities) == 1

            # Verify parenthetical negative (2.5) was persisted as negative
            neg_rows = await conn.fetch(
                """
                SELECT o.value_raw, o.value_normalized
                FROM core.metric_observations o
                JOIN core.metric_definitions m ON m.metric_id = o.metric_id
                WHERE m.canonical_code = 'advisory_fee_offset'
                """
            )
            assert any(float(r["value_raw"]) == -2.5 for r in neg_rows)

        # 4. Verify auto-discovered & auto-promoted formulas (>=3 quarters -> active!); discovery
        # runs once the worker is idle, after the documents are mapped
        target_codes: set[str] = set()
        while time.monotonic() < deadline:
            f_resp = await client.get("/api/v1/formulas?status=active")
            assert f_resp.status_code == 200
            target_codes = {f["target_metric_code"] for f in f_resp.json()["items"]}
            if {"gross_profit", "operating_income"} <= target_codes:
                break
            await asyncio.sleep(1.5)
        assert "gross_profit" in target_codes
        assert "operating_income" in target_codes

        # 5. Query /api/v1/data with provenance
        d_resp = await client.get("/api/v1/data?verified_only=true&include_provenance=true&page_size=200")
        assert d_resp.status_code == 200
        d_json = d_resp.json()
        assert d_json["total"] >= 15
        assert any(item.get("source_filename") == "apex_q1_q2_2025.pdf" for item in d_json["items"])

        # 6. Test all 4 export variants via live API
        exp_csv = await client.get("/api/v1/export?format=csv&verified_only=true")
        assert exp_csv.status_code == 200
        assert "Apex Infra Fund II" in exp_csv.text

        exp_zip = await client.get("/api/v1/export?format=csv&include_schema=true&verified_only=true")
        assert exp_zip.status_code == 200
        with zipfile.ZipFile(io.BytesIO(exp_zip.content)) as zf:
            assert set(zf.namelist()) == {"data.csv", "schema.json"}

        exp_xlsx = await client.get("/api/v1/export?format=xlsx&verified_only=true")
        assert exp_xlsx.status_code == 200
        wb = openpyxl.load_workbook(io.BytesIO(exp_xlsx.content))
        assert wb.sheetnames == [
            "Schema_Dictionary",
            "Mapped_Data",
            "Period_Rollup_Summary",
            "Audit_Provenance",
        ]
        assert wb["Mapped_Data"].max_row > 1

        exp_pdf = await client.get("/api/v1/export?format=pdf&verified_only=true")
        assert exp_pdf.status_code == 200
        assert exp_pdf.content.startswith(b"%PDF")
