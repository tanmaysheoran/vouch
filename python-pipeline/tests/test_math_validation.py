from __future__ import annotations

import asyncio
import uuid
from decimal import Decimal

import pytest
from pydantic import ValidationError

from extractor.retrieval import ContextNode, ExtractionBundle
from extractor.schemas import (
    ExtractedEntity,
    ExtractedLineItemTable,
    ExtractedObservation,
    ExtractedTableRow,
    ExtractionBundleResult,
)
from extractor.worker import process_single_bundle
from shared.embeddings import DeterministicMockEmbedder


def test_pydantic_catches_sum_mismatch_and_parenthetical_negative() -> None:
    with pytest.raises(ValidationError, match="sum mismatch"):
        ExtractedLineItemTable(
            entity_name="Test Fund",
            table_title="Disbursements",
            rows=[
                ExtractedTableRow(line_label="Row A", values={"Amount": Decimal("10.0")}),
                ExtractedTableRow(line_label="Row B", values={"Amount": Decimal("5.0")}),
            ],
            reported_totals={"Amount": Decimal("25.0")},
        )

    with pytest.raises(ValidationError, match="Parenthetical negative"):
        ExtractedObservation(
            entity_name="Test Fund",
            metric_name="Fee Offset",
            suggested_canonical_code="fee_offset",
            value_raw=Decimal("2.5"),
            raw_display="(2.5)",
            is_negative_parenthetical=True,
            period_label_raw="Q1 2025",
        )


async def test_worker_triggers_fallback_and_quarantines_unverified_records(db_pool, app_config) -> None:
    test_tag = uuid.uuid4().hex[:8]
    ent_name = f"QuarantineFund_{test_tag}"

    async with db_pool.acquire() as conn:
        doc_id = await conn.fetchval(
            """
            INSERT INTO staging.documents (file_hash, filename, file_path, status)
            VALUES ($1, $2, '/tmp/q.pdf', 'extracting')
            RETURNING doc_id
            """,
            f"hash_{test_tag}",
            f"quarantine_{test_tag}.pdf",
        )

    bundle = ExtractionBundle(
        doc_id=doc_id,
        filename=f"quarantine_{test_tag}.pdf",
        bundle_index=0,
        primary_node_ids=[],
        nodes=[
            ContextNode(
                node_id=uuid.uuid4(),
                page_num=1,
                node_type="table",
                section_path="Disbursements",
                raw_content="| Row | Amount |\n| --- | --- |\n| A | 10 |\n| Total | 99 |",
                proxy_text="Disbursements",
                image_path=None,
            )
        ],
    )

    class FailingFallbackLLM:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def extract_bundle(self, b, model_tier="primary", error_feedback=None):
            self.calls.append(model_tier)
            # Construct table bypassing model_validator via model_construct to simulate
            # raw unverified output caught by worker's check_table_math
            bad_table = ExtractedLineItemTable.model_construct(
                entity_name=ent_name,
                table_title="Broken Table",
                statement_section="Disbursements",
                currency="USD",
                unit_scale="millions",
                period_label_raw="Q1 2025",
                period_start=None,
                period_end=None,
                period_granularity="quarter",
                column_headers=["Row", "Amount"],
                rows=[
                    ExtractedTableRow(line_label="A", values={"Amount": Decimal("10.0")}),
                ],
                reported_totals={"Amount": Decimal("99.0")},
                source_page=1,
                tolerance_rel=0.005,
                tolerance_abs=1.0,
            )
            res = ExtractionBundleResult.model_construct(
                entities=[ExtractedEntity(name=ent_name, entity_type="fund")],
                observations=[
                    ExtractedObservation(
                        entity_name=ent_name,
                        metric_name="Revenue",
                        suggested_canonical_code="revenue",
                        value_raw=Decimal("10.0"),
                        unit_scale="millions",
                        currency="USD",
                        period_label_raw="Q1 2025",
                        period_granularity="quarter",
                    )
                ],
                tables=[bad_table],
                notes="",
            )
            return res, {"model_used": f"mock/{model_tier}", "prompt_tokens": 10, "completion_tokens": 10, "cost_usd": 0.0}

    llm = FailingFallbackLLM()
    embedder = DeterministicMockEmbedder("mock", app_config.embeddings.dimensions)
    sem = asyncio.Semaphore(2)

    outcome = await process_single_bundle(db_pool, app_config, embedder, llm, sem, bundle)
    assert llm.calls == ["primary", "fallback"]
    assert outcome["needs_human_review"] is True
    assert outcome["promoted_observations"] == 0

    async with db_pool.acquire() as conn:
        obs_cnt = await conn.fetchval(
            "SELECT COUNT(*) FROM core.metric_observations WHERE source_doc_id = $1",
            doc_id,
        )
        assert obs_cnt == 0
        rx = await conn.fetchrow(
            "SELECT fallback_used, math_verified, needs_human_review FROM staging.raw_extractions WHERE doc_id = $1",
            doc_id,
        )
        assert rx["fallback_used"] is True
        assert rx["math_verified"] is False
        assert rx["needs_human_review"] is True
        # Cleanup
        await conn.execute("DELETE FROM staging.documents WHERE doc_id = $1", doc_id)
