from __future__ import annotations

import asyncio
import json
import uuid
from datetime import date
from decimal import Decimal

from extractor.retrieval import ContextNode, ExtractionBundle
from extractor.schemas import (
    ExtractedEntity,
    ExtractedLineItemTable,
    ExtractedObservation,
    ExtractionBundleResult,
    TableColumn,
    TableRow,
)
from extractor.worker import process_single_bundle
from shared.embeddings import DeterministicMockEmbedder

Q1 = dict(period_start=date(2025, 1, 1), period_end=date(2025, 3, 31), period_granularity="quarter")


async def test_failed_checks_escalate_once_then_keep_good_rows_and_reject_bad_ones(db_pool, app_config) -> None:
    tag = uuid.uuid4().hex[:8]
    ent_name = f"QuarantineFund_{tag}"

    async with db_pool.acquire() as conn:
        doc_id = await conn.fetchval(
            """
            INSERT INTO staging.documents (file_hash, filename, file_path, status)
            VALUES ($1, $2, '/tmp/q.pdf', 'extracting')
            RETURNING doc_id
            """,
            f"hash_{tag}",
            f"quarantine_{tag}.pdf",
        )

    bundle = ExtractionBundle(
        doc_id=doc_id,
        filename=f"quarantine_{tag}.pdf",
        bundle_index=0,
        page_nums=[1],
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
            ),
            ContextNode(uuid.uuid4(), 1, "prose_snippet", "Disbursements", "Revenue was $10.0 million in Q1 2025.", "", None),
        ],
    )

    class FailingFallbackLLM:
        """Returns, on every attempt, a table whose total does not tie, one good observation and
        one observation whose value disagrees with its own quote."""

        def __init__(self) -> None:
            self.calls: list[str] = []

        async def extract_bundle(self, b, model_tier="primary", error_feedback=None, retry_of=None):
            self.calls.append(model_tier)
            table = ExtractedLineItemTable(statement_type="other", scope="consolidated",
                entity_name=ent_name, table_title="Broken Table", statement_section="Disbursements",
                currency="USD", unit_scale="millions", source_page=1,
                columns=[TableColumn(key="amt", header="Amount", period_label="Q1 2025", **Q1)],
                rows=[
                    TableRow(label="A", value_type="amount", cells={"amt": "10"}),
                    TableRow(label="Total", value_type="amount", is_total=True, sum_of_rows=[0], cells={"amt": "99"}),
                ],
            )
            good = ExtractedObservation(scope="consolidated",
                entity_name=ent_name, entity_type="fund", metric_name="Revenue", suggested_canonical_code="revenue",
                value_type="amount", value_raw=Decimal("10.0"), raw_display="$10.0 million", unit_scale="millions",
                currency="USD", period_label_raw="Q1 2025", source_page=1, **Q1,
            )
            neighbour = good.model_copy(update={"metric_name": "Fees", "suggested_canonical_code": "fees",
                                                "value_raw": Decimal("12.0")})
            res = ExtractionBundleResult(
                entities=[ExtractedEntity(name=ent_name, entity_type="fund")],
                observations=[good, neighbour],
                tables=[table],
            )
            return res, {"model_used": f"mock/{model_tier}", "prompt_tokens": 10, "completion_tokens": 10, "cost_usd": 0.0}

    llm = FailingFallbackLLM()
    embedder = DeterministicMockEmbedder("mock", app_config.embeddings.dimensions)
    outcome = await process_single_bundle(db_pool, app_config, embedder, llm, asyncio.Semaphore(2), bundle)
    assert llm.calls == ["primary", "fallback"]
    assert outcome["needs_human_review"] is True
    assert outcome["rejected_facts"] == 1  # the misquoted value; a total that does not tie only flags

    async with db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT line_label, value_normalized, checks::text, math_verified, needs_review, review_reasons
            FROM core.metric_observations WHERE source_doc_id = $1 ORDER BY line_label
            """,
            doc_id,
        )
        by = {r["line_label"]: r for r in rows}
        assert sorted(by) == ["A", "Revenue", "Total"]
        checks = json.loads(by["Revenue"]["checks"])
        assert checks["quote"] == "passed" and checks["on_page"] == "passed"
        assert by["Revenue"]["math_verified"] is False and by["Revenue"]["needs_review"] is False
        for label in ("A", "Total"):
            assert json.loads(by[label]["checks"])["table_total"] == "failed"
            assert by[label]["needs_review"] is True and list(by[label]["review_reasons"]) == ["table_total_failed"]

        rejected = await conn.fetch("SELECT reasons FROM staging.rejected_facts WHERE doc_id = $1", doc_id)
        assert len(rejected) == 1
        rx = await conn.fetch(
            "SELECT attempt, fallback_used, needs_human_review FROM staging.raw_extractions WHERE doc_id = $1 ORDER BY created_at",
            doc_id,
        )
        assert [(r["attempt"], r["fallback_used"], r["needs_human_review"]) for r in rx] == [
            ("primary", False, False), ("fallback", True, True)]
        tables = await conn.fetchval("SELECT count(*) FROM core.line_item_tables WHERE source_doc_id = $1", doc_id)
        assert tables == 1  # the identical table from both attempts is stored once
        await conn.execute("DELETE FROM staging.documents WHERE doc_id = $1", doc_id)


async def test_a_retry_replaces_the_first_reading_instead_of_adding_to_it(db_pool, app_config) -> None:
    tag = uuid.uuid4().hex[:8]
    ent_name = f"RetryFund_{tag}"
    async with db_pool.acquire() as conn:
        doc_id = await conn.fetchval(
            """
            INSERT INTO staging.documents (file_hash, filename, file_path, status)
            VALUES ($1, $2, '/tmp/r.pdf', 'extracting') RETURNING doc_id
            """,
            f"hash_{tag}", f"retry_{tag}.pdf",
        )
    bundle = ExtractionBundle(
        doc_id=doc_id, filename=f"retry_{tag}.pdf", bundle_index=0, page_nums=[1], primary_node_ids=[],
        nodes=[ContextNode(uuid.uuid4(), 1, "prose_snippet", None,
                           "Revenue was $10.0 million and fees were $4.0 million in Q1 2025.", "", None)],
    )

    class TwoReadings:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def extract_bundle(self, b, model_tier="primary", error_feedback=None, retry_of=None):
            self.calls.append(model_tier)
            revenue = ExtractedObservation(scope="consolidated",
                entity_name=ent_name, entity_type="fund", metric_name="Revenue", suggested_canonical_code="revenue",
                value_type="amount", value_raw=Decimal("10.0"), raw_display="$10.0 million", unit_scale="millions",
                currency="USD", period_label_raw="Q1 2025", source_page=1, **Q1,
            )
            if model_tier == "primary":
                # same revenue figure read with another scope, plus a misquoted value that forces the retry
                obs = [revenue.model_copy(update={"scope": "standalone"}),
                       revenue.model_copy(update={"metric_name": "Fees", "value_raw": Decimal("5.0"),
                                                  "raw_display": "$4.0 million"})]
            else:
                obs = [revenue, revenue.model_copy(update={"metric_name": "Fees", "suggested_canonical_code": "fees",
                                                           "value_raw": Decimal("4.0"), "raw_display": "$4.0 million"})]
            return ExtractionBundleResult(observations=obs), {"model_used": f"mock/{model_tier}", "prompt_tokens": 1,
                                                              "completion_tokens": 1, "cost_usd": 0.0}

    llm = TwoReadings()
    embedder = DeterministicMockEmbedder("mock", app_config.embeddings.dimensions)
    timings: dict = {}
    outcome = await process_single_bundle(db_pool, app_config, embedder, llm, asyncio.Semaphore(2), bundle, timings)
    assert llm.calls == ["primary", "fallback"]
    assert timings["retry_causes"] == {"quote": 1}
    assert outcome["rejected_facts"] == 0 and outcome["needs_human_review"] is False
    async with db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT o.line_label, o.value_normalized, x.attempt
            FROM core.metric_observations o JOIN staging.raw_extractions x ON x.extraction_id = o.source_extraction_id
            WHERE o.source_doc_id = $1 ORDER BY o.line_label
            """,
            doc_id,
        )
        # one row per figure, both from the retry; the first reading's revenue (other scope) is not kept
        assert [(r["line_label"], r["value_normalized"], r["attempt"]) for r in rows] == [
            ("Fees", Decimal("4000000.0"), "fallback"), ("Revenue", Decimal("10000000.0"), "fallback")]
        await conn.execute("DELETE FROM staging.documents WHERE doc_id = $1", doc_id)
