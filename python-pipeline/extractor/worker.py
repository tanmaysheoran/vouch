from __future__ import annotations

import asyncio
import logging
import uuid
from collections import defaultdict
from decimal import Decimal
from typing import Any
from uuid import UUID

import asyncpg

from extractor.formula_engine.discovery import discover_and_evolve_formulas
from extractor.formula_engine.validator import (
    FormulaValidationReport,
    persist_formula_evaluations,
    validate_slice_against_active_formulas,
)
from extractor.llm_client import ModelAgnosticLLMClient
from extractor.promoter import promote_bundle_to_core, record_raw_extraction
from extractor.resolver import normalize_metric_code, normalize_period, resolve_entity
from extractor.retrieval import ExtractionBundle, assemble_document_bundles
from extractor.schemas import UNIT_MULTIPLIERS, ExtractionBundleResult, check_table_math
from shared.config import AppConfig, load_config
from shared.db import create_db_pool
from shared.embeddings import BaseEmbedder, create_embedder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("vouch.worker")


async def _validate_bundle(
    conn: asyncpg.Connection,
    cfg: AppConfig,
    result: ExtractionBundleResult,
) -> tuple[bool, bool, list[str], dict[tuple[str, str], FormulaValidationReport]]:
    math_errors: list[str] = []
    for tbl in result.tables:
        math_errors.extend(
            check_table_math(
                tbl,
                tol_rel=cfg.validation.math_tolerance_rel,
                tol_abs=cfg.validation.math_tolerance_abs,
            )
        )
    math_ok = len(math_errors) == 0

    # Group normalized metrics by (entity_name, period_slice, currency) for Layer B active formula validation
    grouped: dict[tuple[str, str, Any, Any, str, str], dict[str, Decimal]] = defaultdict(dict)
    entity_types: dict[str, str] = {}
    for obs in result.observations:
        if not obs.entity_name or not obs.entity_name.strip() or not obs.value_raw.is_finite():
            continue
        p_start, p_end, p_gran = normalize_period(
            obs.period_label_raw, obs.period_start, obs.period_end, obs.period_granularity
        )
        if p_start > p_end:
            p_start, p_end = p_end, p_start
        mult = UNIT_MULTIPLIERS.get(obs.unit_scale, Decimal("1"))
        val_norm = obs.value_raw * mult
        code = normalize_metric_code(obs.suggested_canonical_code or obs.metric_name)
        cur = obs.currency or ""
        grouped[(obs.entity_name, obs.entity_type, p_start, p_end, p_gran, cur)][code] = val_norm
        entity_types[obs.entity_name] = obs.entity_type

    formula_ok = True
    formula_errors: list[str] = []
    reports_by_slice: dict[tuple[str, str], FormulaValidationReport] = {}

    for (ent_name, ent_type, p_start, p_end, p_gran, cur), cand_metrics in grouped.items():
        # Look up existing entity_id if present without creating new rows on unverified data
        ent_row = await conn.fetchrow(
            "SELECT entity_id FROM core.entities WHERE lower(canonical_name) = lower($1)",
            ent_name.strip(),
        )
        ent_id = ent_row["entity_id"] if ent_row else None
        rep = await validate_slice_against_active_formulas(
            conn, ent_id, ent_type, ent_name, p_start, p_end, p_gran, cand_metrics, currency=cur
        )
        slice_key = f"{p_start}:{p_end}:{p_gran}:{cur}"
        reports_by_slice[(ent_name, slice_key)] = rep
        if not rep.passed:
            formula_ok = False
            formula_errors.extend(rep.error_messages)

    return math_ok, formula_ok, math_errors + formula_errors, reports_by_slice


async def process_single_bundle(
    pool: asyncpg.Pool,
    cfg: AppConfig,
    embedder: BaseEmbedder,
    llm_client: ModelAgnosticLLMClient,
    semaphore: asyncio.Semaphore,
    bundle: ExtractionBundle,
) -> dict[str, Any]:
    primary_error: Exception | None = None
    result: ExtractionBundleResult | None = None
    usage: dict[str, Any] = {}
    try:
        async with semaphore:
            result, usage = await llm_client.extract_bundle(bundle, model_tier="primary")
    except Exception as exc:
        primary_error = exc
        logger.warning(
            "Bundle %d of %s primary extraction failed (%s); escalating to fallback",
            bundle.bundle_index,
            bundle.filename,
            exc,
        )

    if result is not None:
        async with pool.acquire() as conn:
            math_ok, formula_ok, errors, reports = await _validate_bundle(conn, cfg, result)
    else:
        math_ok, formula_ok = False, False
        errors = [str(primary_error)]
        reports = {}

    fallback_used = False
    if not (math_ok and formula_ok):
        fallback_used = True
        tier = "vision" if bundle.image_paths else "fallback"
        logger.warning(
            "Bundle %d of %s failed validation (%s); retrying with tier=%s",
            bundle.bundle_index,
            bundle.filename,
            errors,
            tier,
        )
        try:
            async with semaphore:
                result, usage = await llm_client.extract_bundle(
                    bundle, model_tier=tier, error_feedback=errors
                )
            async with pool.acquire() as conn:
                math_ok, formula_ok, errors, reports = await _validate_bundle(conn, cfg, result)
        except Exception as exc:
            math_ok, formula_ok = False, False
            errors.append(f"Fallback {tier} failed: {exc}")
            if result is None:
                result = ExtractionBundleResult(notes="Fallback validation failed")
                usage = {"model_used": f"failed/{tier}", "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}

    needs_review = not (math_ok and formula_ok)
    async with pool.acquire() as conn:
        extraction_id = await record_raw_extraction(
            conn=conn,
            doc_id=bundle.doc_id,
            node_ids=bundle.primary_node_ids,
            usage=usage,
            bundle_result=result,
            math_verified=math_ok,
            formula_verified=formula_ok,
            validation_errors=errors,
            fallback_used=fallback_used,
            needs_human_review=needs_review,
        )

        if needs_review:
            entity_type_by_name = {
                e.name.strip().lower(): e.entity_type
                for e in result.entities
                if e.name and e.name.strip()
            }
            for o in result.observations:
                if o.entity_name and o.entity_name.strip():
                    entity_type_by_name.setdefault(o.entity_name.strip().lower(), o.entity_type)

            # Record failed formula evaluations for audit without polluting core.metric_observations
            for (ent_name, slice_key), rep in reports.items():
                if not rep.evaluations or not ent_name or not ent_name.strip():
                    continue
                etype = entity_type_by_name.get(ent_name.strip().lower(), "unknown")
                ent_id = await resolve_entity(conn, embedder, ent_name, entity_type=etype)
                p_start_s, p_end_s, p_gran, *_ = slice_key.split(":", 3)
                from datetime import date

                await persist_formula_evaluations(
                    conn,
                    ent_id,
                    date.fromisoformat(p_start_s),
                    date.fromisoformat(p_end_s),
                    p_gran,
                    rep.evaluations,
                    triggered_retry=fallback_used,
                )
            return {
                "extraction_id": str(extraction_id),
                "promoted_observations": 0,
                "newly_discovered_metrics": [],
                "needs_human_review": True,
            }

        promo = await promote_bundle_to_core(
            conn=conn,
            embedder=embedder,
            doc_id=bundle.doc_id,
            extraction_id=extraction_id,
            bundle_result=result,
            math_verified=math_ok,
            formula_reports_by_slice=reports,
            triggered_retry=fallback_used,
        )
        return {
            "extraction_id": str(extraction_id),
            **promo,
            "needs_human_review": False,
        }


async def process_document(
    pool: asyncpg.Pool,
    cfg: AppConfig,
    embedder: BaseEmbedder,
    llm_client: ModelAgnosticLLMClient,
    semaphore: asyncio.Semaphore,
    doc_id: UUID,
    filename: str,
) -> None:
    try:
        async with pool.acquire() as conn:
            bundles = await assemble_document_bundles(
                conn, doc_id, filename, embedder, cfg.retrieval
            )

        results = await asyncio.gather(
            *[
                process_single_bundle(pool, cfg, embedder, llm_client, semaphore, b)
                for b in bundles
            ]
        )

        all_new_metrics: list[str] = []
        total_obs = 0
        for r in results:
            total_obs += r["promoted_observations"]
            for m in r["newly_discovered_metrics"]:
                if m not in all_new_metrics:
                    all_new_metrics.append(m)

        async with pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE staging.documents
                SET status = 'mapped',
                    worker_id = NULL,
                    locked_at = NULL,
                    error_log = NULL,
                    updated_at = now()
                WHERE doc_id = $1
                """,
                doc_id,
            )

            if total_obs > 0 and (
                cfg.validation.auto_discover_on_new_metrics or all_new_metrics
            ):
                await discover_and_evolve_formulas(
                    conn=conn,
                    llm_client=llm_client,
                    trigger_reason="new_metrics" if all_new_metrics else "new_observations",
                    new_metrics_detected=all_new_metrics,
                    min_samples=cfg.validation.formula_min_samples,
                    min_pass_rate=cfg.validation.formula_min_pass_rate,
                )

        logger.info(
            "Mapped %s (doc_id=%s, bundles=%d, observations=%d, new_metrics=%s)",
            filename,
            doc_id,
            len(bundles),
            total_obs,
            all_new_metrics,
        )
    except Exception as exc:
        logger.exception("Failed processing doc %s (%s): %s", filename, doc_id, exc)
        async with pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE staging.documents
                SET status = 'failed',
                    worker_id = NULL,
                    locked_at = NULL,
                    error_log = $2,
                    updated_at = now()
                WHERE doc_id = $1
                """,
                doc_id,
                str(exc),
            )


async def claim_parsed_documents(
    pool: asyncpg.Pool, worker_id: str, limit: int = 4
) -> list[asyncpg.Record]:
    async with pool.acquire() as conn:
        return await conn.fetch(
            """
            UPDATE staging.documents
            SET status = 'extracting',
                worker_id = $1,
                locked_at = now(),
                attempt_count = attempt_count + 1,
                updated_at = now()
            WHERE doc_id IN (
                SELECT doc_id
                FROM staging.documents
                WHERE status = 'parsed'
                ORDER BY created_at ASC
                FOR UPDATE SKIP LOCKED
                LIMIT $2
            )
            RETURNING doc_id, filename
            """,
            worker_id,
            limit,
        )


async def run_worker_loop() -> None:
    cfg = load_config()
    pool = await create_db_pool(cfg.database_url)
    embedder = create_embedder(cfg.embeddings)
    llm_client = ModelAgnosticLLMClient(
        cfg.llm, mock_mode=cfg.mock_llm_mode, vision_cfg=cfg.vision
    )
    semaphore = asyncio.Semaphore(cfg.llm.max_concurrent_calls)
    worker_id = f"python-worker-{uuid.uuid4()}"
    max_docs = max(1, cfg.llm.max_concurrent_docs)

    logger.info(
        "Starting python-worker (max_concurrent_docs=%d, max_concurrent_llm=%d, mock_llm=%s, embedding=%s:%s, vision=%s)",
        max_docs,
        cfg.llm.max_concurrent_calls,
        cfg.mock_llm_mode,
        cfg.embeddings.provider,
        cfg.embeddings.model,
        cfg.vision.attach_page_images,
    )

    tick = 0
    active_tasks: set[asyncio.Task[None]] = set()
    try:
        while True:
            done_tasks = {t for t in active_tasks if t.done()}
            for dt in done_tasks:
                active_tasks.discard(dt)
                try:
                    dt.result()
                except Exception as exc:
                    logger.exception("Unhandled document task error: %s", exc)

            if tick % 30 == 0:
                async with pool.acquire() as conn:
                    await conn.execute(
                        """
                        UPDATE staging.documents
                        SET status = 'parsed', worker_id = NULL, locked_at = NULL, updated_at = now()
                        WHERE status = 'extracting' AND locked_at < now() - interval '15 minutes'
                        """
                    )
            tick += 1

            available = max_docs - len(active_tasks)
            if available > 0:
                docs = await claim_parsed_documents(pool, worker_id, limit=available)
                for row in docs:
                    task = asyncio.create_task(
                        process_document(
                            pool,
                            cfg,
                            embedder,
                            llm_client,
                            semaphore,
                            row["doc_id"],
                            row["filename"],
                        )
                    )
                    active_tasks.add(task)

            if not active_tasks:
                await asyncio.sleep(1.0)
            else:
                await asyncio.wait(
                    active_tasks,
                    timeout=1.0,
                    return_when=asyncio.FIRST_COMPLETED,
                )
    finally:
        for t in active_tasks:
            t.cancel()
        await pool.close()


if __name__ == "__main__":
    asyncio.run(run_worker_loop())
