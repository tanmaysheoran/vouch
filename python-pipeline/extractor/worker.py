from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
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


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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
    timings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # timings is filled in place (stage durations in ms) so the return value stays unchanged
    tm: dict[str, Any] = timings if timings is not None else {}
    t_bundle = time.perf_counter()
    tm["bundle_index"] = bundle.bundle_index
    tm["pages"] = list(bundle.page_nums)
    tm["nodes"] = len(bundle.nodes)
    tm["primary_node_ids"] = [str(n) for n in bundle.primary_node_ids]
    tm["node_ids"] = [str(n.node_id) for n in bundle.nodes]
    primary_error: Exception | None = None
    result: ExtractionBundleResult | None = None
    usage: dict[str, Any] = {}
    primary_tm: dict[str, Any] = {"tier": "primary"}
    tm["primary"] = primary_tm
    t0 = time.perf_counter()
    try:
        async with semaphore:
            t1 = time.perf_counter()
            primary_tm["sem_wait_ms"] = _ms(t1 - t0)
            try:
                result, usage = await llm_client.extract_bundle(bundle, model_tier="primary")
            finally:
                primary_tm["llm_ms"] = _ms(time.perf_counter() - t1)
    except Exception as exc:
        primary_tm["error"] = type(exc).__name__
        primary_error = exc
        logger.warning(
            "Bundle %d of %s primary extraction failed (%s); escalating to fallback",
            bundle.bundle_index,
            bundle.filename,
            exc,
        )

    if result is not None:
        t0 = time.perf_counter()
        async with pool.acquire() as conn:
            t1 = time.perf_counter()
            math_ok, formula_ok, errors, reports = await _validate_bundle(conn, cfg, result)
        primary_tm["pool_wait_ms"] = _ms(t1 - t0)
        primary_tm["validate_ms"] = _ms(time.perf_counter() - t1)
        primary_tm["valid"] = math_ok and formula_ok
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
        retry_tm: dict[str, Any] = {"tier": tier}
        tm["fallback"] = retry_tm
        try:
            t0 = time.perf_counter()
            async with semaphore:
                t1 = time.perf_counter()
                retry_tm["sem_wait_ms"] = _ms(t1 - t0)
                try:
                    result, usage = await llm_client.extract_bundle(
                        bundle, model_tier=tier, error_feedback=errors
                    )
                finally:
                    retry_tm["llm_ms"] = _ms(time.perf_counter() - t1)
            t0 = time.perf_counter()
            async with pool.acquire() as conn:
                t1 = time.perf_counter()
                math_ok, formula_ok, errors, reports = await _validate_bundle(conn, cfg, result)
            retry_tm["pool_wait_ms"] = _ms(t1 - t0)
            retry_tm["validate_ms"] = _ms(time.perf_counter() - t1)
            retry_tm["valid"] = math_ok and formula_ok
        except Exception as exc:
            retry_tm["error"] = type(exc).__name__
            math_ok, formula_ok = False, False
            errors.append(f"Fallback {tier} failed: {exc}")
            if result is None:
                result = ExtractionBundleResult(notes="Fallback validation failed")
                usage = {"model_used": f"failed/{tier}", "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}

    needs_review = not (math_ok and formula_ok)
    tm["needs_review"] = needs_review
    tm["prompt_tokens"] = int(usage.get("prompt_tokens", 0) or 0)
    tm["completion_tokens"] = int(usage.get("completion_tokens", 0) or 0)
    t0 = time.perf_counter()
    async with pool.acquire() as conn:
        t1 = time.perf_counter()
        tm["record_pool_wait_ms"] = _ms(t1 - t0)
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
        tm["extraction_id"] = str(extraction_id)
        tm["record_ms"] = _ms(time.perf_counter() - t1)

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
            tm["total_ms"] = _ms(time.perf_counter() - t_bundle)
            return {
                "extraction_id": str(extraction_id),
                "promoted_observations": 0,
                "newly_discovered_metrics": [],
                "needs_human_review": True,
            }

        promote_tm: dict[str, Any] = {}
        tm["promote"] = promote_tm
        t0 = time.perf_counter()
        promo = await promote_bundle_to_core(
            conn=conn,
            embedder=embedder,
            doc_id=bundle.doc_id,
            extraction_id=extraction_id,
            bundle_result=result,
            math_verified=math_ok,
            formula_reports_by_slice=reports,
            triggered_retry=fallback_used,
            timings=promote_tm,
        )
        promote_tm["total_ms"] = _ms(time.perf_counter() - t0)
        tm["total_ms"] = _ms(time.perf_counter() - t_bundle)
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
    t_start = time.perf_counter()
    tm: dict[str, Any] = {"claimed_at": _utc_now_iso(), "status": "extracting"}
    bundle_tms: list[dict[str, Any]] = []
    try:
        t0 = time.perf_counter()
        async with pool.acquire() as conn:
            t1 = time.perf_counter()
            bundles = await assemble_document_bundles(
                conn, doc_id, filename, embedder, cfg.retrieval
            )
        tm["retrieval_pool_wait_ms"] = _ms(t1 - t0)
        tm["retrieval_ms"] = _ms(time.perf_counter() - t1)

        bundle_tms = [{} for _ in bundles]
        t0 = time.perf_counter()
        results = await asyncio.gather(
            *[
                process_single_bundle(pool, cfg, embedder, llm_client, semaphore, b, bundle_tms[i])
                for i, b in enumerate(bundles)
            ]
        )
        tm["bundles_ms"] = _ms(time.perf_counter() - t0)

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
            tm["status"] = "mapped"
            tm["to_mapped_ms"] = _ms(time.perf_counter() - t_start)
            tm["mapped_at"] = _utc_now_iso()

            if total_obs > 0 and (
                cfg.validation.auto_discover_on_new_metrics or all_new_metrics
            ):
                disc_tm: dict[str, Any] = {}
                tm["discovery"] = disc_tm
                t0 = time.perf_counter()
                await discover_and_evolve_formulas(
                    conn=conn,
                    llm_client=llm_client,
                    trigger_reason="new_metrics" if all_new_metrics else "new_observations",
                    new_metrics_detected=all_new_metrics,
                    min_samples=cfg.validation.formula_min_samples,
                    min_pass_rate=cfg.validation.formula_min_pass_rate,
                    timings=disc_tm,
                )
                disc_tm["total_ms"] = _ms(time.perf_counter() - t0)

        logger.info(
            "Mapped %s (doc_id=%s, bundles=%d, observations=%d, new_metrics=%s)",
            filename,
            doc_id,
            len(bundles),
            total_obs,
            all_new_metrics,
        )
    except Exception as exc:
        tm["status"] = "failed"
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
    finally:
        tm["total_ms"] = _ms(time.perf_counter() - t_start)
        tm["finished_at"] = _utc_now_iso()
        tm["bundles"] = bundle_tms
        await _record_document_timings(pool, doc_id, filename, tm)


def _summarize_timings(tm: dict[str, Any]) -> dict[str, Any]:
    bundles = tm.get("bundles", [])
    calls = [c for b in bundles for c in (b.get("primary"), b.get("fallback")) if c]
    promotes = [b["promote"] for b in bundles if b.get("promote")]
    disc = tm.get("discovery") or {}
    return {
        "status": tm.get("status"),
        "bundles": len(bundles),
        "llm_calls": len(calls),
        "fallbacks": sum(1 for b in bundles if b.get("fallback")),
        "review": sum(1 for b in bundles if b.get("needs_review")),
        "retrieval_ms": tm.get("retrieval_ms"),
        "sem_wait_ms_sum": round(sum(c.get("sem_wait_ms", 0) for c in calls), 1),
        "sem_wait_ms_max": max((c.get("sem_wait_ms", 0) for c in calls), default=0),
        "llm_ms_sum": round(sum(c.get("llm_ms", 0) for c in calls), 1),
        "llm_ms_max": max((c.get("llm_ms", 0) for c in calls), default=0),
        "validate_ms_sum": round(sum(c.get("validate_ms", 0) for c in calls), 1),
        "promote_lock_wait_ms_sum": round(sum(p.get("lock_wait_ms", 0) for p in promotes), 1),
        "promote_lock_wait_ms_max": max((p.get("lock_wait_ms", 0) for p in promotes), default=0),
        "promote_lock_held_ms_sum": round(sum(p.get("lock_held_ms", 0) for p in promotes), 1),
        "discovery_lock_wait_ms": disc.get("lock_wait_ms"),
        "discovery_lock_held_ms": disc.get("lock_held_ms"),
        "discovery_llm_ms": disc.get("llm_ms"),
        "discovery_backtest_ms": disc.get("backtest_ms"),
        "to_mapped_ms": tm.get("to_mapped_ms"),
        "total_ms": tm.get("total_ms"),
    }


async def _record_document_timings(
    pool: asyncpg.Pool, doc_id: UUID, filename: str, tm: dict[str, Any]
) -> None:
    summary = _summarize_timings(tm)
    tm["summary"] = summary
    logger.info(
        "Stage timings %s (doc_id=%s, %s)",
        filename,
        doc_id,
        ", ".join(f"{k}={v}" for k, v in summary.items()),
    )
    try:
        async with pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE staging.documents
                SET stage_timings = COALESCE(stage_timings, '{}'::jsonb) || jsonb_build_object('python', $2::jsonb)
                WHERE doc_id = $1
                """,
                doc_id,
                json.dumps(tm, default=str),
            )
    except Exception as exc:
        logger.warning("Could not record stage timings for %s: %s", filename, exc)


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
