from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import logging
import subprocess
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any
from uuid import UUID

import asyncpg

from extractor.formula_engine.backtester import backtest_all_candidates
from extractor.formula_engine.discovery import FORMULA_DISCOVERY_LOCK, discover_and_evolve_formulas
from extractor.facts import (
    BuildContext,
    CandidateFact,
    Issue,
    build_facts,
    check_facts,
    check_table_totals,
    coverage_issue,
    feedback_lines,
    reporting_currency,
)
from extractor.formula_engine.observations import ObservationSlice, candidate_slice
from extractor.formula_engine.validator import FormulaReports, validate_slice_against_active_formulas
from extractor.llm_client import ModelAgnosticLLMClient
from extractor.llm_replay import normalize_prompt_context
from extractor.promoter import (
    promote_bundle_to_core,
    record_raw_extraction,
    record_rejected_cells,
    record_rejected_facts,
)
from extractor.retrieval import ContextNode, ExtractionBundle, assemble_document_bundles
from extractor.schemas import ExtractionBundleResult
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


@dataclass
class AttemptEvaluation:
    result: ExtractionBundleResult
    facts: list[CandidateFact]
    issues: list[Issue]
    reports: FormulaReports
    notes: list[Issue] | None = None
    rejected_cells: list[dict[str, Any]] | None = None

    @property
    def failed(self) -> list[CandidateFact]:
        return [f for f in self.facts if not f.passed]

    @property
    def passed(self) -> list[CandidateFact]:
        return [f for f in self.facts if f.passed]

    @property
    def clean(self) -> bool:
        return not self.failed and not self.issues

    def retry_causes(self) -> dict[str, int]:
        """What would make this attempt retried: failed-check classes and issue classes."""
        causes: dict[str, int] = defaultdict(int)
        for f in self.failed:
            for cls in dict.fromkeys(f.failure_classes):
                causes[cls] += 1
        for i in self.issues:
            causes[i.cls] += 1
        return dict(causes)


@functools.lru_cache(maxsize=512)
def _pdf_page_text(pdf_path: str, page: int) -> str:
    """The PDF's own text layer for one page in layout mode, so a row's label and its numbers
    stay on one line ('' if the file or the tool is unavailable)."""
    try:
        proc = subprocess.run(
            ["pdftotext", "-layout", "-f", str(page), "-l", str(page), pdf_path, "-"],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return proc.stdout if proc.returncode == 0 else ""


async def _pdf_text_for(pdf_path: str, pages: list[int]) -> dict[int, str]:
    if not pdf_path:
        return {}
    texts = await asyncio.gather(*(asyncio.to_thread(_pdf_page_text, pdf_path, p) for p in pages))
    return dict(zip(pages, texts))


async def _evaluate(
    conn: asyncpg.Connection,
    cfg: AppConfig,
    bundle: ExtractionBundle,
    result: ExtractionBundleResult,
) -> AttemptEvaluation:
    """Builds facts from the model result and runs every deterministic check on them."""
    built = build_facts(result, BuildContext(continued_from=dict(bundle.continued_from)))
    facts, issues = built.facts, built.issues
    cited = sorted({f.source_page for f in facts})
    page_nodes = [
        ContextNode(r["node_id"], r["page_num"], r["node_type"], None, r["raw_content"], "", None)
        for r in await conn.fetch(
            """
            SELECT node_id, page_num, node_type, raw_content
            FROM staging.nodes
            WHERE doc_id = $1 AND page_num = ANY($2::int[])
            ORDER BY page_num, reading_order NULLS LAST, node_id
            """,
            bundle.doc_id,
            cited,
        )
    ] if cited else []
    pdf_text = await _pdf_text_for(bundle.file_path, cited)
    # pure computation over the page text; off the event loop so other bundles' calls keep moving
    await asyncio.to_thread(check_facts, facts, bundle.nodes, bundle.page_nums, page_nodes=page_nodes,
                            pdf_text=pdf_text, doc_currency=bundle.doc_currency)
    built.notes.extend(check_table_totals(result, facts, cfg.validation.math_tolerance_rel,
                                          cfg.validation.math_tolerance_abs))
    coverage = coverage_issue(result, facts, bundle.nodes)
    if coverage:
        issues.append(coverage)
    reports = await _check_formulas(conn, facts)
    return AttemptEvaluation(result=result, facts=facts, issues=issues, reports=reports,
                             notes=built.notes, rejected_cells=built.rejected_cells)


async def _check_formulas(
    conn: asyncpg.Connection, facts: list[CandidateFact]
) -> FormulaReports:
    """Check top-level facts with printed codes, keeping their observed grains separate."""
    grouped: dict[tuple[str, str, ObservationSlice], dict[str, set[Decimal]]] = defaultdict(
        lambda: defaultdict(set))
    members: dict[tuple, dict[str, list[CandidateFact]]] = defaultdict(lambda: defaultdict(list))
    for f in facts:
        f.checks.setdefault("formula", "not_applicable")
        grain = candidate_slice(f)
        if (grain is None or grain.scope not in ("consolidated", "standalone")
                or grain.scope_name or f.checks.get("metric_code") != "model" or not f.passed):
            continue
        key = (f.entity_name, f.entity_type, grain)
        grouped[key][f.metric_code].add(f.value_normalized)
        members[key][f.metric_code].append(f)

    reports: FormulaReports = {}
    for key, codes in grouped.items():
        ent_name, ent_type, grain = key
        cand = {code: next(iter(vals)) for code, vals in codes.items() if len(vals) == 1}
        if not cand:
            continue
        ent_row = await conn.fetchrow(
            "SELECT entity_id FROM core.entities WHERE lower(canonical_name) = lower($1)", ent_name.strip()
        )
        rep = await validate_slice_against_active_formulas(
            conn, ent_row["entity_id"] if ent_row else None, ent_type, ent_name,
            grain.start, grain.end, grain.granularity, cand, currency=grain.currency,
            scope=grain.scope, scope_name=grain.scope_name, unit=grain.unit,
            value_type=grain.value_type, ambiguous_codes=set(codes) - cand.keys(),
        )
        reports[key] = rep
        for ev in rep.evaluations:
            involved = [ev.target_metric_code, *ev.input_snapshot.keys()]
            for code in involved:
                for f in members[key].get(code, []):
                    if ev.passed:
                        if f.checks.get("formula") != "failed":
                            f.checks["formula"] = "passed"
                    else:
                        f.checks["formula"] = "failed"
                        f.fail(
                            "formula",
                            f"active formula '{ev.formula_name}' ({ev.target_metric_code} = {ev.expression}) "
                            f"fails: expected {ev.expected_value}, got {ev.actual_value}")
    return reports


def _count_classes(items: list[Issue]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for i in items:
        out[i.cls] += 1
    return dict(out)


async def _call_llm(
    llm_client: ModelAgnosticLLMClient,
    semaphore: asyncio.Semaphore,
    bundle: ExtractionBundle,
    tier: str,
    feedback: list[str] | None,
    tm: dict[str, Any],
    retry_of: str | None = None,
) -> tuple[ExtractionBundleResult | None, dict[str, Any], Exception | None]:
    t0 = time.perf_counter()
    try:
        async with semaphore:
            t1 = time.perf_counter()
            tm["sem_wait_ms"] = _ms(t1 - t0)
            try:
                result, usage = await llm_client.extract_bundle(bundle, model_tier=tier, error_feedback=feedback,
                                                                retry_of=retry_of)
            finally:
                tm["llm_ms"] = _ms(time.perf_counter() - t1)
        return result, usage, None
    except Exception as exc:
        tm["error"] = type(exc).__name__
        return None, {"model_used": f"failed/{tier}", "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}, exc


async def process_single_bundle(
    pool: asyncpg.Pool,
    cfg: AppConfig,
    embedder: BaseEmbedder,
    llm_client: ModelAgnosticLLMClient,
    semaphore: asyncio.Semaphore,
    bundle: ExtractionBundle,
    timings: dict[str, Any] | None = None,
    promote_after: asyncio.Event | None = None,
    promoted: asyncio.Event | None = None,
    previous_document: asyncio.Task[None] | None = None,
) -> dict[str, Any]:
    """Extract, check, escalate once with the specific failures, then store what passed.

    The retry is a second reading of the whole bundle and replaces the first: only the final
    attempt's facts are stored (the first attempt's are kept in raw_extractions only), so a
    retry never stores a second copy of the same cell. If the retry call itself fails, the first
    attempt stands. Facts that fail a check in the final attempt go to staging.rejected_facts
    with their reasons, and the bundle is flagged for review. A failing row never takes the
    bundle's good rows with it.
    """
    # timings is filled in place (stage durations in ms) so the return value stays unchanged
    tm: dict[str, Any] = timings if timings is not None else {}
    t_bundle = time.perf_counter()
    tm["bundle_index"] = bundle.bundle_index
    tm["pages"] = list(bundle.page_nums)
    tm["nodes"] = len(bundle.nodes)
    tm["primary_node_ids"] = [str(n) for n in bundle.primary_node_ids]
    tm["node_ids"] = [str(n.node_id) for n in bundle.nodes]

    attempts: list[tuple[str, ExtractionBundleResult | None, dict[str, Any], Exception | None, AttemptEvaluation | None]] = []

    primary_tm: dict[str, Any] = {"tier": "primary"}
    tm["primary"] = primary_tm
    result, usage, error = await _call_llm(llm_client, semaphore, bundle, "primary", None, primary_tm)
    if error is not None:
        logger.warning("Bundle %d of %s primary extraction failed (%s); escalating",
                       bundle.bundle_index, bundle.filename, error)
    evaluation = None
    if result is not None:
        t0 = time.perf_counter()
        async with pool.acquire() as conn:
            t1 = time.perf_counter()
            evaluation = await _evaluate(conn, cfg, bundle, result)
        primary_tm["pool_wait_ms"] = _ms(t1 - t0)
        primary_tm["validate_ms"] = _ms(time.perf_counter() - t1)
        primary_tm["valid"] = evaluation.clean
        primary_tm["facts"] = len(evaluation.facts)
        primary_tm["facts_failed"] = len(evaluation.failed)
    attempts.append(("primary", result, usage, error, evaluation))

    if evaluation is None or not evaluation.clean:
        tm["retry_causes"] = evaluation.retry_causes() if evaluation else {"call_failed": 1}
        tier = "vision" if bundle.image_paths else "fallback"
        feedback = feedback_lines(evaluation.facts, evaluation.issues) if evaluation else [str(error)]
        logger.warning("Bundle %d of %s: %d check failure(s); retrying with tier=%s",
                       bundle.bundle_index, bundle.filename, len(feedback), tier)
        retry_tm: dict[str, Any] = {"tier": tier}
        tm["fallback"] = retry_tm
        first_answer = result.model_dump_json() if result is not None else f"error: {error}"
        retry_of = hashlib.sha256(normalize_prompt_context(first_answer).encode("utf-8")).hexdigest()
        r2, u2, e2 = await _call_llm(llm_client, semaphore, bundle, tier, feedback, retry_tm, retry_of=retry_of)
        ev2 = None
        if r2 is not None:
            t0 = time.perf_counter()
            async with pool.acquire() as conn:
                t1 = time.perf_counter()
                ev2 = await _evaluate(conn, cfg, bundle, r2)
            retry_tm["pool_wait_ms"] = _ms(t1 - t0)
            retry_tm["validate_ms"] = _ms(time.perf_counter() - t1)
            retry_tm["valid"] = ev2.clean
            retry_tm["facts"] = len(ev2.facts)
            retry_tm["facts_failed"] = len(ev2.failed)
        attempts.append((tier, r2, u2, e2, ev2))

    final_eval = next((ev for _, _, _, _, ev in reversed(attempts) if ev is not None), None)
    rejected = final_eval.failed if final_eval else []
    final_issues = list(final_eval.issues) if final_eval else []
    if final_eval is None:
        final_issues = [f"extraction failed: {e}" for _, _, _, e, _ in attempts if e is not None]
    needs_review = bool(rejected) or bool(final_issues) or any(f.review_reasons for f in (final_eval.facts if final_eval else []))
    fallback_used = len(attempts) > 1
    tm["needs_review"] = needs_review
    tm["prompt_tokens"] = sum(int(u.get("prompt_tokens", 0) or 0) for _, _, u, _, _ in attempts)
    tm["completion_tokens"] = sum(int(u.get("completion_tokens", 0) or 0) for _, _, u, _, _ in attempts)

    # A document's bundles are stored in bundle order (their model calls still run at once), so
    # which of two readings of one printed cell is kept does not depend on which call finished first.
    if promote_after is not None or previous_document is not None:
        t0 = time.perf_counter()
        if previous_document is not None:
            await asyncio.shield(previous_document)
        else:
            await promote_after.wait()
        tm["promote_order_wait_ms"] = _ms(time.perf_counter() - t0)
    try:
        return await _record_and_promote(pool, embedder, bundle, attempts, final_eval, rejected, final_issues,
                                         needs_review, fallback_used, tm, t_bundle)
    finally:
        if promoted is not None:
            promoted.set()


async def _record_and_promote(pool, embedder, bundle, attempts, final_eval, rejected, final_issues,
                              needs_review, fallback_used, tm, t_bundle) -> dict[str, Any]:
    t0 = time.perf_counter()
    async with pool.acquire() as conn:
        t1 = time.perf_counter()
        tm["record_pool_wait_ms"] = _ms(t1 - t0)
        extraction_ids: list[UUID] = []
        for i, (tier, res, use, err, ev) in enumerate(attempts):
            last = i == len(attempts) - 1
            errors = ([str(err)] if err else []) + (feedback_lines(ev.facts, ev.issues, limit=200) if ev else [])
            extraction_ids.append(await record_raw_extraction(
                conn=conn,
                doc_id=bundle.doc_id,
                node_ids=bundle.primary_node_ids,
                usage=use,
                bundle_result=res or ExtractionBundleResult(notes=f"{tier} call failed"),
                math_verified=bool(ev) and not any(f.checks.get("table_total") == "failed" for f in ev.facts),
                formula_verified=bool(ev) and not any(f.checks.get("formula") == "failed" for f in ev.facts),
                validation_errors=errors,
                fallback_used=i > 0,
                needs_human_review=needs_review if last else False,
                attempt=tier,
            ))
        tm["extraction_id"] = str(extraction_ids[-1])
        tm["extraction_ids"] = [str(x) for x in extraction_ids]
        final_idx = max(i for i, a in enumerate(attempts) if a[4] is not None) if final_eval else None
        if rejected:
            await record_rejected_facts(conn, bundle.doc_id, [(f, extraction_ids[final_idx]) for f in rejected])
        tm["record_ms"] = _ms(time.perf_counter() - t1)

        to_store: list[tuple[CandidateFact, UUID]] = []
        tables = []
        reports: FormulaReports = {}
        entities = []
        if final_eval is not None:
            ev, xid = final_eval, extraction_ids[final_idx]
            to_store = [(f, xid) for f in ev.passed]
            math_ok = not any(f.checks.get("table_total") == "failed" for f in ev.facts)
            tables = [(t, xid, math_ok) for t in ev.result.tables]
            reports = dict(ev.reports)
            entities = list(ev.result.entities)
            tm["notes"] = _count_classes(ev.notes or [])
            tm["rejected_cells"] = len(ev.rejected_cells or [])
            if ev.rejected_cells:
                await record_rejected_cells(conn, bundle.doc_id, xid, ev.rejected_cells)
        tm["facts_stored_candidates"] = len(to_store)
        tm["facts_rejected"] = len(rejected)

        promote_tm: dict[str, Any] = {}
        tm["promote"] = promote_tm
        t0 = time.perf_counter()
        promo = await promote_bundle_to_core(
            conn=conn,
            embedder=embedder,
            doc_id=bundle.doc_id,
            facts=to_store,
            tables=tables,
            entities=entities,
            formula_reports_by_slice=reports,
            triggered_retry=fallback_used,
            timings=promote_tm,
        )
        promote_tm["total_ms"] = _ms(time.perf_counter() - t0)
        tm["facts_inserted"] = promo["promoted_observations"]
        tm["facts_duplicate"] = promo["duplicate_observations"]
        tm["same_cell_readings"] = promo["same_cell_readings"]
        tm["conflict_rows"] = promo["conflict_rows"]
        tm["total_ms"] = _ms(time.perf_counter() - t_bundle)
        return {
            "extraction_id": str(extraction_ids[-1]),
            **promo,
            "rejected_facts": len(rejected),
            "needs_human_review": needs_review,
        }


async def process_document(
    pool: asyncpg.Pool,
    cfg: AppConfig,
    embedder: BaseEmbedder,
    llm_client: ModelAgnosticLLMClient,
    semaphore: asyncio.Semaphore,
    doc_id: UUID,
    filename: str,
    previous_document: asyncio.Task[None] | None = None,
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
            doc_currency = reporting_currency(
                (r["page_num"], r["raw_content"]) for r in await conn.fetch(
                    """
                    SELECT page_num, raw_content FROM staging.nodes
                    WHERE doc_id = $1 AND raw_content ~* '(presented|expressed|reported|stated|denominated|prepared) in|currency|in (millions|thousands|billions|crores|lakhs)'
                    ORDER BY page_num, reading_order NULLS LAST, node_id
                    """,
                    doc_id,
                )
            )
        for b in bundles:
            b.doc_currency = doc_currency
        tm["reporting_currency"] = list(doc_currency) if doc_currency else None
        tm["retrieval_pool_wait_ms"] = _ms(t1 - t0)
        tm["retrieval_ms"] = _ms(time.perf_counter() - t1)

        bundle_tms = [{} for _ in bundles]
        gates = [asyncio.Event() for _ in bundles]
        t0 = time.perf_counter()
        # Let LLM calls run concurrently, while deterministic eval commits documents in
        # input order. Entity aliases and metric definitions are shared across documents.
        async with asyncio.TaskGroup() as bundle_tasks:
            tasks = [
                bundle_tasks.create_task(
                    process_single_bundle(
                        pool, cfg, embedder, llm_client, semaphore, b, bundle_tms[i],
                        promote_after=gates[i - 1] if i else None, promoted=gates[i],
                        previous_document=previous_document if i == 0 else None,
                    )
                )
                for i, b in enumerate(bundles)
            ]
        results = [task.result() for task in tasks]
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

            # formula discovery no longer runs here: see run_discovery_when_idle

        logger.info(
            "Mapped %s (doc_id=%s, bundles=%d, observations=%d, new_metrics=%s)",
            filename,
            doc_id,
            len(bundles),
            total_obs,
            all_new_metrics,
        )
    except Exception as exc:
        cause = exc.exceptions[0] if isinstance(exc, ExceptionGroup) else exc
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
                str(cause),
            )
    finally:
        if previous_document is not None:
            await asyncio.shield(previous_document)
        tm["total_ms"] = _ms(time.perf_counter() - t_start)
        tm["finished_at"] = _utc_now_iso()
        tm["bundles"] = bundle_tms
        await _record_document_timings(pool, doc_id, filename, tm)


def _sum_dicts(dicts: Any) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for d in dicts:
        for k, v in d.items():
            out[k] += v
    return dict(out)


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
        "facts_inserted": sum(b.get("facts_inserted", 0) for b in bundles),
        "facts_rejected": sum(b.get("facts_rejected", 0) for b in bundles),
        "rejected_cells": sum(b.get("rejected_cells", 0) for b in bundles),
        "retry_causes": _sum_dicts(b.get("retry_causes") or {} for b in bundles),
        "notes": _sum_dicts(b.get("notes") or {} for b in bundles),
        "conflict_rows": sum(b.get("conflict_rows", 0) for b in bundles),
        "same_cell_readings": sum(b.get("same_cell_readings", 0) for b in bundles),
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
    pool: asyncpg.Pool, worker_id: str, limit: int = 4, *, in_input_order: bool = False
) -> list[asyncpg.Record]:
    async with pool.acquire() as conn:
        return await conn.fetch(
            """
            WITH claimed AS (
                UPDATE staging.documents
                SET status = 'extracting', worker_id = $1, locked_at = now(),
                    attempt_count = attempt_count + 1, updated_at = now()
                WHERE doc_id IN (
                    SELECT next.doc_id FROM staging.documents next
                    WHERE next.status = 'parsed'
                      AND (NOT $3 OR NOT EXISTS (
                          SELECT 1 FROM staging.documents earlier
                          WHERE earlier.status IN ('pending', 'ingesting')
                            AND (earlier.created_at, earlier.file_hash) < (next.created_at, next.file_hash)
                      ))
                    ORDER BY next.created_at, next.file_hash
                    FOR UPDATE SKIP LOCKED
                    LIMIT $2
                )
                RETURNING doc_id, filename, created_at, file_hash
            )
            SELECT doc_id, filename FROM claimed ORDER BY created_at, file_hash
            """,
            worker_id,
            limit,
            in_input_order,
        )


async def run_discovery_when_idle(pool: asyncpg.Pool, cfg: AppConfig, llm_client: ModelAgnosticLLMClient,
                                  last_seen: Any) -> Any:
    """Formula discovery, once, when the ledger has rows newer than the last discovery and no
    document is waiting or in flight. It used to run after every document inside that document's
    worker slot, with a context that depended on which documents happened to have finished.
    Returns the newest observation time it covered."""
    async with pool.acquire() as conn:
        busy = await conn.fetchval(
            "SELECT count(*) FROM staging.documents WHERE status IN ('pending', 'ingesting', 'parsed', 'extracting')"
        )
        newest = await conn.fetchval("SELECT max(created_at) FROM core.metric_observations")
        if busy or newest is None or (last_seen is not None and newest <= last_seen):
            return last_seen
        new_metrics = [r["canonical_code"] for r in await conn.fetch(
            "SELECT canonical_code FROM core.metric_definitions WHERE created_at > COALESCE($1, '-infinity'::timestamptz) "
            "ORDER BY canonical_code", last_seen)]
        tm: dict[str, Any] = {}
        t0 = time.perf_counter()
        await discover_and_evolve_formulas(
            conn=conn,
            llm_client=llm_client,
            trigger_reason="new_metrics" if new_metrics else "new_observations",
            new_metrics_detected=new_metrics[:200],
            min_samples=cfg.validation.formula_min_samples,
            min_pass_rate=cfg.validation.formula_min_pass_rate,
            timings=tm,
        )
        tm["total_ms"] = _ms(time.perf_counter() - t0)
        await conn.execute(
            """
            UPDATE staging.formula_discovery_runs SET timings = $1::jsonb
            WHERE run_id = (SELECT run_id FROM staging.formula_discovery_runs ORDER BY created_at DESC LIMIT 1)
            """,
            json.dumps(tm),
        )
        logger.info("Formula discovery (idle): %s", tm)
    return newest


async def prepare_formula_backtests(conn: asyncpg.Connection, cfg: AppConfig) -> datetime:
    """Re-test invalidated promotions before claiming new work, without calling discovery."""
    async with conn.transaction():
        migrated_at = await conn.fetchval(
            "SELECT applied_at FROM staging.schema_migrations WHERE version = '0010'"
        )
        if migrated_at is None:
            raise RuntimeError("Formula backtest grain migration 0010 must run before the worker starts")
        await conn.execute("SELECT pg_advisory_xact_lock($1)", FORMULA_DISCOVERY_LOCK)
        stats = await backtest_all_candidates(
            conn, min_samples=cfg.validation.formula_min_samples,
            min_pass_rate=cfg.validation.formula_min_pass_rate, legacy_promotions_only=True,
        )
    if stats["checked"]:
        logger.info("Re-tested formula promotions under the current observation grain: %s", stats)
    # Historical data already present at the migration is not a new discovery backlog.
    return migrated_at


async def run_worker_loop() -> None:
    cfg = load_config()
    pool = await create_db_pool(cfg.database_url)
    async with pool.acquire() as conn:
        discovery_seen = await prepare_formula_backtests(conn, cfg)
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
    ordered_eval = cfg.llm.replay_mode in ("record", "replay")
    last_document: asyncio.Task[None] | None = None
    discovery_task: asyncio.Task[Any] | None = None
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

            if discovery_task is not None and discovery_task.done():
                try:
                    discovery_seen = discovery_task.result()
                except Exception as exc:
                    logger.exception("Formula discovery failed: %s", exc)
                discovery_task = None
            if not active_tasks and discovery_task is None and tick % 2 == 0:
                discovery_task = asyncio.create_task(run_discovery_when_idle(pool, cfg, llm_client, discovery_seen))

            available = max_docs - len(active_tasks)
            if available > 0:
                docs = await claim_parsed_documents(pool, worker_id, limit=available, in_input_order=ordered_eval)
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
                            previous_document=last_document if ordered_eval else None,
                        )
                    )
                    active_tasks.add(task)
                    if ordered_eval:
                        last_document = task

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
