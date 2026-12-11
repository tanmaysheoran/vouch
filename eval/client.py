"""Evaluation client. Runs inside the stack network (python image), driven by eval/harness.py.

    python /eval/client.py run --manifest /eval/manifests/original.json --out /results/<run>/<suite>

Ingests the manifest through the API, waits until every document has finished (including
formula discovery), reads results straight from Postgres (amounts stay strings), scores
them against fixture ground truth when there is one, and writes:

    summary.json          scores, rates, tokens, timings (small; baselines are made of these)
    details.json          per-expected-row outcome and unmatched ledger rows
    docs/<file>/...       per-document audit export (observations, review, bundles, nodes)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import asyncpg
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corpus  # noqa: E402
from fixtures import (  # noqa: E402
    all_fixtures,
    expected_rows,
    generate_fixture_pdf,
    number_tokens,
)

PROMPT_NODE_TYPES = ("table", "prose_snippet", "footnote", "scanned_page", "image_figure", "section")


def _json_default(o: Any) -> Any:
    if isinstance(o, Decimal):
        return str(o)
    return str(o)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=_json_default) + "\n", encoding="utf-8")


NAME_ABBREVIATIONS = {
    "fd": "fund", "infra": "infrastructure", "corp": "corporation", "inc": "incorporated",
    "ltd": "limited", "co": "company", "i": "1", "ii": "2", "iii": "3", "iv": "4",
}


def norm_name(s: str | None) -> str:
    """Case, punctuation, common abbreviations and roman numerals; "Apex Infra Fund II" ==
    "Apex Infrastructure Fd. 2". Used only to decide whether two names denote one entity."""
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower().replace(".", ""))
    return " ".join(NAME_ABBREVIATIONS.get(t, t) for t in cleaned.split())


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def to_dec(v: Any) -> Decimal | None:
    if v is None:
        return None
    try:
        return Decimal(str(v))
    except InvalidOperation:
        return None


# -----------------------------------------------------------------------------
# Ingest and wait
# -----------------------------------------------------------------------------

async def ingest(api: str, files: list[Path]) -> dict[str, Any]:
    async with httpx.AsyncClient(base_url=api, timeout=600.0) as client:
        payload = [("files", (p.name, p.read_bytes(), "application/pdf")) for p in files]
        resp = await client.post("/api/v1/ingest", files=payload)
        resp.raise_for_status()
        data = resp.json()
    if data["enqueued_count"] != len(files):
        raise SystemExit(
            f"Expected a fresh database: {len(files)} submitted but {data['enqueued_count']} enqueued "
            f"({data['skipped_count']} skipped as duplicates)"
        )
    return data


async def wait_for_documents(pool: asyncpg.Pool, doc_ids: list[str], timeout_s: float) -> float:
    t0 = time.monotonic()
    last = ""
    while True:
        rows = await pool.fetch(
            """
            SELECT doc_id::text, filename, status, (stage_timings ? 'python') AS py_done
            FROM staging.documents WHERE doc_id = ANY($1::uuid[])
            """,
            doc_ids,
        )
        done = [r for r in rows if r["status"] == "failed" or (r["status"] == "mapped" and r["py_done"])]
        state = ", ".join(f"{r['filename']}={r['status']}" for r in sorted(rows, key=lambda r: r["filename"]))
        if state != last:
            print(f"[{time.monotonic() - t0:7.1f}s] {state}", flush=True)
            last = state
        if len(done) == len(doc_ids):
            return time.monotonic() - t0
        if time.monotonic() - t0 > timeout_s:
            raise SystemExit(f"Timed out after {timeout_s}s waiting for documents: {state}")
        await asyncio.sleep(1.0)


async def pool_for_embeddings(args: argparse.Namespace) -> list[dict[str, Any]]:
    conn = await asyncpg.connect(dsn=args.database_url if hasattr(args, "database_url") else os.environ["DATABASE_URL"])
    try:
        rows = await conn.fetch(
            """
            SELECT d.filename AS doc, n.page_num, n.reading_order, n.node_type, md5(n.raw_content) AS text_md5,
                   n.embedding::text AS embedding
            FROM staging.nodes n JOIN staging.documents d ON d.doc_id = n.doc_id
            WHERE n.embedding IS NOT NULL
            ORDER BY d.filename, n.page_num, n.reading_order
            """
        )
    finally:
        await conn.close()
    return [dict(r) for r in rows]


async def wait_for_discovery(pool: asyncpg.Pool, previous_runs: int, timeout_s: float = 900.0) -> bool:
    """Wait until the idle worker has recorded and timed a new discovery run."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        done = await pool.fetchval(
            "SELECT count(*) FROM staging.formula_discovery_runs WHERE timings <> '{}'::jsonb")
        if done > previous_runs:
            return True
        await asyncio.sleep(0.25)
    print(f"no formula discovery run finished within {timeout_s}s; continuing", flush=True)
    return False


# -----------------------------------------------------------------------------
# Collect from the database
# -----------------------------------------------------------------------------

async def collect(pool: asyncpg.Pool) -> dict[str, Any]:
    docs = await pool.fetch(
        """
        SELECT doc_id::text, filename, file_hash, page_count, status, error_log, attempt_count,
               created_at::text, updated_at::text, stage_timings::text AS stage_timings
        FROM staging.documents ORDER BY created_at, filename
        """
    )
    observations = await pool.fetch(
        """
        SELECT o.observation_id::text, d.filename AS doc,
               e.canonical_name AS entity, e.entity_type,
               cp.canonical_name AS counterparty,
               m.canonical_code AS metric_code, COALESCE(o.display_label, o.line_label, m.display_name) AS metric_name,
               m.display_name AS metric_group, m.category,
               o.value_raw::text, o.unit_scale, o.scale_multiplier::text, o.value_normalized::text,
               o.currency, o.period_start::text, o.period_end::text, o.period_granularity,
               o.period_label_raw, o.statement_section, o.source_page,
               o.line_item_context::text AS line_item_context,
               o.math_verified, o.formula_check_status,
               o.source_extraction_id::text AS extraction_id, o.source_doc_id::text AS doc_id,
               x.model_used, x.fallback_used,
               o.created_at::text, o.updated_at::text,
               o.line_label, o.dimensions::text AS dimensions, o.scope, o.value_type, o.origin,
               o.checks::text AS checks, o.needs_review, o.review_reasons,
               o.verification_level, o.unverified_reasons, o.display_label, o.scope_name, o.unit
        FROM core.metric_observations o
        JOIN staging.documents d ON d.doc_id = o.source_doc_id
        JOIN core.entities e ON e.entity_id = o.entity_id
        LEFT JOIN core.entities cp ON cp.entity_id = o.counterparty_entity_id
        JOIN core.metric_definitions m ON m.metric_id = o.metric_id
        JOIN staging.raw_extractions x ON x.extraction_id = o.source_extraction_id
        ORDER BY d.filename, o.source_page, m.canonical_code, o.period_start
        """
    )
    extractions = await pool.fetch(
        """
        SELECT x.extraction_id::text, x.doc_id::text, d.filename AS doc, x.node_ids::text[] AS node_ids,
               x.model_used, x.fallback_used, x.prompt_tokens, x.completion_tokens, x.cost_usd::text,
               x.math_verified, x.formula_verified, x.needs_human_review,
               x.validation_errors::text AS validation_errors, x.raw_json::text AS raw_json, x.attempt,
               x.created_at::text
        FROM staging.raw_extractions x JOIN staging.documents d ON d.doc_id = x.doc_id
        ORDER BY d.filename, x.created_at
        """
    )
    nodes = await pool.fetch(
        """
        SELECT n.node_id::text, d.filename AS doc, n.page_num, n.node_type, n.section_path,
               n.raw_content, n.proxy_text, n.extracted_numbers::text AS extracted_numbers,
               n.embedding IS NOT NULL AS embedded, n.embedding_model, n.image_path
        FROM staging.nodes n JOIN staging.documents d ON d.doc_id = n.doc_id
        ORDER BY d.filename, n.page_num, n.created_at
        """
    )
    edges = await pool.fetch(
        """
        SELECT d.filename AS doc, e.edge_type, e.source_node_id::text AS src, e.target_node_id::text AS dst,
               e.metadata::text AS metadata
        FROM staging.edges e JOIN staging.documents d ON d.doc_id = e.doc_id
        """
    )
    formulas = await pool.fetch(
        """
        SELECT name, target_metric_code, expression, scope_type, scope_value, period_alignment,
               status, version, origin, backtest_sample_count, backtest_pass_count, backtest_pass_rate
        FROM core.metric_formulas ORDER BY target_metric_code, version
        """
    )
    discovery_runs = await pool.fetch(
        """
        SELECT trigger_reason, new_metrics_detected, candidates_proposed, formulas_promoted,
               formulas_superseded, model_used, status, error_log, created_at::text,
               prompt_tokens, completion_tokens, cost_usd::text, timings::text AS timings
        FROM staging.formula_discovery_runs ORDER BY created_at
        """
    )
    tables = await pool.fetch(
        """
        SELECT d.filename AS doc, t.table_title, t.unit_scale, t.currency, t.source_page,
               (SELECT count(*) FROM core.line_item_rows r WHERE r.table_id = t.table_id) AS rows
        FROM core.line_item_tables t JOIN staging.documents d ON d.doc_id = t.source_doc_id
        """
    )

    rejected = await pool.fetch(
        """
        SELECT r.rejected_id::text, d.filename AS doc, r.extraction_id::text, r.fact::text AS fact,
               r.reasons, r.created_at::text
        FROM staging.rejected_facts r JOIN staging.documents d ON d.doc_id = r.doc_id
        ORDER BY d.filename, r.created_at
        """
    )

    def rows(rs: list[asyncpg.Record]) -> list[dict[str, Any]]:
        return [dict(r) for r in rs]

    out = {
        "documents": rows(docs),
        "observations": rows(observations),
        "extractions": rows(extractions),
        "nodes": rows(nodes),
        "edges": rows(edges),
        "formulas": rows(formulas),
        "discovery_runs": rows(discovery_runs),
        "line_item_tables": rows(tables),
        "rejected_facts": rows(rejected),
    }
    for d in out["documents"]:
        d["stage_timings"] = json.loads(d["stage_timings"] or "{}")
    for o in out["observations"]:
        o["line_item_context"] = json.loads(o["line_item_context"] or "{}")
        o["dimensions"] = json.loads(o.get("dimensions") or "{}")
        o["checks"] = json.loads(o.get("checks") or "{}")
        o["review_reasons"] = list(o.get("review_reasons") or [])
        o["unverified_reasons"] = list(o.get("unverified_reasons") or [])
    for r in out["rejected_facts"]:
        r["fact"] = json.loads(r["fact"])
        r["reasons"] = list(r["reasons"] or [])
    for x in out["extractions"]:
        x["validation_errors"] = json.loads(x["validation_errors"] or "[]")
        x["raw_json"] = json.loads(x["raw_json"] or "{}")
    for n in out["nodes"]:
        n["extracted_numbers"] = json.loads(n["extracted_numbers"] or "[]")
    for e in out["edges"]:
        e["metadata"] = json.loads(e["metadata"] or "{}")
    return out


# -----------------------------------------------------------------------------
# Scoring against ground truth
# -----------------------------------------------------------------------------

def _entity_ok(actual: str | None, aliases: list[str]) -> bool:
    a = norm_name(actual)
    return bool(a) and any(a == norm_name(x) for x in aliases)


def _counterparty_ok(actual: str | None, exp: dict[str, Any]) -> bool:
    if not exp["counterparty"]:
        return actual is None
    return _entity_ok(actual, exp["counterparty_aliases"])


def _currency(v: str | None) -> str:
    return (v or "").strip().upper()


def _key_match(a: dict[str, Any], e: dict[str, Any], *, entity: bool = True, period: bool = True,
               currency: bool = True) -> bool:
    """Fact key: document, entity, metric, period, currency. Counterparty is checked as an attribute."""
    return (
        a["doc"] == e["doc"]
        and a["metric_code"] in e["metric_aliases"]
        and (not entity or _entity_ok(a["entity"], e["entity_aliases"]))
        and (not period or (a["period_start"] == e["period_start"] and a["period_end"] == e["period_end"]))
        and (not currency or _currency(a["currency"]) == _currency(e["currency"]))
    )


def _power_of_ten_ratio(actual: Decimal, expected: Decimal) -> int | None:
    if expected == 0 or actual == 0:
        return None
    ratio = abs(actual / expected)
    for k in range(-12, 13):
        if k != 0 and ratio == Decimal(10) ** k:
            return k
    return None


def score(expected: list[dict[str, Any]], observations: list[dict[str, Any]],
          match_currency: bool = True) -> dict[str, Any]:
    required = [e for e in expected if not e["optional"]]
    optional = [e for e in expected if e["optional"]]
    used: set[int] = set()
    outcomes: list[dict[str, Any]] = []
    counts = defaultdict(int)

    def find(e: dict[str, Any], **kw: bool) -> list[int]:
        kw.setdefault("currency", match_currency)
        return [i for i, a in enumerate(observations) if _key_match(a, e, **kw)]

    for e in required:
        hits = [i for i in find(e) if i not in used]
        out: dict[str, Any] = {"expected": e, "status": None, "actual": None, "errors": [], "duplicates": []}
        if hits:
            ev_exp = Decimal(e["value_normalized"])
            # several ledger rows can carry one fact (different statement_section or counterparty);
            # score the best one and report the rest as duplicates
            hits.sort(key=lambda i: (not _counterparty_ok(observations[i]["counterparty"], e),
                                     to_dec(observations[i]["value_normalized"]) != ev_exp))
            i = hits[0]
            used.add(i)
            a = observations[i]
            for dup in hits[1:]:
                used.add(dup)
                d = observations[dup]
                counts["duplicate_rows"] += 1
                if to_dec(d["value_normalized"]) != to_dec(a["value_normalized"]) or d["counterparty"] != a["counterparty"]:
                    counts["duplicate_rows_conflicting"] += 1
                out["duplicates"].append({k: d[k] for k in ("counterparty", "value_normalized", "statement_section")})
            out["actual"] = a
            counts["tp"] += 1
            if not _counterparty_ok(a["counterparty"], e):
                out["errors"].append("counterparty")
                counts["counterparty_errors"] += 1
            if a["metric_code"] == e["metric_code"]:
                counts["metric_code_exact"] += 1
            if a["period_granularity"] != e["granularity"]:
                out["errors"].append("granularity")
                counts["granularity_errors"] += 1
            if a["unit_scale"] != e["unit_scale"]:
                out["errors"].append("unit_scale_label")
                counts["unit_scale_label_errors"] += 1
            av, ev = to_dec(a["value_normalized"]), Decimal(e["value_normalized"])
            if av is not None and av == ev:
                out["status"] = "exact"
                counts["exact"] += 1
                counts["within_0_5pct"] += 1
            else:
                if av is not None and ev != 0 and abs(av - ev) <= abs(ev) * Decimal("0.005"):
                    counts["within_0_5pct"] += 1
                    out["status"] = "close"
                elif av is not None and av == -ev:
                    out["status"] = "sign_error"
                    counts["sign_errors"] += 1
                elif av is not None and _power_of_ten_ratio(av, ev) is not None:
                    out["status"] = "scale_error"
                    out["errors"].append(f"scale 10^{_power_of_ten_ratio(av, ev)}")
                    counts["scale_errors"] += 1
                elif av is not None and _power_of_ten_ratio(-av, ev) is not None:
                    out["status"] = "scale_and_sign_error"
                    counts["scale_errors"] += 1
                    counts["sign_errors"] += 1
                else:
                    out["status"] = "value_error"
                    counts["other_value_errors"] += 1
        else:
            counts["fn"] += 1
            near = None
            for kind, kw in (("entity_error", {"entity": False}), ("period_error", {"period": False}),
                             ("currency_error", {"currency": False})):
                cand = sorted((i for i in find(e, **kw) if _counterparty_ok(observations[i]["counterparty"], e)),
                              key=lambda i: i in used)
                if cand:
                    near = (kind, observations[cand[0]])
                    break
            if near is None:
                # right number, entity and period under a metric code outside the accepted set
                ev = Decimal(e["value_normalized"])
                for a in observations:
                    if (a["doc"] == e["doc"] and _entity_ok(a["entity"], e["entity_aliases"])
                            and _counterparty_ok(a["counterparty"], e)
                            and a["period_start"] == e["period_start"] and a["period_end"] == e["period_end"]
                            and to_dec(a["value_normalized"]) == ev):
                        near = ("metric_error", a)
                        break
            if near:
                out["status"] = near[0]
                out["actual"] = near[1]
                counts[near[0] + "s"] += 1
            else:
                out["status"] = "missing"
                counts["missing"] += 1
        outcomes.append(out)

    for e in optional:
        for i in find(e):
            used.add(i)
            counts["optional_matched"] += 1

    unmatched = [a for i, a in enumerate(observations) if i not in used]
    tp, fp, n = counts["tp"], len(unmatched), len(required)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / n if n else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    summary = {
        "expected": n,
        "optional_expected": len(optional),
        "ledger_rows": len(observations),
        "tp": tp,
        "fp": fp,
        "fn": counts["fn"],
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "exact": counts["exact"],
        "exact_rate": round(counts["exact"] / n, 4) if n else 0.0,
        "exact_rate_of_matched": round(counts["exact"] / tp, 4) if tp else 0.0,
        "within_0_5pct": counts["within_0_5pct"],
        "within_0_5pct_rate": round(counts["within_0_5pct"] / n, 4) if n else 0.0,
        "scale_errors": counts["scale_errors"],
        "sign_errors": counts["sign_errors"],
        "other_value_errors": counts["other_value_errors"],
        "period_errors": counts["period_errors"],
        "entity_errors": counts["entity_errors"],
        "currency_errors": counts["currency_errors"],
        "metric_errors": counts["metric_errors"],
        "missing": counts["missing"],
        "granularity_errors": counts["granularity_errors"],
        "unit_scale_label_errors": counts["unit_scale_label_errors"],
        "metric_code_exact": counts["metric_code_exact"],
        "counterparty_errors": counts["counterparty_errors"],
        "duplicate_rows": counts["duplicate_rows"],
        "duplicate_rows_conflicting": counts["duplicate_rows_conflicting"],
        "optional_matched": counts["optional_matched"],
    }
    return {"summary": summary, "outcomes": outcomes, "unmatched": unmatched}


def restatement_report(expected: list[dict[str, Any]], observations: list[dict[str, Any]]) -> dict[str, Any]:
    """For facts reported in more than one document: what the ledger holds for them afterwards."""
    groups: dict[str, dict[tuple, dict[str, Any]]] = defaultdict(dict)
    for e in expected:
        if not e["restatement_group"]:
            continue
        k = (e["metric_code"], e["period_start"], e["period_end"])
        f = groups[e["restatement_group"]].setdefault(k, {
            "metric": e["metric_code"], "period": f"{e['period_start']}..{e['period_end']}",
            "expected_by_doc": {}, "ledger": [], "_e": e})
        f["expected_by_doc"][e["doc"]] = e["value_normalized"]
    report: dict[str, Any] = {}
    for g, facts in groups.items():
        out = []
        for (metric, ps, pe), f in facts.items():
            e = f.pop("_e")
            for a in observations:
                if (a["metric_code"] in e["metric_aliases"] and a["period_start"] == ps and a["period_end"] == pe
                        and _entity_ok(a["entity"], e["entity_aliases"])):
                    f["ledger"].append({"value_normalized": a["value_normalized"], "source": a["doc"],
                                        "statement_section": a["statement_section"]})
            values = {to_dec(x["value_normalized"]) for x in f["ledger"]}
            f["outcome"] = ("both values kept (conflicting rows)" if len(values) > 1
                            else "one value kept" if values else "none kept")
            out.append(f)
        report[g] = out
    return report


# -----------------------------------------------------------------------------
# Rust-side deterministic checks
# -----------------------------------------------------------------------------

def node_dump(nodes: list[dict[str, Any]], edges: list[dict[str, Any]], doc: str) -> dict[str, Any]:
    dn = [n for n in nodes if n["doc"] == doc]
    by_id = {n["node_id"]: n for n in dn}

    def label(nid: str) -> str:
        n = by_id.get(nid)
        if not n:
            return "?"
        return f"p{n['page_num']}:{n['node_type']}:{norm_ws(n['raw_content'])[:40]}"

    return {
        "nodes": sorted(
            (
                {
                    "page": n["page_num"],
                    "type": n["node_type"],
                    "section_path": n["section_path"],
                    "raw_content": n["raw_content"],
                    "proxy_text": n["proxy_text"],
                    "extracted_numbers": n["extracted_numbers"],
                    "embedded": n["embedded"],
                }
                for n in dn
            ),
            key=lambda x: (x["page"], x["type"], x["raw_content"]),
        ),
        "edges": sorted(
            f"{e['edge_type']} {label(e['src'])} -> {label(e['dst'])}" for e in edges if e["doc"] == doc
        ),
    }


def _node_visible_text(n: dict[str, Any]) -> str:
    # what render_prompt_context prints for a node: its section path and raw content
    return norm_ws(f"{n['section_path'] or ''} {n['raw_content']}")


def _number_pattern(tok: str) -> re.Pattern:
    return re.compile(r"(?<![\d.,])" + re.escape(tok) + r"(?![\d])")


def rust_checks(fixture: Any, expected: list[dict[str, Any]], nodes: list[dict[str, Any]],
                doc: dict[str, Any] | None) -> dict[str, Any]:
    """Parser checks (nodes only) plus, where the worker recorded its bundles, what each prompt contained."""
    dn = [n for n in nodes if n["doc"] == fixture.filename]
    by_id = {n["node_id"]: n for n in dn}
    visible_text = " ".join(_node_visible_text(n) for n in dn)
    all_text = norm_ws(" ".join(f"{n['section_path'] or ''} {n['raw_content']} {n['proxy_text']}" for n in dn))
    table_text = norm_ws(" ".join(n["raw_content"] for n in dn if n["node_type"] == "table"))
    bundles = (doc or {}).get("stage_timings", {}).get("python", {}).get("bundles", [])
    bundle_texts = [
        " ".join(_node_visible_text(by_id[i]) for i in b.get("node_ids", []) if i in by_id) for b in bundles
    ]
    phrase = fixture.units_phrase.lower()
    units = []
    for u in fixture.units_lines:
        units.append({
            "units_line": u,
            "in_any_node_field": norm_ws(u) in all_text,
            "in_node_text_or_section": norm_ws(u) in visible_text,
            "only_in_table_proxy_text": norm_ws(u) in all_text and norm_ws(u) not in visible_text,
            "phrase": phrase,
            "phrase_in_bundles": sum(1 for t in bundle_texts if phrase and phrase in t.lower()),
            "bundles": len(bundle_texts),
        })
    facts = []
    for e in expected:
        tok = number_tokens(e["raw_display"] or e["value_raw"])
        pat = _number_pattern(tok)
        in_bundles = [i for i, t in enumerate(bundle_texts) if pat.search(t)]
        facts.append({
            "label": e["label"],
            "page": e["page"],
            "number": tok,
            "in_node_text": bool(pat.search(visible_text)),
            "in_table_node": bool(pat.search(table_text)),
            "in_bundle_prompt": bool(in_bundles) if bundles else None,
            "units_phrase_in_same_prompt": any(phrase in bundle_texts[i].lower() for i in in_bundles) if in_bundles else None,
        })
    pages = sorted({n["page_num"] for n in dn})
    return {
        "units_lines": units,
        "facts": len(facts),
        "numbers_missing_from_node_text": [f for f in facts if not f["in_node_text"]],
        "numbers_not_in_a_table_node": [f["label"] for f in facts if f["in_node_text"] and not f["in_table_node"]],
        "numbers_in_no_bundle_prompt": [f["label"] for f in facts if f["in_bundle_prompt"] is False],
        "numbers_prompted_without_units_phrase": [f["label"] for f in facts if f["units_phrase_in_same_prompt"] is False],
        "table_nodes": sum(1 for n in dn if n["node_type"] == "table"),
        "continues_table_edges": None,
        "node_types_by_page": {p: sorted({n["node_type"] for n in dn if n["page_num"] == p}) for p in pages},
        "pages_without_nodes": [p for p in range(1, len(fixture.pages) + 1) if p not in pages],
    }


async def embedding_parity(pool: asyncpg.Pool, nodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Mock mode only: Python's mock embedder must reproduce the vectors Rust stored."""
    from shared.embeddings import DeterministicMockEmbedder

    sample = [n for n in nodes if n["embedded"]][:20]
    if not sample:
        return {"checked": 0}
    emb = DeterministicMockEmbedder(sample[0]["embedding_model"], 1536)
    worst = 1.0
    for n in sample:
        text = n["proxy_text"] if n["node_type"] in ("table", "image_figure") else n["raw_content"]
        (vec,) = await emb.embed([text.strip()])
        sim = await pool.fetchval(
            "SELECT 1 - (embedding <=> $2::vector) FROM staging.nodes WHERE node_id = $1::uuid",
            n["node_id"],
            "[" + ",".join(f"{v:.6f}" for v in vec) + "]",
        )
        worst = min(worst, float(sim))
    return {"checked": len(sample), "min_cosine": round(worst, 6), "dims": 1536}


# -----------------------------------------------------------------------------
# Per-document audit export
# -----------------------------------------------------------------------------

def load_cassettes(cassette_dir: Path | None) -> list[dict[str, Any]]:
    if not cassette_dir or not cassette_dir.is_dir():
        return []
    out = []
    for p in sorted(cassette_dir.glob("*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return out


def export_documents(data: dict[str, Any], out_dir: Path, cassettes: list[dict[str, Any]]) -> dict[str, Any]:
    coverage: dict[str, Any] = {}
    node_by_id = {n["node_id"]: n for n in data["nodes"]}
    for doc in data["documents"]:
        name = doc["filename"]
        ddir = out_dir / "docs" / name
        py = doc["stage_timings"].get("python", {})
        bundles_tm = py.get("bundles", [])
        x_by_id = {x["extraction_id"]: x for x in data["extractions"]}
        bundle_by_extraction = {x: b.get("bundle_index") for b in bundles_tm
                                for x in (b.get("extraction_ids") or [b.get("extraction_id")])}

        obs = [o for o in data["observations"] if o["doc"] == name]
        for o in obs:
            ctx = o.get("line_item_context") or {}
            o["raw_display"] = ctx.get("raw_display")
            o["footnote_refs"] = ctx.get("footnote_refs", [])
            o["bundle_index"] = bundle_by_extraction.get(o["extraction_id"])
        write_json(ddir / "observations.json", obs)

        review = [
            {**x, "bundle_index": bundle_by_extraction.get(x["extraction_id"])}
            for x in data["extractions"]
            if x["doc"] == name and x["needs_human_review"]
        ]
        write_json(ddir / "review.json", review)
        write_json(ddir / "rejected_facts.json", [r for r in data.get("rejected_facts", []) if r["doc"] == name])

        doc_cassettes = [c for c in cassettes if c.get("doc_id") == doc["doc_id"]]
        bundles = []
        covered: set[int] = set()
        for b in bundles_tm:
            node_ids = b.get("node_ids") or b.get("primary_node_ids") or []
            pages = sorted(set(b.get("pages", [])) | {node_by_id[n]["page_num"] for n in node_ids if n in node_by_id})
            covered.update(pages)
            prompts = [
                {"tier": c.get("tier"), "model": c.get("model"), "prompt": c.get("prompt"),
                 "error_feedback": c.get("error_feedback"), "image_sha256": c.get("image_sha256")}
                for c in doc_cassettes
                if c.get("bundle_index") == b.get("bundle_index") and c.get("kind") == "extract"
            ]
            x = x_by_id.get(b.get("extraction_id"), {})
            bundles.append({
                "bundle_index": b.get("bundle_index"),
                "pages": pages,
                "node_ids": node_ids,
                "primary_node_ids": b.get("primary_node_ids", []),
                "extraction_id": b.get("extraction_id"),
                "extraction_ids": b.get("extraction_ids"),
                "facts_built": (b.get("fallback") or b.get("primary") or {}).get("facts"),
                "facts_rejected": b.get("facts_rejected"),
                "needs_review": b.get("needs_review"),
                "fallback_tier": (b.get("fallback") or {}).get("tier"),
                "model_used": x.get("model_used"),
                "prompt_tokens": x.get("prompt_tokens"),
                "completion_tokens": x.get("completion_tokens"),
                "prompts": prompts or None,
                "prompt_note": None if prompts else "no recording for this run (prompts are stored only when LLM_REPLAY_MODE=record)",
            })
        write_json(ddir / "bundles.json", bundles)

        page_count = int(doc["page_count"] or 0)
        uncovered = [p for p in range(1, page_count + 1) if p not in covered]
        numeric_table_pages = sorted({
            n["page_num"] for n in data["nodes"]
            if n["doc"] == name and n["node_type"] == "table" and n["extracted_numbers"]
        })
        write_json(ddir / "pages.json", {
            "page_count": page_count,
            "pages_in_some_bundle": sorted(covered),
            "pages_in_no_bundle": uncovered,
            "numeric_table_pages": numeric_table_pages,
            "numeric_table_pages_in_no_bundle": [p for p in numeric_table_pages if p not in covered],
        })
        write_json(ddir / "nodes.json", node_dump(data["nodes"], data["edges"], name))
        write_json(ddir / "document.json", {k: v for k, v in doc.items()})
        coverage[name] = {
            "page_count": page_count,
            "pages_covered": len(covered),
            "coverage": round(len(covered) / page_count, 4) if page_count else None,
            "numeric_table_pages": len(numeric_table_pages),
            "numeric_table_pages_uncovered": len([p for p in numeric_table_pages if p not in covered]),
        }
    return coverage


# -----------------------------------------------------------------------------
# Rates, tokens, timings
# -----------------------------------------------------------------------------

def doc_stats(data: dict[str, Any]) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for doc in data["documents"]:
        name = doc["filename"]
        xs = [x for x in data["extractions"] if x["doc"] == name]
        st = doc["stage_timings"]
        py = st.get("python", {})
        py_bundles = py.get("bundles") or []
        # Since the fact-building change there is one extraction row per model call; the last
        # call of each bundle is the one whose answer was kept.
        by_id = {x["extraction_id"]: x for x in xs}
        finals = [by_id[b["extraction_id"]] for b in py_bundles if b.get("extraction_id") in by_id] or xs
        stats[name] = {
            "status": doc["status"],
            "error": doc["error_log"],
            "pages": doc["page_count"],
            "bundles": len(py_bundles) or len(xs),
            "llm_calls": len(xs),
            "review": sum(1 for x in xs if x["needs_human_review"]),
            "fallback": sum(1 for x in xs if x["fallback_used"]),
            "prompt_tokens": sum(int(x["prompt_tokens"]) for x in xs),
            "completion_tokens": sum(int(x["completion_tokens"]) for x in xs),
            "replay_misses": sum(1 for x in xs if any("replay miss" in str(e) for e in x["validation_errors"])),
            "raw_observations": sum(len((x["raw_json"] or {}).get("observations", [])) for x in finals),
            "raw_numeric_table_cells": sum(
                1 for x in finals for t in (x["raw_json"] or {}).get("tables", []) for r in t.get("rows", [])
                for v in (r.get("cells") or {}).values() if isinstance(v, str) and re.search(r"\d", v)),
            "facts_built": sum((b.get("fallback") or b.get("primary") or {}).get("facts", 0) for b in py_bundles),
            "facts_rejected": sum(b.get("facts_rejected", 0) for b in py_bundles),
            "facts_duplicate": sum(b.get("facts_duplicate", 0) for b in py_bundles),
            "conflict_rows": sum(1 for o in data["observations"] if o["doc"] == name
                                 and "conflicting_value" in (o.get("review_reasons") or [])),
            "review_rows": sum(1 for o in data["observations"] if o["doc"] == name and o.get("needs_review")),
            "rejected_cells": sum(b.get("rejected_cells", 0) for b in py_bundles),
            "same_cell_readings": sum(b.get("same_cell_readings", 0) for b in py_bundles),
            "retry_causes": _sum_counts(b.get("retry_causes") or {} for b in py_bundles),
            "notes": _sum_counts(b.get("notes") or {} for b in py_bundles),
            "verification_levels": _level_counts(o for o in data["observations"] if o["doc"] == name),
            "unverified_reasons": _sum_counts(
                {r.split(":")[0] + (":" + r.split(":")[1] if r.startswith(("on_page", "scope", "currency", "period")) else ""): 1
                 for r in (o.get("unverified_reasons") or [])}
                for o in data["observations"] if o["doc"] == name),
            "duplicate_rows": _duplicate_rows([o for o in data["observations"] if o["doc"] == name]),
            "bundles_tables_but_no_observations": sum(
                1 for x in finals if not (x["raw_json"] or {}).get("observations") and (x["raw_json"] or {}).get("tables")),
            "bundles_empty": sum(
                1 for x in finals if not (x["raw_json"] or {}).get("observations") and not (x["raw_json"] or {}).get("tables")),
            "attempt_count": doc.get("attempt_count"),
            "observations": sum(1 for o in data["observations"] if o["doc"] == name),
            "rust": st.get("rust"),
            "python": py.get("summary"),
            "python_detail": {k: py.get(k) for k in ("claimed_at", "mapped_at", "finished_at", "retrieval_pool_wait_ms", "bundles_ms", "discovery")},
            "created_at": doc["created_at"],
        }
    return stats


def _sum_counts(dicts: Any) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for d in dicts:
        for k, v in d.items():
            out[k] += v
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _level_counts(observations: Any) -> dict[str, int]:
    names = {0: "unverified", 1: "verified", 2: "tied"}
    out = {v: 0 for v in names.values()}
    for o in observations:
        out[names.get(o.get("verification_level") or 0, "unverified")] += 1
    return out


def _duplicate_rows(observations: list[dict[str, Any]]) -> int:
    """Rows beyond the first that repeat one printed cell: same page, label, column header, period
    end and value (with a different fact key, or they would not be separate rows)."""
    seen: set[tuple] = set()
    extra = 0
    for o in observations:
        ctx = o.get("line_item_context") or {}
        key = (o["source_page"], (o.get("line_label") or "").strip().lower(), (ctx.get("column_header") or "").strip().lower(),
               json.dumps({k: v for k, v in (o.get("dimensions") or {}).items() if k in ("column", "row", "group")},
                          sort_keys=True), o["period_end"], str(to_dec(o["value_normalized"])))
        if key in seen:
            extra += 1
        seen.add(key)
    return extra


def totals(stats: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    bundles = sum(s["bundles"] for s in stats.values())
    return {
        "documents": len(stats),
        "failed_documents": sum(1 for s in stats.values() if s["status"] != "mapped"),
        "bundles": bundles,
        "review": sum(s["review"] for s in stats.values()),
        "review_rate": round(sum(s["review"] for s in stats.values()) / bundles, 4) if bundles else 0.0,
        "llm_calls": sum(s.get("llm_calls", s["bundles"]) for s in stats.values()),
        "facts_rejected": sum(s.get("facts_rejected", 0) for s in stats.values()),
        "conflict_rows": sum(s.get("conflict_rows", 0) for s in stats.values()),
        "review_rows": sum(s.get("review_rows", 0) for s in stats.values()),
        "rejected_cells": sum(s.get("rejected_cells", 0) for s in stats.values()),
        "same_cell_readings": sum(s.get("same_cell_readings", 0) for s in stats.values()),
        "duplicate_rows": sum(s.get("duplicate_rows", 0) for s in stats.values()),
        "retry_causes": _sum_counts(s.get("retry_causes") or {} for s in stats.values()),
        "notes": _sum_counts(s.get("notes") or {} for s in stats.values()),
        "verification_levels": _sum_counts(s.get("verification_levels") or {} for s in stats.values()),
        "unverified_reasons": _sum_counts(s.get("unverified_reasons") or {} for s in stats.values()),
        "fallback": sum(s["fallback"] for s in stats.values()),
        "fallback_rate": round(sum(s["fallback"] for s in stats.values()) / bundles, 4) if bundles else 0.0,
        "prompt_tokens": sum(s["prompt_tokens"] for s in stats.values()),
        "completion_tokens": sum(s["completion_tokens"] for s in stats.values()),
        "replay_misses": sum(s["replay_misses"] for s in stats.values()),
        "embedding_replay_misses": sum(
            "embedding replay miss" in (d.get("error_log") or "").lower() for d in data["documents"]),
        "discovery_replay_misses": sum(
            "llm replay miss" in (r.get("error_log") or "").lower() for r in data["discovery_runs"]),
        "observations": len(data["observations"]),
        "line_item_tables": len(data["line_item_tables"]),
        "formulas_active": sorted({f["target_metric_code"] for f in data["formulas"] if f["status"] == "active"}),
        "formulas_total": len(data["formulas"]),
        "discovery_runs": len(data["discovery_runs"]),
        "discovery_failures": sum(1 for r in data["discovery_runs"] if r["status"] == "failed"),
        "discovery_prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in data["discovery_runs"]),
        "discovery_completion_tokens": sum(int(r.get("completion_tokens") or 0) for r in data["discovery_runs"]),
        "discovery_s": round(sum(json.loads(r.get("timings") or "{}").get("total_ms", 0)
                                 for r in data["discovery_runs"]) / 1000, 1),
    }


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

async def run(args: argparse.Namespace) -> None:
    manifest = json.loads(Path(args.manifest).read_text())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fixtures = all_fixtures()

    docs_spec = manifest["documents"]
    files_by_phase: dict[int, list[Path]] = defaultdict(list)
    fixture_list = []
    for d in docs_spec:
        if "fixture" in d:
            fx = fixtures[d["fixture"]]
            fixture_list.append(fx)
            files_by_phase[fx.phase].append(generate_fixture_pdf(fx, out_dir / "pdfs"))
        else:
            path = Path(d["path"])
            if d.get("sha256") and corpus.sha256_file(path) != d["sha256"]:
                raise SystemExit(f"SHA-256 mismatch for {path}: the corpus changed since the manifest was written")
            files_by_phase[int(d.get("phase", 1))].append(path)

    pool = await asyncpg.create_pool(dsn=os.environ["DATABASE_URL"], min_size=1, max_size=4)
    t_start = time.monotonic()
    phases = []
    for phase in sorted(files_by_phase):
        files = files_by_phase[phase]
        newest_before = await pool.fetchval("SELECT max(created_at) FROM core.metric_observations")
        runs_before = await pool.fetchval(
            "SELECT count(*) FROM staging.formula_discovery_runs WHERE timings <> '{}'::jsonb")
        print(f"Phase {phase}: ingesting {[p.name for p in files]}", flush=True)
        if manifest.get("ingest") == "one_request_per_file":
            # still one backlog (all requests go out back to back), but neither the client nor
            # the API holds every PDF in memory at once
            doc_ids, batch_ids = [], []
            for p in files:
                r = await ingest(args.api, [p])
                doc_ids += r["doc_ids"]
                batch_ids.append(r["batch_id"])
            resp = {"doc_ids": doc_ids, "batch_id": batch_ids}
        else:
            resp = await ingest(args.api, files)
        waited = await wait_for_documents(pool, resp["doc_ids"], args.timeout)
        newest_after = await pool.fetchval("SELECT max(created_at) FROM core.metric_observations")
        disc_start = time.monotonic()
        disc_expected = newest_after is not None and (newest_before is None or newest_after > newest_before)
        disc_done = not disc_expected or await wait_for_discovery(pool, runs_before, min(900, args.timeout))
        phases.append({"phase": phase, "files": [p.name for p in files], "batch_id": resp["batch_id"],
                       "wall_s": round(waited, 1), "discovery_wait_s": round(time.monotonic() - disc_start, 1),
                       "discovery_finished": disc_done})
    wall = time.monotonic() - t_start

    data = await collect(pool)
    parity = await embedding_parity(pool, data["nodes"]) if args.mode == "mock" else None
    await pool.close()

    write_json(out_dir / "raw_dump.json", data)
    if manifest.get("name") == "iter":
        # stored node embeddings, to check that ingest changes keep the same vectors
        embs = await pool_for_embeddings(args)
        write_json(out_dir / "node_embeddings.json", embs)
    header = {
        "suite": manifest["name"],
        "mode": args.mode,
        "llm_replay": args.replay_mode,
        "wall_s": round(wall, 1),
        "phases": phases,
    }
    if parity is not None:
        header["embedding_parity"] = parity
    write_json(out_dir / "run_header.json", header)
    reported_totals = report(manifest, fixture_list, data, out_dir, header, args.cassettes)
    if args.replay_mode in ("record", "replay") and (
        any(reported_totals[k] for k in ("failed_documents", "replay_misses", "embedding_replay_misses",
                                        "discovery_failures", "discovery_replay_misses"))
        or any(not p["discovery_finished"] for p in phases)
    ):
        raise SystemExit("Incomplete recording/replay; see summary.json and raw_dump.json")


def report(manifest: dict[str, Any], fixture_list: list[Any], data: dict[str, Any], out_dir: Path,
           header: dict[str, Any], cassettes_dir: str | None) -> dict[str, Any]:
    cassettes = load_cassettes(Path(cassettes_dir) if cassettes_dir else None)
    coverage = export_documents(data, out_dir, cassettes)
    stats = doc_stats(data)
    summary: dict[str, Any] = {
        **header,
        "totals": totals(stats, data),
        "documents": stats,
        "page_coverage": coverage,
    }

    details: dict[str, Any] = {}
    corpus_docs = [d for d in manifest["documents"] if "corpus_doc" in d]
    if corpus_docs:
        root = Path(manifest["corpus_root_in_container"])
        expected = []
        for d in corpus_docs:
            expected += corpus.load_expected(root, d["corpus_doc"], d["issuer"], Path(d["path"]).name)
        bundles_by_doc = {}
        for d in corpus_docs:
            bpath = out_dir / "docs" / Path(d["path"]).name / "bundles.json"
            bundles_by_doc[Path(d["path"]).name] = json.loads(bpath.read_text()) if bpath.exists() else []
        scored = corpus.score_corpus(expected, data, bundles_by_doc, manifest.get("entity_aliases", {}))
        outcomes = scored.pop("outcomes")
        summary["corpus_recall"] = scored
        details = {"expected": expected, "outcomes": outcomes}
    if fixture_list:
        expected = [r for fx in fixture_list for r in expected_rows(fx)]
        scored = score(expected, data["observations"])
        summary["accuracy"] = scored["summary"]
        # same scoring with currency left out of the fact key, to separate currency defaults from the rest
        summary["accuracy_ignoring_currency"] = {
            k: v for k, v in score(expected, data["observations"], match_currency=False)["summary"].items()
            if k in ("tp", "fp", "fn", "precision", "recall", "f1", "exact", "exact_rate", "missing", "metric_errors")
        }
        per_doc = {}
        for fx in fixture_list:
            exp_doc = [r for r in expected if r["doc"] == fx.filename]
            obs_doc = [o for o in data["observations"] if o["doc"] == fx.filename]
            per_doc[fx.filename] = score(exp_doc, obs_doc)["summary"]
        summary["accuracy_by_doc"] = per_doc
        summary["restatement"] = restatement_report(expected, data["observations"])
        docs_by_name = {d["filename"]: d for d in data["documents"]}
        summary["rust_checks"] = {}
        for fx in fixture_list:
            rc = rust_checks(fx, expected_rows(fx), data["nodes"], docs_by_name.get(fx.filename))
            rc["continues_table_edges"] = sum(
                1 for e in data["edges"] if e["doc"] == fx.filename and e["edge_type"] == "CONTINUES_TABLE")
            summary["rust_checks"][fx.filename] = rc
        details = {
            "outcomes": [
                {
                    "doc": o["expected"]["doc"],
                    "label": o["expected"]["label"],
                    "page": o["expected"]["page"],
                    "metric": o["expected"]["metric_code"],
                    "period": f"{o['expected']['period_start']}..{o['expected']['period_end']}",
                    "expected_normalized": o["expected"]["value_normalized"],
                    "status": o["status"],
                    "errors": o["errors"],
                    "duplicates": o["duplicates"],
                    "actual": None if not o["actual"] else {
                        k: o["actual"][k] for k in ("entity", "metric_code", "value_raw", "unit_scale",
                                                    "value_normalized", "currency", "period_start",
                                                    "period_end", "period_granularity", "statement_section")
                    },
                }
                for o in scored["outcomes"]
            ],
            "unmatched_ledger_rows": [
                {k: a[k] for k in ("doc", "entity", "counterparty", "metric_code", "value_raw", "unit_scale",
                                   "value_normalized", "currency", "period_start", "period_end",
                                   "period_label_raw", "statement_section")}
                for a in scored["unmatched"]
            ],
        }
        write_json(out_dir / "nodes_by_doc.json", {fx.filename: node_dump(data["nodes"], data["edges"], fx.filename) for fx in fixture_list})

    write_json(out_dir / "summary.json", summary)
    write_json(out_dir / "details.json", details)
    cr = summary.get("corpus_recall")
    if cr:
        a_ = cr["independent_sources"]
        print(f"{manifest['name']}: recall={a_['recall']} ({a_['found']}/{a_['expected']} independent facts), "
              f"with plausible metric={a_['recall_with_plausible_metric']}; statuses={a_['status_counts']}")
    acc = summary.get("accuracy")
    if acc:
        print(f"{manifest['name']}: P={acc['precision']} R={acc['recall']} F1={acc['f1']} exact={acc['exact']}/{acc['expected']} "
              f"scale={acc['scale_errors']} sign={acc['sign_errors']} period={acc['period_errors']} entity={acc['entity_errors']}")
    print(json.dumps(summary["totals"], default=str))
    return summary["totals"]


def rescore(args: argparse.Namespace) -> None:
    """Re-derive every report file from a finished run's raw_dump.json (no stack needed)."""
    out_dir = Path(args.out)
    manifest = json.loads(Path(args.manifest).read_text())
    fixtures = all_fixtures()
    fixture_list = [fixtures[d["fixture"]] for d in manifest["documents"] if "fixture" in d]
    data = json.loads((out_dir / "raw_dump.json").read_text())
    header_path = out_dir / "run_header.json"
    if header_path.exists():
        header = json.loads(header_path.read_text())
    else:
        old = json.loads((out_dir / "summary.json").read_text())
        header = {k: old[k] for k in ("suite", "mode", "llm_replay", "wall_s", "phases", "embedding_parity") if k in old}
        write_json(header_path, header)
    report(manifest, fixture_list, data, out_dir, header, args.cassettes)


def redact(paths: list[str]) -> None:
    secret = os.getenv("REDACT_SECRET", "")
    if len(secret) < 8:
        print("redact: no secret configured, nothing to do")
        return
    hits = 0
    for p in paths:
        path = Path(p)
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        n = text.count(secret)
        if n:
            path.write_text(text.replace(secret, "[REDACTED]"), encoding="utf-8")
            hits += n
    print(f"redact: {hits} occurrence(s) replaced")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    rs = sub.add_parser("rescore")
    rs.add_argument("--manifest", required=True)
    rs.add_argument("--out", required=True)
    rs.add_argument("--cassettes", default=None)
    rd = sub.add_parser("redact")
    rd.add_argument("paths", nargs="+")
    r = sub.add_parser("run")
    r.add_argument("--manifest", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--api", default=os.getenv("API_BASE_URL", "http://api:8000"))
    r.add_argument("--timeout", type=float, default=600)
    r.add_argument("--mode", choices=["mock", "real"], default="mock")
    r.add_argument("--replay-mode", default=os.getenv("LLM_REPLAY_MODE", "off"))
    r.add_argument("--cassettes", default=None)
    args = ap.parse_args()
    if args.cmd == "redact":
        redact(args.paths)
    elif args.cmd == "rescore":
        rescore(args)
    else:
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
