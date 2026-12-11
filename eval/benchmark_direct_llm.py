#!/usr/bin/env python3
"""Reproducible Direct-to-LLM vs. Vouch benchmark runner (stdlib only).

Requires explicit spend confirmation (`CONFIRM_REAL_API_SPEND=yes`) unless `--dry-run` is passed.
Uses the exact same LLM endpoint and model configured in `config/models.yaml` + `.env`,
and scores extracted observations with the same fixture and corpus rules used by `eval/client.py`
and `eval/corpus.py`.

Usage:
  python3 eval/benchmark_direct_llm.py --dry-run
  CONFIRM_REAL_API_SPEND=yes python3 eval/benchmark_direct_llm.py \
      --out eval/baselines/real/direct_llm/summary.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "python-pipeline"))
if "pdf_oxide" not in sys.modules:
    import types
    _shim = types.ModuleType("pdf_oxide")
    _shim.Pdf = object  # type: ignore[attr-defined]
    sys.modules["pdf_oxide"] = _shim
import corpus  # noqa: E402
import fixtures  # noqa: E402


SYSTEM_PROMPT = """You are a financial data extraction engine.
Extract every financial statement metric observation from the provided document text.
Return strictly a JSON object with a single key "observations" containing a list of objects.
Each object MUST have:
- "entity": string (reporting company or fund name)
- "counterparty": string or null (only for disbursement/recipient schedules)
- "metric_name": string (human-readable metric name)
- "metric_code": string (snake_case canonical code, e.g. revenue, cost_of_revenue, gross_profit, operating_expenses, operating_income, net_income, total_assets, total_liabilities, total_equity, operating_cash_flow, basic_eps, diluted_eps, disbursement_amount)
- "value_normalized": string (exact full base-unit decimal number after applying the table unit scale, e.g. if table says "in $ millions" and cell is "148,920", output "148920000000"; parenthetical "(18,420)" in millions -> "-18420000000")
- "unit_scale": one of "units", "thousands", "millions", "billions", "lakhs", "crores"
- "currency": 3-letter ISO code like "USD", "INR", "EUR", "GBP", or null for percentages/ratios/per-share
- "period_start": "YYYY-MM-DD"
- "period_end": "YYYY-MM-DD"
- "period_granularity": one of "quarter", "year", "point_in_time", "month", "half_year"
- "source_page": integer page number where the number appears

Do not omit scale multiplication. Do not wrap JSON in markdown fences."""


def load_dotenv(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def load_llm_config(path: Path) -> dict[str, str]:
    cfg: dict[str, str] = {}
    in_llm = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.strip().startswith("#"):
            continue
        if not raw.startswith(" ") and raw.strip().endswith(":"):
            in_llm = raw.strip() == "llm:"
            continue
        if in_llm and ":" in raw:
            k, v = raw.split(":", 1)
            cfg[k.strip()] = v.split("#", 1)[0].strip().strip('"').strip("'")
    return cfg


def call_chat_json(
    api_base: str,
    api_key: str,
    model: str,
    user_text: str,
    max_tokens: int = 16384,
    timeout_s: int = 180,
) -> dict[str, Any]:
    url = api_base.rstrip("/") + "/chat/completions"
    clean_model = model.split("/", 1)[1] if "/" in model else model
    payload = {
        "model": clean_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        "response_format": {"type": "json_object"},
        "max_completion_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "api-key": api_key,
        },
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        elapsed = time.monotonic() - t0
        usage = body.get("usage") or {}
        choice = body["choices"][0]
        finish_reason = choice.get("finish_reason")
        content = choice["message"].get("content") or "{}"
        parsed = json.loads(content)
        obs = parsed.get("observations") if isinstance(parsed, dict) else []
        if not isinstance(obs, list):
            obs = []
        return {
            "ok": finish_reason != "length",
            "truncated": finish_reason == "length",
            "error": "output_token_limit_exhausted (finish_reason=length)" if finish_reason == "length" else None,
            "error_type": "output_limit" if finish_reason == "length" else None,
            "finish_reason": finish_reason,
            "elapsed_s": round(elapsed, 2),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "observations": obs,
        }
    except urllib.error.HTTPError as e:
        elapsed = time.monotonic() - t0
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", "ignore")[:500]
        except Exception:
            pass
        et = "context_overflow" if ("context_length" in err_body.lower() or "maximum context" in err_body.lower() or e.code == 413 or "too large" in err_body.lower() or "tokens" in err_body.lower() and e.code == 400) else f"http_{e.code}"
        return {
            "ok": False,
            "error": f"HTTP {e.code}: {err_body}",
            "error_type": et,
            "elapsed_s": round(elapsed, 2),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "observations": [],
        }
    except Exception as e:
        elapsed = time.monotonic() - t0
        return {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "error_type": type(e).__name__,
            "elapsed_s": round(elapsed, 2),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "observations": [],
        }


# ---------------------------------------------------------------------------
# Fixture scoring (exact parity with eval/client.py score())
# ---------------------------------------------------------------------------
NAME_ABBREVIATIONS = {
    "fd": "fund", "infra": "infrastructure", "corp": "corporation", "inc": "incorporated",
    "ltd": "limited", "co": "company", "i": "1", "ii": "2", "iii": "3", "iv": "4",
}


def norm_name(s: str | None) -> str:
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower().replace(".", ""))
    return " ".join(NAME_ABBREVIATIONS.get(t, t) for t in cleaned.split())


def to_dec(v: Any) -> Decimal | None:
    if v is None:
        return None
    try:
        return Decimal(str(v).replace(",", "").strip())
    except InvalidOperation:
        return None


def _power_of_ten_ratio(actual: Decimal, expected: Decimal) -> int | None:
    if expected == 0 or actual == 0:
        return None
    ratio = abs(actual / expected)
    for k in range(-12, 13):
        if k != 0 and ratio == Decimal(10) ** k:
            return k
    return None


def _entity_ok(actual: str | None, aliases: list[str]) -> bool:
    na = norm_name(actual)
    return bool(na) and any(na == norm_name(x) for x in aliases)


def _key_match(a: dict[str, Any], e: dict[str, Any], *, entity: bool = True, period: bool = True,
               metric: bool = True, currency: bool = True) -> bool:
    if entity and not _entity_ok(a.get("entity"), e["entity_aliases"]):
        return False
    if period and (a.get("period_start") != e["period_start"] or a.get("period_end") != e["period_end"]):
        return False
    if metric and a.get("metric_code") not in e["metric_aliases"]:
        return False
    if currency and (a.get("currency") or "").upper() != (e["currency"] or "").upper():
        return False
    return True


def score_fixtures(expected: list[dict[str, Any]], observations: list[dict[str, Any]]) -> dict[str, Any]:
    required = [e for e in expected if not e["optional"]]
    optional = [e for e in expected if e["optional"]]
    used: set[int] = set()
    counts: dict[str, int] = defaultdict(int)

    for e in required:
        hits = [i for i, a in enumerate(observations) if i not in used and _key_match(a, e)]
        if hits:
            ev_exp = Decimal(e["value_normalized"])
            hits.sort(key=lambda i: to_dec(observations[i].get("value_normalized")) != ev_exp)
            i = hits[0]
            used.add(i)
            for dup in hits[1:]:
                used.add(dup)
            a = observations[i]
            counts["tp"] += 1
            av = to_dec(a.get("value_normalized"))
            if av is not None and av == ev_exp:
                counts["exact"] += 1
                counts["within_0_5pct"] += 1
            elif av is not None and ev_exp != 0 and abs(av - ev_exp) <= abs(ev_exp) * Decimal("0.005"):
                counts["within_0_5pct"] += 1
            elif av is not None and av == -ev_exp:
                counts["sign_errors"] += 1
            elif av is not None and _power_of_ten_ratio(av, ev_exp) is not None:
                counts["scale_errors"] += 1
            elif av is not None and _power_of_ten_ratio(-av, ev_exp) is not None:
                counts["scale_errors"] += 1
                counts["sign_errors"] += 1
            else:
                counts["value_errors"] += 1
        else:
            counts["fn"] += 1
            if any(i not in used and _key_match(a, e, period=False) for i, a in enumerate(observations)):
                counts["period_errors"] += 1
            elif any(i not in used and _key_match(a, e, currency=False) for i, a in enumerate(observations)):
                counts["currency_errors"] += 1
            elif any(i not in used and _key_match(a, e, metric=False) for i, a in enumerate(observations)):
                counts["metric_errors"] += 1
            elif any(i not in used and _key_match(a, e, entity=False) for i, a in enumerate(observations)):
                counts["entity_errors"] += 1
            else:
                counts["missing"] += 1

    for e in optional:
        for i, a in enumerate(observations):
            if i not in used and _key_match(a, e):
                used.add(i)
                break

    fp = len(observations) - len(used)
    tp = counts["tp"]
    fn = counts["fn"]
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "expected": len(required),
        "extracted_total": len(observations),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "exact": counts["exact"],
        "exact_rate": round(counts["exact"] / len(required), 4) if required else 0.0,
        "scale_errors": counts["scale_errors"],
        "sign_errors": counts["sign_errors"],
        "value_errors": counts["value_errors"],
        "currency_errors": counts["currency_errors"],
        "period_errors": counts["period_errors"],
        "metric_errors": counts["metric_errors"],
        "entity_errors": counts["entity_errors"],
        "missing": counts["missing"],
    }


def extract_pdf_pages_text(pdf_path: Path) -> list[str]:
    raw = subprocess.check_output(["pdftotext", str(pdf_path), "-"], stderr=subprocess.DEVNULL).decode("utf-8", "ignore")
    pages = raw.split("\x0c")
    if pages and not pages[-1].strip():
        pages.pop()
    return pages


def format_pages_prompt(filename: str, pages: list[tuple[int, str]]) -> str:
    parts = [f"Document: {filename}\nExtract all financial statement facts from the pages below.\n"]
    for pno, text in pages:
        parts.append(f"\n--- PAGE {pno} ---\n{text.strip()}\n")
    return "".join(parts)


def chunk_pages(pages: list[str], max_chars: int = 60000) -> list[list[tuple[int, str]]]:
    chunks: list[list[tuple[int, str]]] = []
    cur: list[tuple[int, str]] = []
    cur_len = 0
    for idx, text in enumerate(pages, start=1):
        t = text.strip()
        if not t:
            continue
        if cur and cur_len + len(t) > max_chars:
            chunks.append(cur)
            cur = []
            cur_len = 0
        cur.append((idx, t))
        cur_len += len(t)
    if cur:
        chunks.append(cur)
    return chunks


def normalize_obs_for_scorer(raw_obs: list[dict[str, Any]], filename: str) -> list[dict[str, Any]]:
    out = []
    for o in raw_obs:
        if not isinstance(o, dict):
            continue
        val = o.get("value_normalized")
        if val is None:
            val = o.get("value")
        out.append({
            "doc": filename,
            "entity": str(o.get("entity") or ""),
            "counterparty": o.get("counterparty"),
            "metric_name": str(o.get("metric_name") or o.get("metric_code") or ""),
            "metric_code": str(o.get("metric_code") or "").lower().strip(),
            "value_raw": str(val or ""),
            "value_normalized": str(val or ""),
            "unit_scale": str(o.get("unit_scale") or "units").lower(),
            "currency": o.get("currency"),
            "period_start": o.get("period_start"),
            "period_end": o.get("period_end"),
            "period_granularity": str(o.get("period_granularity") or "year"),
            "source_page": o.get("source_page"),
            "statement_section": None,
            "raw_display": str(val or ""),
        })
    return out


def run_fixture_suite(
    suite_name: str,
    fixture_list: list[Any],
    api_base: str,
    api_key: str,
    model: str,
    dry_run: bool,
) -> dict[str, Any]:
    expected = [r for fx in fixture_list for r in fixtures.expected_rows(fx)]
    if dry_run:
        return {"suite": suite_name, "dry_run": True, "documents": len(fixture_list), "expected_facts": len([e for e in expected if not e["optional"]])}

    all_obs: list[dict[str, Any]] = []
    prompt_tok = 0
    comp_tok = 0
    calls = 0
    errors = 0
    t0 = time.monotonic()

    def _run_one(fx: Any) -> tuple[str, dict[str, Any]]:
        prompt = format_pages_prompt(fx.filename, [(i + 1, p) for i, p in enumerate(fx.pages)])
        return fx.filename, call_chat_json(api_base, api_key, model, prompt)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for fname, res in ex.map(_run_one, fixture_list):
            calls += 1
            prompt_tok += res["prompt_tokens"]
            comp_tok += res["completion_tokens"]
            if not res["ok"]:
                errors += 1
            all_obs.extend(normalize_obs_for_scorer(res["observations"], fname))

    wall_s = round(time.monotonic() - t0, 2)
    acc = score_fixtures(expected, all_obs)
    return {
        "suite": suite_name,
        "documents": len(fixture_list),
        "llm_calls": calls,
        "errors": errors,
        "wall_s": wall_s,
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "accuracy": acc,
    }


def run_large_filings_benchmark(
    api_base: str,
    api_key: str,
    model: str,
    dry_run: bool,
) -> dict[str, Any]:
    """Tests 4 representative real public filings from stress_corpus spanning 80p to 1,031p:
    1) Whole-doc direct upload (proves context-window / payload limits on large filings)
    2) Fair naive 60k-char fixed chunking (no Rust boilerplate filter, no pgvector, no facts.py checks)
    """
    manifest = json.loads((ROOT / "eval/manifests/stress.json").read_text(encoding="utf-8"))
    target_docs = {"apple_10k_fy2025", "3m_10k_fy2023", "wipro_20f_fy2025", "santander_20f_2025"}
    selected = [d for d in manifest["documents"] if d["corpus_doc"] in target_docs]
    corpus_root = ROOT / "data/stress_corpus"
    aliases = manifest.get("entity_aliases", {})

    whole_doc_results: dict[str, Any] = {}
    whole_doc_all_obs: list[dict[str, Any]] = []
    chunked_results: dict[str, Any] = {}
    chunked_all_obs: list[dict[str, Any]] = []
    expected_all: list[dict[str, Any]] = []

    # Run whole-doc calls in parallel across all 4 filings
    prepared: list[tuple[dict[str, Any], str, list[str], int, int]] = []
    for doc in selected:
        fname = Path(doc["path"]).name
        pdf_path = corpus_root / "pdfs" / fname
        pages = extract_pdf_pages_text(pdf_path)
        raw_chars = sum(len(p) for p in pages)
        est_tokens = raw_chars // 4
        exp = corpus.load_expected(corpus_root, doc["corpus_doc"], doc["issuer"], fname)
        expected_all.extend(exp)
        prepared.append((doc, fname, pages, raw_chars, est_tokens))

    if dry_run:
        for _, fname, pages, raw_chars, est_tokens in prepared:
            chunks = chunk_pages(pages, max_chars=60000)
            whole_doc_results[fname] = {"pages": len(pages), "raw_chars": raw_chars, "est_tokens": est_tokens, "dry_run": True}
            chunked_results[fname] = {"pages": len(pages), "chunks": len(chunks), "dry_run": True}
        return {"whole_doc": whole_doc_results, "chunked": chunked_results}

    def _run_whole(item: tuple[dict[str, Any], str, list[str], int, int]) -> tuple[str, list[str], int, int, dict[str, Any]]:
        _, fname, pages, raw_chars, est_tokens = item
        whole_prompt = format_pages_prompt(fname, [(i + 1, p) for i, p in enumerate(pages)])
        return fname, pages, raw_chars, est_tokens, call_chat_json(api_base, api_key, model, whole_prompt)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for fname, pages, raw_chars, est_tokens, w_res in ex.map(_run_whole, prepared):
            w_obs = normalize_obs_for_scorer(w_res["observations"], fname) if w_res["ok"] else []
            whole_doc_all_obs.extend(w_obs)
            whole_doc_results[fname] = {
                "pages": len(pages),
                "raw_chars": raw_chars,
                "est_tokens": est_tokens,
                "ok": w_res["ok"],
                "truncated": w_res.get("truncated", False),
                "finish_reason": w_res.get("finish_reason"),
                "error_type": w_res["error_type"],
                "error": (w_res["error"] or "")[:240] if not w_res["ok"] else None,
                "elapsed_s": w_res["elapsed_s"],
                "prompt_tokens": w_res["prompt_tokens"],
                "completion_tokens": w_res["completion_tokens"],
                "observations_returned": len(w_obs),
            }
            print(f"  [whole-doc] {fname} ({len(pages)}p, ~{est_tokens:,} tok): ok={w_res['ok']} finish={w_res.get('finish_reason')} err={w_res['error_type']} tok={w_res['prompt_tokens']:,} comp={w_res['completion_tokens']:,} obs={len(w_obs)}", flush=True)

    # Run fair 60k-char fixed-window chunked direct calls concurrently across <=250p filings
    all_chunk_jobs: list[tuple[str, list[tuple[int, str]]]] = []
    doc_chunk_meta: dict[str, dict[str, Any]] = {}
    for _, fname, pages, raw_chars, est_tokens in prepared:
        chunks = chunk_pages(pages, max_chars=60000)
        if len(chunks) > 20:
            chunked_results[fname] = {
                "pages": len(pages),
                "chunks": len(chunks),
                "skipped_for_cost": True,
                "est_prompt_tokens_if_chunked": est_tokens + len(chunks) * 500,
                "errors": 0,
                "wall_s": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "observations_returned": 0,
            }
            print(f"  [chunked]   {fname}: {len(chunks)} chunks (~{est_tokens:,} tok) skipped for spend cap", flush=True)
            continue
        doc_chunk_meta[fname] = {"pages": len(pages), "chunks": len(chunks), "errors": 0, "prompt_tokens": 0, "completion_tokens": 0, "obs": []}
        for ch in chunks:
            all_chunk_jobs.append((fname, ch))

    t_chunk_all = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=15) as ex:
        futs = [(fname, ex.submit(call_chat_json, api_base, api_key, model, format_pages_prompt(fname, ch))) for fname, ch in all_chunk_jobs]
        for fname, fut in futs:
            r = fut.result()
            m = doc_chunk_meta[fname]
            m["prompt_tokens"] += r["prompt_tokens"]
            m["completion_tokens"] += r["completion_tokens"]
            if not r["ok"]:
                m["errors"] += 1
            else:
                m["obs"].extend(normalize_obs_for_scorer(r["observations"], fname))
    chunk_wall_all = round(time.monotonic() - t_chunk_all, 2)

    for fname, m in doc_chunk_meta.items():
        chunked_all_obs.extend(m["obs"])
        chunked_results[fname] = {
            "pages": m["pages"],
            "chunks": m["chunks"],
            "errors": m["errors"],
            "wall_s": chunk_wall_all,
            "prompt_tokens": m["prompt_tokens"],
            "completion_tokens": m["completion_tokens"],
            "observations_returned": len(m["obs"]),
        }
        print(f"  [chunked]   {fname} ({m['chunks']} chunks): tok={m['prompt_tokens']:,} obs={len(m['obs'])} errs={m['errors']}", flush=True)

    if dry_run:
        return {"whole_doc": whole_doc_results, "chunked": chunked_results}

    # Score whole-doc across all 4 filings, and chunked across the 3 chunked filings (Apple, 3M, Wipro)
    chunked_docs_run = {k for k, v in chunked_results.items() if not v.get("skipped_for_cost")}
    expected_chunked = [e for e in expected_all if e["doc"] in chunked_docs_run]
    w_scored = corpus.score_corpus(expected_all, {"observations": whole_doc_all_obs, "extractions": [], "nodes": []}, {}, aliases)
    w_scored.pop("outcomes", None)
    scored = corpus.score_corpus(expected_chunked, {"observations": chunked_all_obs, "extractions": [], "nodes": []}, {}, aliases)
    scored.pop("outcomes", None)

    return {
        "whole_doc": {
            "documents": whole_doc_results,
            "corpus_recall": w_scored,
        },
        "chunked": {
            "documents": chunked_results,
            "totals": {
                "documents": len(chunked_results),
                "pages": sum(v["pages"] for v in chunked_results.values()),
                "chunks": sum(v["chunks"] for v in chunked_results.values()),
                "prompt_tokens": sum(v["prompt_tokens"] for v in chunked_results.values()),
                "completion_tokens": sum(v["completion_tokens"] for v in chunked_results.values()),
                "wall_s_sum": round(sum(v["wall_s"] for v in chunked_results.values()), 2),
                "observations_returned": sum(v["observations_returned"] for v in chunked_results.values()),
                "errors": sum(v["errors"] for v in chunked_results.values()),
            },
            "corpus_recall": scored,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Direct-to-LLM vs. Vouch benchmark")
    ap.add_argument("--dry-run", action="store_true", help="Inspect corpus sizes and chunk counts without calling any LLM API")
    ap.add_argument("--out", default="eval/baselines/real/direct_llm/summary.json", help="Output JSON path")
    args = ap.parse_args()

    if not args.dry_run and os.environ.get("CONFIRM_REAL_API_SPEND") != "yes":
        raise SystemExit("Refusing to call paid LLM API without CONFIRM_REAL_API_SPEND=yes (use --dry-run to preview).")

    cfg = load_llm_config(ROOT / "config/models.yaml")
    dotenv = load_dotenv(ROOT / ".env")
    api_base = cfg.get("api_base") or os.environ.get("AZURE_AI_ENDPOINT") or dotenv.get("AZURE_AI_ENDPOINT", "")
    key_env = cfg.get("api_key_env", "AZURE_AI_API_KEY")
    api_key = os.environ.get(key_env) or dotenv.get(key_env, "")
    model = cfg.get("primary_model", "openai/gpt-6.2-sol")

    if not args.dry_run and (not api_base or not api_key):
        raise SystemExit(f"Missing api_base or {key_env} in environment / .env")

    all_fx = fixtures.all_fixtures()
    orig_manifest = json.loads((ROOT / "eval/manifests/original.json").read_text(encoding="utf-8"))
    new_manifest = json.loads((ROOT / "eval/manifests/new.json").read_text(encoding="utf-8"))
    orig_names = [d["fixture"] for d in orig_manifest["documents"]]
    new_names = [d["fixture"] for d in new_manifest["documents"]]
    orig_fx = [all_fx[n] for n in orig_names if n in all_fx]
    new_fx = [all_fx[n] for n in new_names if n in all_fx]

    print(f"Model: {model} | Dry-run: {args.dry_run}", flush=True)
    orig_res = run_fixture_suite("original", orig_fx, api_base, api_key, model, args.dry_run)
    print(f"[original] {json.dumps(orig_res.get('accuracy', orig_res))}", flush=True)
    new_res = run_fixture_suite("new", new_fx, api_base, api_key, model, args.dry_run)
    print(f"[new]      {json.dumps(new_res.get('accuracy', new_res))}", flush=True)
    large_res = run_large_filings_benchmark(api_base, api_key, model, args.dry_run)

    report = {
        "model": model,
        "dry_run": args.dry_run,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fixtures": {
            "original": orig_res,
            "new": new_res,
        },
        "large_filings": large_res,
    }
    if args.dry_run:
        print(json.dumps(report, indent=2))
        return

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
