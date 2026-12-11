#!/usr/bin/env python3
"""Re-test the page-audit findings in data/audit2 against a newer run.

    python3 eval/retest_audit2.py --audit data/audit2 \
        --old data/eval_runs/s3-samples-r2/samples data/eval_runs/s3-stress-r2/stress \
        --new data/eval_runs/s4-samples-r1/samples data/eval_runs/s4-stress-r1/stress --out retest.json

Every row a reader found faulty (sample documents: observations with faults, including mild ones;
corpus documents: rows in verified_vs_correct judged not correct) is looked up in the old run by
observation id. In the new run, the same printed number is looked for: same document, same page
(or a page the new run moved it to), same magnitude, preferring a row whose label shares words with
the old one. Outcome per fault:

  not_retested   the page was in no bundle of the new run
  gone           the page was bundled and no row holds that number there
  flagged        a row holds it and is waiting for review (needs_review)
  unverified     a row holds it at verification level 0 (the reasons are listed)
  verified       a row holds it at level 1 or 2

For each still-stored row the fields the fault was about are shown old -> new (metric name,
period, scope, unit, currency, sign), with a mechanical 'addressed' judgement where one is
possible; whether the new value of a field is right needs the page. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

SAMPLE_DOCS = ("adb-financial-report-2025", "calpers_acfr_2024", "infosys-ar-26", "mff-ar-2025-progress-report",
               "ril_integrated_ar_2025_26")


def dec(v) -> Decimal | None:
    try:
        return Decimal(str(v))
    except (InvalidOperation, TypeError):
        return None


def words(text: str | None) -> set[str]:
    return {w for w in re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).split() if len(w) > 2}


def load(paths: list[str]) -> tuple[list[dict], dict[str, set[int]]]:
    obs: list[dict] = []
    bundled: dict[str, set[int]] = defaultdict(set)
    for p in paths:
        path = Path(p)
        data = json.loads((path / "raw_dump.json").read_text())
        obs += data["observations"]
        for doc_dir in (path / "docs").iterdir():
            pages = json.loads((doc_dir / "pages.json").read_text())
            bundled[doc_dir.name] |= set(pages.get("pages_in_some_bundle", []))
    return obs, bundled


def faults(audit: Path) -> list[dict]:
    out = []
    for vf in sorted(audit.glob("*/verdicts.json")):
        name = vf.parent.name
        v = json.loads(vf.read_text())
        if name in SAMPLE_DOCS:
            for o in v.get("observations", []):
                fl = o.get("faults") or o.get("fault_types") or []
                verdict = str(o.get("verdict", ""))
                if isinstance(fl, str):
                    fl = [fl]
                fl = [x.get("type", "") + ": " + x.get("evidence", "") if isinstance(x, dict) else str(x) for x in fl]
                if name.startswith("ril") and verdict.lower() != "correct":
                    fl = [verdict] + fl
                if not fl and verdict.lower() not in ("correct", "all correct"):
                    fl = [verdict]
                if fl and o.get("observation_id"):
                    out.append({"doc": name + ".pdf", "observation_id": o["observation_id"], "faults": fl})
        else:
            for r in (v.get("verified_vs_correct") or {}).get("rows", []):
                if r.get("correct") is False and r.get("observation_id"):
                    out.append({"doc": name + ".pdf", "observation_id": r["observation_id"],
                                "faults": [r.get("reason") or "not correct"]})
    return out


def kind(fault_text: str) -> str:
    t = fault_text.lower()
    for k, pats in (("duplicate", ("duplicate",)), ("value", ("wrong value",)),
                    ("metric/label", ("metric", "label", "truncat")),
                    ("period", ("period", "span", "year/column", "balance")),
                    ("entity/scope", ("entity", "scope", "fund", "facility")),
                    ("scale/unit", ("scale", "unit", "mmt")), ("currency", ("currency", "usd", "inr")),
                    ("sign", ("sign",)), ("page", ("page",))):
        if any(p in t for p in pats):
            return k
    return "other"


def addressed(k: str, old: dict, new: dict) -> str | None:
    if k == "metric/label":
        return "yes" if (old.get("metric_name") != old.get("line_label") and new.get("metric_name") in
                         (new.get("display_label"), new.get("line_label"))) else "check"
    if k == "period":
        if old.get("period_granularity") != "point_in_time" and new.get("period_granularity") == "point_in_time":
            return "yes (now an instant)"
        return "same" if (old["period_start"], old["period_end"]) == (new["period_start"], new["period_end"]) else "changed"
    if k == "entity/scope":
        return "scope stated" if new.get("scope") not in (None, "unknown") and (
            new.get("scope") in ("consolidated", "standalone") or new.get("scope_name")) else "not stated"
    if k == "scale/unit":
        return "unit now stated" if new.get("unit") and not old.get("unit") else "same"
    if k == "currency":
        return "same" if (old.get("currency") or "") == (new.get("currency") or "") else "changed"
    if k == "sign":
        return "same" if dec(old["value_normalized"]) == dec(new["value_normalized"]) else "changed"
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", default="data/audit2")
    ap.add_argument("--old", nargs="+", required=True)
    ap.add_argument("--new", nargs="+", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    old_obs, _ = load(args.old)
    new_obs, bundled = load(args.new)
    by_id = {o["observation_id"]: o for o in old_obs}
    new_by_doc: dict[str, list[dict]] = defaultdict(list)
    for o in new_obs:
        new_by_doc[o["doc"]].append(o)
    results = []
    for f in faults(Path(args.audit)):
        old = by_id.get(f["observation_id"])
        if old is None:
            results.append({**f, "status": "old_row_not_found"})
            continue
        mag = abs(dec(old["value_normalized"]) or 0)
        cands = [n for n in new_by_doc[f["doc"]] if abs(dec(n["value_normalized"]) or 0) == mag
                 and (n["source_page"] == old["source_page"] or (n.get("checks") or {}).get("page") == f"corrected_from_{old['source_page']}")]
        lw = words(old.get("line_label"))
        cands.sort(key=lambda n: -len(lw & words(n.get("line_label"))))
        row = {"doc": f["doc"], "faults": f["faults"], "kinds": sorted({kind(x) for x in f["faults"]}),
               "old": {k: old.get(k) for k in ("metric_name", "line_label", "value_raw", "unit_scale", "currency", "period_start",
                                                "period_end", "period_granularity", "scope", "source_page")}}
        if not cands:
            row["status"] = "gone" if old["source_page"] in bundled.get(f["doc"], set()) else "not_retested"
        else:
            n = cands[0]
            row["new"] = {k: n.get(k) for k in ("metric_name", "display_label", "line_label", "value_raw", "unit_scale", "unit",
                                                 "currency", "period_start", "period_end", "period_granularity", "scope",
                                                 "scope_name", "source_page", "verification_level", "unverified_reasons",
                                                 "review_reasons")}
            row["copies"] = len(cands)
            row["status"] = ("flagged" if n.get("needs_review") else
                             "verified" if (n.get("verification_level") or 0) >= 1 else "unverified")
            row["addressed"] = {k: addressed(k, old, n) for k in row["kinds"] if addressed(k, old, n)}
        results.append(row)
    report = {
        "faulty_rows": len(results),
        "by_status": dict(Counter(r["status"] for r in results)),
        "by_doc": {d: dict(Counter(r["status"] for r in results if r["doc"] == d)) for d in sorted({r["doc"] for r in results})},
        "by_kind": {k: dict(Counter(r["status"] for r in results if k in r.get("kinds", [])))
                    for k in sorted({k for r in results for k in r.get("kinds", [])})},
        "rows": results,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("faulty_rows", "by_status", "by_doc", "by_kind")}, indent=1))


if __name__ == "__main__":
    main()
