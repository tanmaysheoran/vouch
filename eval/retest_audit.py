#!/usr/bin/env python3
"""Re-test page-audit findings against a newer run of the same documents.

    python3 eval/retest_audit.py --audit data/audit --old data/eval_runs/real-samples-r1/samples \
        --new data/eval_runs/s3-samples-r1/samples

For every observation a reader judged faulty, the old ledger row is looked up (by observation
id, or through the seeded worksheet the reader filled in) and the newer run is checked for the
same erroneous row: same document, entity, value, period end and cited page.

  still_stored       the same row is in the new ledger (verified or not is reported too)
  sent_to_review     the same value from the same page is in rejected_facts or flagged
  absent             not in the new ledger; the page was in a bundle, so the fault did not recur
  not_retested       the page was in no bundle this run, so nothing can be said

Also counts the fault classes the readers reported, over every stored row of both runs.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path


def dec(v) -> Decimal | None:
    try:
        return Decimal(str(v))
    except (InvalidOperation, TypeError):
        return None


def load_run(path: Path) -> dict:
    data = json.loads((path / "raw_dump.json").read_text())
    pages_in_bundle: dict[str, set[int]] = {}
    for doc_dir in (path / "docs").iterdir():
        pages = json.loads((doc_dir / "pages.json").read_text())
        pages_in_bundle[doc_dir.name] = set(pages["pages_in_some_bundle"])
    data["pages_in_bundle"] = pages_in_bundle
    return data


def audited_faults(audit_dir: Path, old: dict, old_path: Path) -> list[dict]:
    by_id = {o["observation_id"]: o for o in old["observations"]}
    faults = []
    for vf in sorted(audit_dir.glob("*/verdicts.json")):
        v = json.loads(vf.read_text())
        doc = v.get("document", vf.parent.name)
        doc_file = doc if doc.endswith(".pdf") else doc + ".pdf"
        sheet_path = old_path / "docs" / doc_file / "audit_sample_seed1.json"
        sheet = json.loads(sheet_path.read_text())["observations"] if sheet_path.exists() else []
        if "stored_observations" in v:  # CalPERS: every stored row audited
            rows = [o for o in old["observations"] if o["doc"] == doc_file]
            for item in v["stored_observations"]:
                if item.get("verdict") == "correct":
                    continue
                match = [o for o in rows if str(o["value_raw"]).rstrip("0").rstrip(".") ==
                         str(item["stored_value_raw"]).rstrip("0").rstrip(".")]
                if match:
                    faults.append({"doc": doc_file, "verdict": item["verdict"], "old": match[0],
                                   "page": item.get("page")})
            continue
        for i, item in enumerate(v.get("observations", []), start=1):
            if str(item.get("verdict", "")).startswith("correct"):
                continue
            oid = item.get("observation_id")
            if not oid:
                idx = item.get("n") or item.get("sample_no") or i
                if 0 < idx <= len(sheet):
                    oid = sheet[idx - 1]["observation_id"]
            old_row = by_id.get(oid)
            if old_row is None:
                continue
            page = item.get("actual_page") or old_row["source_page"]
            faults.append({"doc": doc_file, "verdict": item.get("verdict"), "old": old_row, "page": page})
    return faults


def retest(faults: list[dict], new: dict) -> list[dict]:
    rows_by_doc = defaultdict(list)
    for o in new["observations"]:
        rows_by_doc[o["doc"]].append(o)
    rejected_by_doc = defaultdict(list)
    for r in new.get("rejected_facts", []):
        rejected_by_doc[r["doc"]].append(r)
    out = []
    for f in faults:
        o = f["old"]
        v_old = dec(o["value_normalized"])
        same = [
            n for n in rows_by_doc[f["doc"]]
            if dec(n["value_normalized"]) == v_old and n["period_end"] == o["period_end"]
            and n["entity"] == o["entity"] and n["source_page"] == o["source_page"]
        ]
        result = {"doc": f["doc"], "verdict": f["verdict"], "old_value": o["value_raw"], "old_page": o["source_page"],
                  "old_label": o.get("metric_name"), "page": f["page"]}
        if same and not any(n.get("needs_review") for n in same):
            checks = same[0].get("checks") or {}
            result["status"] = "still_stored"
            result["new_checks"] = checks
        elif same:
            result["status"] = "sent_to_review"
            result["how"] = "conflicting_value"
        elif any(dec(r["fact"].get("value_raw")) == dec(o["value_raw"]) and r["fact"].get("source_page") == o["source_page"]
                 for r in rejected_by_doc[f["doc"]]):
            result["status"] = "sent_to_review"
            result["how"] = "rejected by a check"
        elif f["page"] in new["pages_in_bundle"].get(f["doc"], set()) or o["source_page"] in new["pages_in_bundle"].get(f["doc"], set()):
            result["status"] = "absent"
        else:
            result["status"] = "not_retested"
        out.append(result)
    return out


DATE_RE = re.compile(r"^\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\s*$|\b(19|20)\d{2}-\d{2}-\d{2}\b")


def fault_classes(run: dict) -> dict:
    c = Counter()
    for o in run["observations"]:
        c["rows"] += 1
        display = (o.get("line_item_context") or {}).get("raw_display")
        if display is None:
            c["no_quote_kept"] += 1
        else:
            nums = [dec(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", display)]
            raw = dec(o["value_raw"])
            if not re.search(r"\d", display):
                c["value_from_text_without_digits"] += 1
            elif raw is not None and abs(raw) not in [abs(n) for n in nums if n is not None]:
                c["value_not_in_own_quote"] += 1
            if DATE_RE.search(display):
                c["date_stored_as_number"] += 1
        if o["source_page"] == 1:
            c["cites_page_1"] += 1
        if o["period_start"] == (o.get("created_at") or "")[:10]:
            c["period_is_run_date"] += 1
        if o.get("math_verified"):
            c["math_verified_true"] += 1
        checks = o.get("checks") or {}
        if checks:
            verifying = [checks.get(k) for k in ("quote", "on_page", "table_total", "formula", "reviewer")]
            if any(x == "passed" for x in verifying) and "failed" not in checks.values() and not o.get("needs_review"):
                c["verified_by_a_check"] += 1
        if o.get("needs_review"):
            c["flagged_for_review"] += 1
    return dict(c)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", default="data/audit")
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    old_path, new_path = Path(args.old), Path(args.new)
    old, new = load_run(old_path), load_run(new_path)
    faults = audited_faults(Path(args.audit), old, old_path)
    results = retest(faults, new)
    report = {
        "faulty_rows_retested": len(results),
        "by_status": dict(Counter(r["status"] for r in results)),
        "by_doc": {d: dict(Counter(r["status"] for r in results if r["doc"] == d)) for d in sorted({r["doc"] for r in results})},
        "fault_classes_old_run": {d: fault_classes({"observations": [o for o in old["observations"] if o["doc"] == d]})
                                  for d in sorted({o["doc"] for o in old["observations"]})},
        "fault_classes_new_run": {d: fault_classes({"observations": [o for o in new["observations"] if o["doc"] == d]})
                                  for d in sorted({o["doc"] for o in new["observations"]})},
        "rows": results,
    }
    text = json.dumps(report, indent=1, default=str)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(json.dumps({k: report[k] for k in ("faulty_rows_retested", "by_status", "by_doc")}, indent=1))


if __name__ == "__main__":
    main()
