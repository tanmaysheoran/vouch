#!/usr/bin/env python3
"""Evaluation harness (host side, standard library only).

  run       bring up an isolated stack on a fresh database, ingest a manifest, score, export,
            tear down. Mock mode by default; --mode real needs an explicit flag (paid APIs).
  corpus-manifest  write eval/manifests/stress*.json from data/stress_corpus (paths + SHA-256).
  rescore   recompute reports of a finished run from its raw_dump.json (no stack, no calls).
  compare   diff a result against a committed baseline; exit 1 on an F1 or exact-match drop.
  spread    aggregate several runs of the same suite (min / mean / max per metric).
  sample    draw a reproducible audit worksheet from a run's per-document export.
  pages     cut given pages of a PDF into a small PDF and/or PNGs for a reader.

Results go to data/eval_runs/<run-id>/<suite>/ (git-ignored). See eval/README.md.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO / "data" / "eval_runs"
TEST_IMAGES = ["rust-ingestor", "api", "python-test"]
STACKS = {
    "mock": {"project": "vouch_test", "file": "stacks/test.yml"},
    "real": {"project": "vouch_evalreal", "file": "stacks/eval-real.yml"},
}
SUITES = ["original", "new", "samples", "stress", "stress_small", "iter"]
CORPUS_DIR = REPO / "data" / "stress_corpus"
REAL_FLAG = "--i-understand-this-calls-paid-apis"


def sh(cmd: list[str], check: bool = True, capture: bool = False, env: dict | None = None,
       timeout: float | None = None) -> subprocess.CompletedProcess:
    print("+ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=REPO, check=check, text=True, env=env, timeout=timeout,
                          stdout=subprocess.PIPE if capture else None,
                          stderr=subprocess.STDOUT if capture else None)


class Stack:
    def __init__(self, mode: str, replay_mode: str, replay_dir: Path | None,
                 recording_mode: str | None = None) -> None:
        self.mode = mode
        spec = STACKS[mode]
        self.project = f'{spec["project"]}_{uuid.uuid4().hex[:10]}'
        self.base = ["docker", "compose", "-p", self.project, "-f", spec["file"]]
        if replay_mode != "off":
            self.base += ["-f", "stacks/replay.yml"]
        if replay_mode == "replay" and recording_mode == "real":
            self.base += ["-f", "stacks/replay-real-config.yml"]
        # Mock never reads a .env; real reads the repository's .env (never printed).
        self.base += ["--env-file", ".env" if mode == "real" else "/dev/null"]
        self.env = dict(os.environ)
        if replay_mode != "off":
            self.env["VOUCH_LLM_REPLAY_MODE"] = replay_mode
            self.env["VOUCH_LLM_REPLAY_DIR"] = str(replay_dir)
            self.env["VOUCH_CASSETTE_ACCESS"] = "ro" if replay_mode == "replay" else "rw"

    def compose(self, *args: str, check: bool = True, capture: bool = False, timeout: float | None = None):
        return sh(self.base + list(args), check=check, capture=capture, env=self.env, timeout=timeout)

    def down(self) -> None:
        self.compose("--profile", "tools", "down", "-v", "--remove-orphans", check=False)

    def container_states(self) -> list[dict]:
        out = sh(["docker", "ps", "-a", "--filter", f"label=com.docker.compose.project={self.project}",
                  "--format", "{{.Names}}"], capture=True, check=False).stdout.split()
        states = []
        for name in out:
            st = sh(["docker", "inspect", "--format",
                     "{{.State.Status}} {{.State.ExitCode}} {{.State.OOMKilled}} {{.RestartCount}}", name],
                    capture=True, check=False).stdout.split()
            if len(st) == 4:
                states.append({"container": name, "status": st[0], "exit_code": int(st[1]),
                               "oom_killed": st[2] == "true", "restarts": int(st[3])})
        return states


class MemorySampler(threading.Thread):
    """Peak memory per container of the project, sampled every few seconds via docker stats."""

    def __init__(self, project: str, interval: float = 3.0) -> None:
        super().__init__(daemon=True)
        self.project, self.interval = project, interval
        self.peaks: dict[str, float] = {}
        self._halt = threading.Event()

    @staticmethod
    def _mib(s: str) -> float:
        m = re.match(r"([\d.]+)\s*([KMG]i?B|B)", s.strip())
        if not m:
            return 0.0
        v, u = float(m.group(1)), m.group(2)
        return v * {"B": 1 / 2**20, "KiB": 1 / 1024, "KB": 1 / 1024, "MiB": 1, "MB": 1, "GiB": 1024, "GB": 1024}[u]

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                out = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.Name}}\t{{.MemUsage}}"],
                                     capture_output=True, text=True, timeout=30).stdout
                for line in out.splitlines():
                    name, _, usage = line.partition("\t")
                    if name.startswith(self.project + "-"):
                        mib = self._mib(usage.split("/")[0])
                        self.peaks[name] = max(self.peaks.get(name, 0.0), mib)
            except (subprocess.SubprocessError, OSError):
                pass
            self._halt.wait(self.interval)

    def stop(self) -> dict[str, float]:
        self._halt.set()
        self.join(timeout=40)
        return {k: round(v, 1) for k, v in sorted(self.peaks.items())}


def build_images() -> None:
    sh(["docker", "compose", "-p", "vouch_test", "-f", "stacks/test.yml", "--env-file", "/dev/null",
        "build", *TEST_IMAGES])


def fix_ownership(path: Path) -> None:
    if path.exists():
        sh(["docker", "run", "--rm", "--network", "none", "-v", f"{path}:/d", "--entrypoint", "chown",
            "vouch-test/python:latest", "-R", f"{os.getuid()}:{os.getgid()}", "/d"], check=False)


def run_once(args: argparse.Namespace, suite: str, run_id: str) -> int:
    run_dir = RUNS_DIR / run_id
    out_dir = run_dir / suite
    out_dir.mkdir(parents=True, exist_ok=True)
    replay_mode = "record" if args.record else ("replay" if args.replay else "off")
    replay_dir = None
    recording_mode = None
    if args.record:
        replay_dir = run_dir / "cassettes" / suite
        replay_dir.mkdir(parents=True)
        (replay_dir / "recording.json").write_text(json.dumps({"mode": args.mode}) + "\n")
    elif args.replay:
        replay_dir = Path(args.replay).resolve()
        metadata = replay_dir / "recording.json"
        if not metadata.is_file() or not (replay_dir / "embeddings-v1").is_dir():
            raise SystemExit(f"--replay requires a complete LLM and embedding recording: {replay_dir}")
        recording_mode = json.loads(metadata.read_text())["mode"]
        if recording_mode not in STACKS:
            raise SystemExit(f"Unknown recording mode: {recording_mode}")
    stack = Stack("mock" if args.replay else args.mode, replay_mode, replay_dir, recording_mode)
    sampler = MemorySampler(stack.project)
    sampler.start()
    t0 = time.monotonic()
    client = ["python", "/eval/client.py", "run", "--manifest", f"/eval/manifests/{suite}.json",
               "--out", f"/results/{run_id}/{suite}", "--mode", recording_mode or args.mode, "--replay-mode", replay_mode,
              "--timeout", str(args.timeout)]
    if replay_mode != "off":
        client += ["--cassettes", "/cassettes"]
    rc = 1
    try:
        rc = stack.compose("run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "eval", *client,
                           check=False).returncode
    finally:
        wall = time.monotonic() - t0
        peaks = sampler.stop()
        states = stack.container_states()
        logs = stack.compose("logs", "--no-color", "--timestamps", check=False, capture=True).stdout or ""
        (out_dir / "logs.txt").write_text(logs, encoding="utf-8")
        if args.mode == "real":
            stack.compose("run", "--rm", "--no-deps", "--user", f"{os.getuid()}:{os.getgid()}", "eval",
                          "python", "/eval/client.py", "redact", f"/results/{run_id}/{suite}/logs.txt", check=False)
        if not args.keep_up:
            stack.down()
        if replay_dir and args.record:
            fix_ownership(replay_dir)
        meta = {
            "run_id": run_id, "suite": suite, "mode": recording_mode or args.mode, "llm_replay": replay_mode,
            "replay_dir": str(replay_dir) if replay_dir else None, "exit_code": rc,
            "harness_wall_s": round(wall, 1), "peak_memory_mib": peaks, "containers": states,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "git_commit": sh(["git", "rev-parse", "HEAD"], capture=True, check=False).stdout.strip(),
            "git_dirty": bool(sh(["git", "status", "--porcelain"], capture=True, check=False).stdout.strip()),
        }
        (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        oom = [s["container"] for s in states if s["oom_killed"]]
        if oom:
            print(f"WARNING: OOM-killed containers: {oom}", flush=True)
    return rc


def cmd_run(args: argparse.Namespace) -> None:
    if args.replay and args.mode == "real":
        raise SystemExit("--replay runs on the offline stack; omit --mode real")
    if args.mode == "real" and not args.i_understand_this_calls_paid_apis:
        raise SystemExit(f"--mode real makes paid API calls; add {REAL_FLAG} (or use make eval-real).")
    if args.mode == "real" and not (REPO / ".env").is_file():
        raise SystemExit("--mode real needs the repository .env with AZURE_AI_API_KEY")
    if args.record and args.replay:
        raise SystemExit("--record and --replay are mutually exclusive")
    if not args.no_build:
        build_images()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    failures = 0
    for i in range(1, args.runs + 1):
        run_id = args.run_id or f"{args.mode}-{stamp}"
        if args.runs > 1:
            run_id = f"{run_id}-r{i}"
        for suite in args.suites:
            rc = run_once(args, suite, run_id)
            print(f"== {run_id}/{suite}: exit {rc} -> {RUNS_DIR / run_id / suite}", flush=True)
            failures += rc != 0
            if rc != 0 and args.mode == "real":
                raise SystemExit("Stopping: a real run failed; inspect logs before spending more.")
    if failures:
        raise SystemExit(1)


def cmd_corpus_manifest(args: argparse.Namespace) -> None:
    import hashlib

    root = Path(args.corpus).resolve()
    src = json.loads((root / "manifest.json").read_text())
    docs = []
    for d in src["documents"]:
        pdf = root / d["file"]
        sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
        if d.get("sha256") and d["sha256"] != sha:
            raise SystemExit(f"{pdf}: SHA-256 differs from the corpus manifest")
        docs.append({
            "corpus_doc": Path(d["file"]).stem,
            "path": f"/corpus/{d['file']}",
            "sha256": sha,
            "pages": d["pages"],
            "issuer": d["issuer"],
            "reporting_currency": d.get("reporting_currency"),
            "pdf_encryption": d.get("pdf_encryption"),
            "ground_truth_class": (d.get("ground_truth") or {}).get("class_"),
        })
    base = {
        "kind": "corpus",
        "description": "External stress corpus (git-ignored). The harness mounts data/stress_corpus at /corpus; "
                       "the client checks every PDF against the SHA-256 below before ingesting.",
        "corpus_root_on_host": "data/stress_corpus",
        "corpus_root_in_container": "/corpus",
        "corpus_manifest_sha256": hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest(),
        "ingest": "one_request_per_file",
        "entity_aliases": {},
    }
    existing = REPO / "eval/manifests/stress.json"
    if existing.exists():  # aliases are curated by hand; keep them
        old = json.loads(existing.read_text())
        base["entity_aliases"] = old.get("entity_aliases", {})
        if "entity_aliases_note" in old:
            base["entity_aliases_note"] = old["entity_aliases_note"]
    out = {"name": "stress", **base, "documents": docs}
    (REPO / "eval/manifests/stress.json").write_text(json.dumps(out, indent=1) + "\n")
    small = {"name": "stress_small", **base,
             "description": "Plumbing check on three small corpus documents. " + base["description"],
             "documents": [d for d in docs if d["corpus_doc"] in ("nvda_pr_q3fy27", "h41_20261210", "wipro_q2fy27_pr")]}
    (REPO / "eval/manifests/stress_small.json").write_text(json.dumps(small, indent=1) + "\n")
    print(f"wrote eval/manifests/stress.json ({len(docs)} documents) and stress_small.json")


def cmd_rescore(args: argparse.Namespace) -> None:
    for target in args.results:
        out_dir = Path(target).resolve()
        suite = out_dir.name
        run_id = out_dir.parent.name
        cassettes = out_dir.parent / "cassettes" / suite
        cmd = ["docker", "run", "--rm", "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}",
               "-v", f"{REPO / 'eval'}:/eval:ro", "-v", f"{out_dir.parent.parent}:/results",
               "-v", f"{CORPUS_DIR}:/corpus:ro"]
        extra = []
        if cassettes.is_dir():
            cmd += ["-v", f"{cassettes}:/cassettes:ro"]
            extra = ["--cassettes", "/cassettes"]
        cmd += ["vouch-test/python-test:latest", "python", "/eval/client.py", "rescore",
                "--manifest", f"/eval/manifests/{suite}.json", "--out", f"/results/{run_id}/{suite}", *extra]
        sh(cmd)


# -----------------------------------------------------------------------------
# compare / spread
# -----------------------------------------------------------------------------

ACC_KEYS = ["expected", "tp", "fp", "fn", "precision", "recall", "f1", "exact", "exact_rate",
            "within_0_5pct_rate", "scale_errors", "sign_errors", "period_errors", "entity_errors",
            "currency_errors", "metric_errors", "counterparty_errors", "missing", "granularity_errors", "duplicate_rows",
            "duplicate_rows_conflicting"]
TOTAL_KEYS = ["documents", "failed_documents", "bundles", "review", "review_rate", "fallback", "fallback_rate",
              "observations", "prompt_tokens", "completion_tokens", "replay_misses", "formulas_active"]


def _load_summary(p: str) -> tuple[dict, Path]:
    path = Path(p)
    if path.is_dir():
        path = path / "summary.json"
    return json.loads(path.read_text()), path.parent


def cmd_compare(args: argparse.Namespace) -> None:
    res, res_dir = _load_summary(args.result)
    base, base_dir = _load_summary(args.baseline)
    regress = []
    print(f"{'metric':28} {'baseline':>14} {'result':>14}")
    ra, ba = res.get("accuracy", {}), base.get("accuracy", {})
    for k in ACC_KEYS:
        if k in ra or k in ba:
            mark = "" if ra.get(k) == ba.get(k) else "  *"
            print(f"{k:28} {str(ba.get(k)):>14} {str(ra.get(k)):>14}{mark}")
    for k in TOTAL_KEYS:
        rv, bv = res.get("totals", {}).get(k), base.get("totals", {}).get(k)
        mark = "" if rv == bv else "  *"
        print(f"{'totals.' + k:28} {str(bv):>14} {str(rv):>14}{mark}")
    for k in ("f1", "exact_rate"):
        if k in ba and ra.get(k, 0) < ba[k] - args.tolerance:
            regress.append(f"{k} {ba[k]} -> {ra.get(k)}")
    # Rust-side node dumps (deterministic): report any change per document
    rn, bn = res_dir / "nodes_by_doc.json", base_dir / "nodes_by_doc.json"
    if bn.exists() and rn.exists():
        rnodes, bnodes = json.loads(rn.read_text()), json.loads(bn.read_text())
        for doc in sorted(set(rnodes) | set(bnodes)):
            if rnodes.get(doc) != bnodes.get(doc):
                print(f"nodes changed: {doc}")
    if regress:
        print("REGRESSION: " + "; ".join(regress))
        raise SystemExit(1)
    print("no regression in f1 / exact_rate")


LEDGER_FIELDS = ("doc", "entity", "counterparty", "metric_code", "metric_name", "line_label", "value_raw", "unit_scale",
                 "value_normalized", "currency", "period_start", "period_end", "period_granularity", "source_page",
                 "scope", "scope_name", "unit", "value_type", "origin", "needs_review", "verification_level",
                 "math_verified", "formula_check_status", "scale_multiplier", "period_label_raw")


def _ledger(data: dict) -> list[tuple]:
    rows = []
    for o in data["observations"]:
        dims = {k: v for k, v in (o.get("dimensions") or {}).items()}
        checks = {k: v for k, v in (o.get("checks") or {}).items()}
        rows.append(tuple(str(o.get(k)) for k in LEDGER_FIELDS) + (json.dumps(dims, sort_keys=True),
                                                                   json.dumps(checks, sort_keys=True),
                                                                   json.dumps(sorted(o.get("review_reasons") or []))))
    return rows


def cmd_ledger_diff(args: argparse.Namespace) -> None:
    """Compare semantic observations and formulas across two runs."""
    from collections import Counter
    data_a, data_b = (json.loads((Path(path) / "raw_dump.json").read_text()) for path in (args.a, args.b))
    a, b = Counter(_ledger(data_a)), Counter(_ledger(data_b))
    only_a, only_b = a - b, b - a
    formulas = [*data_a["formulas"], *data_b["formulas"]]
    # Older raw dumps lack some formula metadata. Compare fields available in both exports.
    formula_fields = set.intersection(*(set(f) for f in formulas)) if formulas else set()
    fa, fb = (
        Counter(json.dumps({k: f[k] for k in formula_fields}, sort_keys=True) for f in d["formulas"])
        for d in (data_a, data_b)
    )
    formulas_a, formulas_b = fa - fb, fb - fa
    report = {"rows_a": sum(a.values()), "rows_b": sum(b.values()), "only_in_a": sum(only_a.values()),
              "only_in_b": sum(only_b.values()), "formulas_a": sum(fa.values()), "formulas_b": sum(fb.values()),
              "identical": not any((only_a, only_b, formulas_a, formulas_b)),
              "formulas_only_in_a": [json.loads(f) for f in list(formulas_a)[:5]],
              "formulas_only_in_b": [json.loads(f) for f in list(formulas_b)[:5]],
              "examples_only_in_a": [dict(zip(LEDGER_FIELDS + ("dimensions", "checks", "review_reasons"), r))
                                     for r in list(only_a)[:5]],
              "examples_only_in_b": [dict(zip(LEDGER_FIELDS + ("dimensions", "checks", "review_reasons"), r))
                                     for r in list(only_b)[:5]]}
    text = json.dumps(report, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text if not report["identical"] else json.dumps(
        {k: report[k] for k in ("rows_a", "rows_b", "formulas_a", "formulas_b", "identical")}))


def cmd_spread(args: argparse.Namespace) -> None:
    runs = [_load_summary(p)[0] for p in args.results]
    out: dict = {"runs": len(runs), "suite": runs[0].get("suite"), "per_run": [], "accuracy": {}, "totals": {}}
    for r in runs:
        out["per_run"].append({"accuracy": {k: r.get("accuracy", {}).get(k) for k in ACC_KEYS},
                               "totals": {k: r.get("totals", {}).get(k) for k in TOTAL_KEYS}})
    for section, keys in (("accuracy", ACC_KEYS), ("totals", TOTAL_KEYS)):
        for k in keys:
            vals = [r.get(section, {}).get(k) for r in runs]
            if all(isinstance(v, (int, float)) for v in vals):
                out[section][k] = {"min": min(vals), "mean": round(sum(vals) / len(vals), 4), "max": max(vals),
                                   "spread": round(max(vals) - min(vals), 4)}
    text = json.dumps(out, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)


# -----------------------------------------------------------------------------
# sample / pages
# -----------------------------------------------------------------------------

VERDICTS = ["correct", "wrong value", "wrong scale", "wrong sign", "wrong period", "wrong entity",
            "wrong metric", "not found on the cited page"]


def cmd_sample(args: argparse.Namespace) -> None:
    doc_dir = Path(args.run) / "docs" / args.doc
    if not doc_dir.is_dir():
        avail = sorted(p.name for p in (Path(args.run) / "docs").glob("*"))
        raise SystemExit(f"No export for {args.doc} under {args.run}/docs; available: {avail}")
    obs = json.loads((doc_dir / "observations.json").read_text())
    pages = json.loads((doc_dir / "pages.json").read_text())
    rng = random.Random(args.seed)
    obs_sorted = sorted(obs, key=lambda o: o["observation_id"])
    picked = rng.sample(obs_sorted, min(args.n, len(obs_sorted)))
    covered = set(pages["pages_in_some_bundle"])
    numeric = pages["numeric_table_pages"]
    in_b = [p for p in numeric if p in covered]
    out_b = [p for p in numeric if p not in covered]
    half = args.pages // 2
    pick_out = rng.sample(out_b, min(len(out_b), args.pages - min(half, len(in_b))))
    pick_in = rng.sample(in_b, min(len(in_b), args.pages - len(pick_out)))
    sampled_pages = sorted(pick_in + pick_out)
    by_page: dict[int, list] = {}
    for o in obs:
        by_page.setdefault(int(o["source_page"]), []).append(o)

    def obs_view(o: dict) -> dict:
        return {k: o.get(k) for k in ("observation_id", "entity", "counterparty", "metric_name", "metric_code",
                                      "value_raw", "unit_scale", "value_normalized", "currency", "period_start",
                                      "period_end", "period_granularity", "period_label_raw", "statement_section",
                                      "source_page", "raw_display", "bundle_index")}

    sheet = {
        "run": str(Path(args.run).resolve()),
        "document": args.doc,
        "seed": args.seed,
        "page_count": pages["page_count"],
        "population": {"observations": len(obs), "numeric_table_pages": len(numeric),
                       "numeric_table_pages_in_a_bundle": len(in_b), "numeric_table_pages_in_no_bundle": len(out_b)},
        "verdict_options": VERDICTS,
        "observations": [{**obs_view(o), "verdict": None, "text_seen_on_page": None, "reader_note": None}
                         for o in picked],
        "pages": [{"page": p, "in_a_bundle": p in covered,
                   "pipeline_extracted_on_this_page": [
                       {k: o.get(k) for k in ("metric_name", "value_raw", "unit_scale", "currency",
                                              "period_label_raw", "period_start", "period_end")}
                       for o in by_page.get(p, [])],
                   "figures_not_extracted": [], "reader_note": None} for p in sampled_pages],
    }
    out = Path(args.out) if args.out else doc_dir / f"audit_sample_seed{args.seed}.json"
    out.write_text(json.dumps(sheet, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    md = [f"# Audit worksheet: {args.doc} (seed {args.seed})", "",
          f"Run: `{sheet['run']}`. Fill one verdict per observation from: " + ", ".join(VERDICTS) + ".",
          "Quote the text you saw on the page. For each sampled page, list the figures on it that the "
          "pipeline did not extract.", "", "## Observations (precision)", ""]
    for i, o in enumerate(sheet["observations"], 1):
        md.append(f"{i}. p.{o['source_page']} | {o['entity']} | {o['metric_name']} ({o['metric_code']}) | "
                  f"raw {o['value_raw']} {o['unit_scale']} {o['currency'] or ''} -> {o['value_normalized']} | "
                  f"{o['period_label_raw']} [{o['period_start']}..{o['period_end']}] | shown as {o['raw_display']!r}")
        md.append("   - verdict: \n   - text seen on page: ")
    md += ["", "## Pages (rough recall)", ""]
    for p in sheet["pages"]:
        md.append(f"- p.{p['page']} ({'in a bundle' if p['in_a_bundle'] else 'in NO bundle'}); "
                  f"pipeline extracted {len(p['pipeline_extracted_on_this_page'])} figure(s) here")
        md.append("   - figures not extracted: ")
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out} and {out.with_suffix('.md')}")
    print(f"pages to open: {','.join(str(p) for p in sorted({o['source_page'] for o in picked} | set(sampled_pages)))}")


def parse_pages(spec: str) -> list[int]:
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            pages.update(range(int(a), int(b) + 1))
        elif part:
            pages.add(int(part))
    return sorted(pages)


def cmd_pages(args: argparse.Namespace) -> None:
    pdf = Path(args.pdf).resolve()
    pages = parse_pages(args.pages)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tools = all(shutil.which(t) for t in ("pdfseparate", "pdfunite", "pdftoppm"))

    def run(cmd: list[str]) -> None:
        if tools:
            subprocess.run(cmd, check=True)
        else:  # same poppler tools from the pipeline image
            mapped = [c.replace(str(pdf.parent), "/in").replace(str(out), "/out") for c in cmd]
            subprocess.run(["docker", "run", "--rm", "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}",
                            "-v", f"{pdf.parent}:/in:ro", "-v", f"{out}:/out", "--entrypoint", mapped[0],
                            "vouch-test/python:latest", *mapped[1:]], check=True)

    stem = pdf.stem
    if args.format in ("pdf", "both"):
        parts = []
        for p in pages:
            part = out / f".{stem}_p{p}.pdf"
            run(["pdfseparate", "-f", str(p), "-l", str(p), str(pdf), str(part)])
            parts.append(str(part))
        target = out / f"{stem}_pages_{args.pages.replace(',', '_')}.pdf"
        run(["pdfunite", *parts, str(target)])
        for part in parts:
            Path(part).unlink(missing_ok=True)
        print(f"wrote {target}")
    if args.format in ("png", "both"):
        for p in pages:
            prefix = out / f"{stem}_p{p:04d}"
            run(["pdftoppm", "-png", "-r", str(args.dpi), "-f", str(p), "-l", str(p), "-singlefile", str(pdf), str(prefix)])
            print(f"wrote {prefix}.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--mode", choices=["mock", "real"], default="mock")
    r.add_argument("--suites", nargs="+", choices=SUITES, default=["original", "new"])
    r.add_argument("--runs", type=int, default=1, help="repeat on a fresh database each time")
    r.add_argument("--run-id", default=None)
    r.add_argument("--record", action="store_true", help="record every LLM response (prompts included)")
    r.add_argument("--replay", default=None, help="serve LLM responses from this recording directory")
    r.add_argument("--timeout", type=float, default=900, help="seconds to wait for documents per phase")
    r.add_argument("--keep-up", action="store_true", help="leave the stack running after the run")
    r.add_argument("--no-build", action="store_true")
    r.add_argument(REAL_FLAG, action="store_true", dest="i_understand_this_calls_paid_apis")
    r.set_defaults(func=cmd_run)

    cm = sub.add_parser("corpus-manifest")
    cm.add_argument("--corpus", default=str(CORPUS_DIR))
    cm.set_defaults(func=cmd_corpus_manifest)

    rs = sub.add_parser("rescore")
    rs.add_argument("results", nargs="+", help="data/eval_runs/<run-id>/<suite>")
    rs.set_defaults(func=cmd_rescore)

    c = sub.add_parser("compare")
    c.add_argument("result")
    c.add_argument("baseline")
    c.add_argument("--tolerance", type=float, default=0.0)
    c.set_defaults(func=cmd_compare)

    ld = sub.add_parser("ledger-diff", help="diff the stored ledgers of two runs (replay proof)")
    ld.add_argument("a")
    ld.add_argument("b")
    ld.add_argument("--out")
    ld.set_defaults(func=cmd_ledger_diff)

    s = sub.add_parser("spread")
    s.add_argument("results", nargs="+")
    s.add_argument("--out")
    s.set_defaults(func=cmd_spread)

    a = sub.add_parser("sample")
    a.add_argument("--run", required=True, help="data/eval_runs/<run-id>/<suite>")
    a.add_argument("--doc", required=True, help="document filename")
    a.add_argument("--n", type=int, default=20)
    a.add_argument("--pages", type=int, default=6)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--out")
    a.set_defaults(func=cmd_sample)

    p = sub.add_parser("pages")
    p.add_argument("--pdf", required=True)
    p.add_argument("--pages", required=True, help="e.g. 3,7,10-12")
    p.add_argument("--out", required=True)
    p.add_argument("--format", choices=["pdf", "png", "both"], default="both")
    p.add_argument("--dpi", type=int, default=110)
    p.set_defaults(func=cmd_pages)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
