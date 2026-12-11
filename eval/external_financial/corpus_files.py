"""Acquire, verify, or mount the frozen external financial PDF suites."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from decimal import Decimal
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corpus import load_expected, sha256_file


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_pdf(path, spec):
    with path.open("rb") as pdf:
        if not pdf.read(8).startswith(b"%PDF-"):
            raise ValueError(f"{path}: missing PDF signature")
    if sha256_file(path) != spec["sha256"] or path.stat().st_size != spec["bytes"]:
        raise ValueError(f"{path}: differs from the frozen source bytes")
    info = subprocess.run(
        ["pdfinfo", str(path)], check=True, capture_output=True, text=True,
        env={**os.environ, "LC_ALL": "C"}, timeout=30,
    )
    pages = re.search(r"^Pages:\s+(\d+)$", info.stdout, re.MULTILINE)
    if not pages or int(pages[1]) != spec["pages"]:
        raise ValueError(f"{path}: wrong page count")


def acquire(path, spec):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staged:
        downloaded = Path(staged) / path.name
        subprocess.run(
            ["curl", "--fail", "--silent", "--show-error", "--location",
             "--proto", "=https", "--proto-redir", "=https", "--retry", "2",
             "--max-time", "120", "--output", str(downloaded), spec["source_url"]],
            check=True,
        )
        check_pdf(downloaded, spec)
        # Keep nonmatching or interrupted responses out of the corpus.
        downloaded.replace(path)


def check_gold(metadata, doc):
    doc_id = doc["corpus_doc"]
    filename = Path(doc["path"]).name
    path = metadata / "ground_truth" / f"{doc_id}.facts.json"
    facts = json.loads(path.read_text(encoding="utf-8"))["facts"]
    if len(facts) != doc["gold_facts"] or len({row["fact_id"] for row in facts}) != len(facts):
        raise ValueError(f"{path}: wrong fact count or repeated ID")
    expected = load_expected(metadata, doc_id, doc["issuer"], filename)
    if len(expected) != len(facts):
        raise ValueError(f"{path}: duplicate or disabled facts after scorer load")
    for row, loaded in zip(facts, expected):
        end = date.fromisoformat(row["period_end"])
        start = row["period_start"]
        if (start is None and row["period_type"] != "instant") or (
            start is not None and (row["period_type"] != "duration" or date.fromisoformat(start) > end)
        ):
            raise ValueError(f"{row['fact_id']}: invalid period")
        citation = row["check"]
        (page,) = citation["pages"]
        if not 1 <= page <= doc["pages"] or not all(
            citation[key] for key in ("statement", "printed_row", "printed_column", "printed_scale")
        ) or not row["reporting_scope"]:
            raise ValueError(f"{row['fact_id']}: incomplete citation")
        if row["currency"] != doc["reporting_currency"] or Decimal(loaded["printed_value"]) != Decimal(row["value"]):
            raise ValueError(f"{row['fact_id']}: currency or printed value disagrees with scorer")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acquire", "verify", "prepare"))
    parser.add_argument("--metadata", required=True, type=Path, help="directory with manifest, checksums, and gold")
    parser.add_argument("--data", required=True, type=Path, help="directory holding or receiving PDFs and runtime files")
    parser.add_argument("--runtime-root", help="absolute data path as seen by the eval client; defaults to the host path")
    args = parser.parse_args()
    metadata, data = args.metadata.resolve(), args.data.resolve()
    frozen_manifest = metadata / "manifest.json"
    checksum_file = metadata / "SHA256SUMS"
    checksums = {rel: digest for digest, rel in
                 (line.split("  ", 1) for line in checksum_file.read_text(encoding="utf-8").splitlines())}
    if checksums["manifest.json"] != sha256_file(frozen_manifest):
        raise ValueError("frozen manifest changed")
    manifest = json.loads(frozen_manifest.read_text(encoding="utf-8"))
    docs = manifest["documents"]
    if not docs or len({doc["sha256"] for doc in docs}) != len(docs):
        raise ValueError("empty corpus or duplicate PDFs")
    expected_names = {"manifest.json"}
    for doc in docs:
        doc_id = doc["corpus_doc"]
        if not re.fullmatch(r"[a-z0-9_]+", doc_id):
            raise ValueError(f"invalid document ID: {doc_id}")
        gold_rel = f"ground_truth/{doc_id}.facts.json"
        pdf_rel = f"pdfs/{doc_id}.pdf"
        expected_names.update((gold_rel, pdf_rel))
        if checksums[gold_rel] != sha256_file(metadata / gold_rel):
            raise ValueError(f"{gold_rel}: frozen gold changed")
        if checksums[pdf_rel] != doc["sha256"]:
            raise ValueError(f"{pdf_rel}: checksums disagree")
        check_gold(metadata, doc)
    if expected_names != set(checksums):
        raise ValueError("checksum inventory and frozen manifest disagree")

    runtime_root = PurePosixPath(args.runtime_root or str(data))
    if not runtime_root.is_absolute():
        parser.error("--runtime-root must be absolute")
    for doc in docs:
        doc_id = doc["corpus_doc"]
        pdf = data / "pdfs" / f"{doc_id}.pdf"
        if args.action == "acquire" and not pdf.exists():
            acquire(pdf, doc)
        check_pdf(pdf, doc)
        if args.action == "prepare":
            gold = metadata / "ground_truth" / f"{doc_id}.facts.json"
            destination = data / "ground_truth" / gold.name
            if gold != destination:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(gold, destination)
            doc["path"] = str(runtime_root / "pdfs" / pdf.name)
    if args.action == "prepare":
        manifest["corpus_root_on_host"] = str(data)
        manifest["corpus_root_in_container"] = str(runtime_root)
        manifest["corpus_manifest_sha256"] = checksums["manifest.json"]
        write_json(data / "runtime-manifest.json", manifest)
    print(f"{manifest['name']}: verified {len(docs)} PDFs and {sum(d['gold_facts'] for d in docs)} facts")


if __name__ == "__main__":
    main()
