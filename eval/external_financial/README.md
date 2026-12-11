# External financial PDF evaluation, v1

Eight public report PDFs from eight issuers and five report-template families form the development suite. The blind holdout is held separately by the evaluation custodian: six public PDFs from five issuers and five non-overlapping families. Documents were assigned before any extraction, keeping related issuers or templates together. Each suite has a separate manifest and checksum inventory. The holdout inventory's SHA-256 is pinned in `holdout-v1.sha256` without exposing the documents or labels.

The tracked development manifest records the primary-source URLs, issuer, publication type, year, page count, PDF permissions, checksum, and inclusion rationale. The PDFs are original publisher bytes. The bundles include short and long reports, annual and interim periods, non-US currencies, different scales, and comparative tables with different year orderings.

## Reproduce the development bundle

From the repository root, using Python 3, curl, and Poppler's `pdfinfo`:

```bash
tool=eval/external_financial/corpus_files.py
meta=eval/external_financial/dev
data=data/external_financial/dev
python3 "$tool" acquire --metadata "$meta" --data "$data"
python3 "$tool" verify  --metadata "$meta" --data "$data"  # offline
python3 "$tool" prepare --metadata "$meta" --data "$data" --runtime-root /external_corpus
```

`acquire` downloads only absent PDFs and refuses changed publisher bytes. `verify` checks the PDF signature, byte size, SHA-256, and page count, along with the frozen manifest, gold hashes, and scorer input. `prepare` verifies again, copies the gold into the runtime directory, and writes `runtime-manifest.json` with the selected paths. It leaves the frozen files as they were. To run the client on the host, omit `--runtime-root`.

The custodian can use the same commands for the holdout, passing its private bundle directory as both `--metadata` and `--data` and checking `SHA256SUMS` against the pinned digest. Keep that directory and any holdout outputs out of development runs and review.

## Harness integration

The existing `eval/client.py` accepts either runtime manifest explicitly. Its normal `run` command uses the same API, collector and frozen corpus scorer as the established suites. For containers, give only the `eval` service a read-only mount of the prepared directory at `/external_corpus`. For example, with an authorized isolated evaluation stack and its images available:

```bash
# Mock mode; use a fresh Compose project and a fresh output directory.
docker compose -p "$EVAL_PROJECT" -f stacks/test.yml --env-file /dev/null \
  run --rm --user "$(id -u):$(id -g)" \
  -v "$(realpath "$data"):/external_corpus:ro" eval \
  python /eval/client.py run --mode mock \
  --manifest /external_corpus/runtime-manifest.json \
  --out "/results/$EVAL_PROJECT/external_financial_dev_v1" --timeout 10800
```

The same client accepts `rescore` with `--manifest` and `--out` against a finished run. These suites are explicit inputs; the `eval/harness.py run --suites` shortcuts retain their existing fixed set.

## Gold and interpretation

Gold is transcribed from the issuer's printed statements independently of pipeline output. Each fact cites a one-based physical PDF page, the printed page label, statement, row, column, printed value and scale, and carries the full period, sign, currency and reporting scope. Parentheses are transcribed as negatives. Instant periods have only an end date. Gold samples facts from principal statements and is not exhaustive.

Use `summary.json` → `corpus_recall.hand_read` (or `all`) and `recall_with_plausible_metric`. The client console's `independent_sources` line refers to a separate structured-source category and will have no denominator here. The frozen scorer checks document, entity, date, currency and normalized value; metric agreement is supplemental, and reporting scope is recorded for audit rather than matched as a separate field. These gold files support recall, not precision or F1. Once holdout outputs inform implementation, the suite ceases to be unseen for subsequent iterations.
