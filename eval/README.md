# Evaluation harness

Measures extraction accuracy and per-stage timing on an isolated stack with a fresh
database per run. Nothing here touches the stack started by `docker compose up`.

| Path | What it is |
| --- | --- |
| `fixtures.py` | Synthetic fixtures and their ground truth. Expected rows are parsed from the same markdown that generates each PDF. The three original fixtures come from `python-pipeline/tests/fixtures/generate_pdfs.py`. |
| `manifests/*.json` | Suites: `original` (3 PDFs, 32 facts), `new` (7 PDFs, 68 facts; the restated Summit report is ingested in a second phase), `samples` (the real reports in `sample_pdfs/`, no expected values). |
| `client.py` | Runs inside the stack: ingests through the API, waits for every document (including formula discovery), reads Postgres directly, scores, exports. |
| `harness.py` | Host side: brings stacks up and down, plus `compare`, `spread`, `sample`, `pages`. Standard library only. |
| `baselines/` | Committed result summaries (`mock/`, `real/`) and, for fixtures, the staging node dumps. |

## Running

```bash
make eval                                   # mock mode, suites original + new (free, deterministic)
python3 eval/harness.py run --suites original --runs 3

# Compare a run with the committed baseline (exit 1 if F1 or exact-match rate drops)
python3 eval/harness.py compare data/eval_runs/<run-id>/original eval/baselines/mock/original

# Real LLM and embeddings, billed to the key in .env. Deliberately awkward to start:
make eval-real CONFIRM_REAL_API_SPEND=yes EVAL_SUITES="original new" EVAL_ARGS="--runs 3 --record"
make eval-real CONFIRM_REAL_API_SPEND=yes EVAL_SUITES=samples EVAL_ARGS="--record --timeout 5400"

# Re-run against recorded responses instead of the model (no spend)
python3 eval/harness.py run --mode mock --suites original --replay data/eval_runs/<run-id>/cassettes/original
```

The mock stack (`stacks/test.yml`) has no API keys and no internet. The real stack
(`stacks/eval-real.yml`) reads only `AZURE_AI_API_KEY` and the concurrency settings from
`.env`, takes providers and models from `config/models.yaml`, and publishes no ports.

Replay always uses the internal, credential-free stack, including for real recordings.
It rebuilds each LLM request from the same prompts, page images and parameters, and reads
all Rust and Python embeddings from the cassette by text hash and provider/endpoint/model/
dimensions. A missing entry fails the run; recordings made before embedding cassettes
were added are not complete recordings. Record/replay lets extraction calls overlap but
promotes documents in input order because metric and entity resolution share the ledger.
Use ordinary runs for throughput comparisons without that ordering.

To compare semantic observations and formulas across two replays, run
`python3 eval/harness.py ledger-diff <run-a>/<suite> <run-b>/<suite>`.
Check the summary for failed documents, embedding/extraction/discovery replay misses,
and successful discovery runs.

OpenAI-compatible embedding transport can be tested by setting `EMBEDDING_ENCODING=base64`
and/or `EMBEDDING_HTTP2=true` on an opted-in real recording. Base64 and float arrays decode
to the same PostgreSQL vector representation; a provider that explicitly rejects the
encoding option falls back to float arrays. HTTP/2 negotiates over TLS with HTTP/1.1 fallback.
Base64 is off by default. Rust retains its existing TLS negotiation unless
`EMBEDDING_HTTP2=false` forces HTTP/1.1; Python enables HTTP/2 only when requested.

## Stress corpus (real documents, recall only)

`data/stress_corpus/` (git-ignored, assembled separately) holds 31 public PDFs and
self-describing ground truth (`ground_truth/<doc>.facts.json`, values from SEC XBRL, IRS 990
and Treasury data, plus a few hand-read rows). `corpus.py` scores a run against it:

- Matching is on entity, period (instants: period end equal to the instant date) and
  currency, then on the value as printed (e.g. 313,122 million for a source value of
  313,121,685,246.84). Metric-name agreement is reported separately
  (`recall_with_plausible_metric`) using a conservative word-overlap heuristic, because the
  pipeline invents its own metric codes.
- A value match on a number printed with fewer than three significant digits counts only if
  the metric is also plausible (otherwise `short_value_unconfirmed`).
- Same digits at another power of ten is a scale error; opposite sign is a sign error.
- Every miss gets one cause from the exports (page never in a bundle; page in a bundle but
  the number is not in the parsed text; in the text but the model returned nothing; returned
  only inside a table; returned but lost in promotion or overwritten by another document).
- No precision or F1: each document prints far more numbers than are expected, so an
  unmatched ledger row is not an error. Precision on real documents comes from page audits.
- Hand-read rows are reported apart from independently sourced rows.

`manifests/stress.json` references each PDF by path and SHA-256 (the client refuses a
changed file) and carries the few entity aliases used, with the reasons, in
`entity_aliases_note`. Regenerate it with `python3 eval/harness.py corpus-manifest`
(aliases are kept). `stress_small` is a three-document plumbing check.

```bash
make eval-real CONFIRM_REAL_API_SPEND=yes EVAL_SUITES=stress EVAL_ARGS="--record --timeout 10800"
python3 eval/harness.py rescore data/eval_runs/<run-id>/stress   # re-score without a stack
```

## Committed baselines

- `baselines/mock/{original,new}/`: mock mode (identical across runs).
- `baselines/real/fixtures/r{1,2,3}/{original,new}/`: three real runs on fresh databases,
  with `spread_{original,new}.json` (min / mean / max per metric) and, under
  `r*/cassettes/`, every recorded LLM response for those runs (synthetic text only, about
  0.7 MB in total) so they can be replayed without spend.
- `baselines/real/stress/`: one real run of the 31-document stress corpus queued as one
  backlog (summary with recall, per-document timings and coverage). Its exports
  (`data/eval_runs/real-stress-r1/stress/docs/`, 35 MB) and recordings
  (`data/eval_runs/real-stress-r1/cassettes/stress/`, 12 MB) stay local.
- `baselines/real/samples/`: one real run of `sample_pdfs/` (speed, coverage, tokens).
  Its recordings (1.4 MB of text from the public reports) are not committed; they live in
  `data/eval_runs/real-samples-r1/cassettes/samples/` on the machine that made them.

`python3 eval/harness.py rescore data/eval_runs/<run-id>/<suite>` recomputes every report
file of a finished run from its `raw_dump.json`, for example after a ground-truth fix.

## What a run produces

`data/eval_runs/<run-id>/<suite>/` (git-ignored):

- `summary.json`: accuracy (precision / recall / F1 on the fact key entity + counterparty +
  metric + period + currency; exact Decimal match and within 0.5 % on the normalized amount;
  scale, sign, period, entity and currency error counts), review and fallback rates,
  tokens, per-document Rust and Python stage timings, page coverage, the restatement
  report, the Rust-side checks and (mock) the Rust/Python embedding parity check.
- `details.json`: the outcome of every expected row and every unmatched ledger row.
- `nodes_by_doc.json`: staging nodes and edges per fixture without ids, stable across runs.
- `docs/<file>/`: the audit export described below.
- `run_meta.json`: container exit codes, OOM kills, peak memory per container, commit.
- `logs.txt`: service logs (real runs: the API key is scrubbed).
- `cassettes/<suite>/` (with `--record`): one JSON per LLM request with prompt text, image
  hashes, response and token usage; `embeddings-v1/` contains the vectors, with no input
  text stored alongside them.

### Audit export (`docs/<file>/`)

All amounts are strings read straight from Postgres.

- `observations.json`: every promoted observation with entity, counterparty, metric name
  and code, raw value, unit scale, multiplier, normalized value, currency, period start /
  end / granularity / raw label, statement section, source page, raw display and footnote
  refs, math and formula status, model, fallback flag, extraction id and bundle index.
- `review.json`: extractions sent to review and not promoted, with validation errors and
  the raw JSON the model returned.
- `bundles.json`: per bundle the pages and node ids it covered, its extraction, and with
  `--record` the exact prompt(s) sent (primary and fallback).
- `pages.json`: pages in some bundle, pages in no bundle, pages with numeric table nodes.
- `nodes.json`: the staging nodes dump for the document.

## Audit worksheets

```bash
# 20 observations and 6 numeric-table pages (half in a bundle, half not), seed fixed
python3 eval/harness.py sample --run data/eval_runs/<run-id>/samples --doc infosys-ar-26.pdf --n 20 --pages 6 --seed 1

# Cut those pages out of the source PDF for a reader (PDF and 110-dpi PNGs)
python3 eval/harness.py pages --pdf sample_pdfs/infosys-ar-26.pdf --pages 12,57,203 --out data/audit/infosys
```

`sample` writes `audit_sample_seed<N>.json` and `.md` next to the export and prints the
page list to pass to `pages`.

## Known limits

- In mock mode the extractor only understands the original table shapes, so the `new`
  suite measures plumbing (it scores 0). Its value is the Rust-side checks and real runs.
- Cassettes match the recorded configuration and requests. Changing models, embeddings,
  document content or prompt construction may require a new recording. To replay a real
  recording with its original model settings, set `VOUCH_REPLAY_MODELS_FILE` to the
  absolute path of the original `models.yaml` before invoking the harness. For example,
  `git show 122620b:config/models.yaml` provides the pre-Sol configuration for Luna
  recordings made with those settings.
