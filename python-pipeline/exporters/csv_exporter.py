from __future__ import annotations

import csv
import io
import json
import zipfile
from typing import Any

CSV_BASE_FIELDS = [
    ("observation_id", "string", "Canonical observation UUID"),
    ("entity_name", "string", "Canonical reporting entity name"),
    ("entity_type", "string", "Entity classification (fund, company, etc.)"),
    ("counterparty_name", "string", "Optional counterparty / recipient entity name"),
    ("metric_code", "string", "Canonical metric identifier"),
    ("metric_name", "string", "The row's label as printed on the page (qualified with its heading when the label alone is generic)"),
    ("metric_group", "string", "Display name of the metric code, a grouping across documents; not the row's label"),
    ("category", "string", "Financial statement or domain category"),
    ("value_raw", "number", "Value as reported in document"),
    ("unit_scale", "string", "Reported scale (units, thousands, millions, billions)"),
    ("value_normalized", "number", "Value normalized to base units"),
    ("currency", "string", "ISO currency code"),
    ("period_start", "date", "Normalized period start date (YYYY-MM-DD)"),
    ("period_end", "date", "Normalized period end date (YYYY-MM-DD)"),
    ("period_granularity", "string", "Period granularity (quarter, year, month, etc.)"),
    ("period_label_raw", "string", "Original period label in document"),
    ("statement_section", "string", "Document section or tranche label"),
    ("math_verified", "boolean", "Whether a table total containing this value was checked and tied"),
    ("line_label", "string", "Row label or metric name as printed"),
    ("scope", "string", "Whose figure: consolidated, standalone, segment, subsidiary, fund, project, other_entity, external, unknown"),
    ("scope_name", "string", "The segment, subsidiary, fund, project or other organisation the figure is for"),
    ("unit", "string", "Unit of a quantity or count (tonnes, subscribers, bps) or the denominator of a price"),
    ("needs_review", "boolean", "Waiting for review (e.g. a conflicting value for the same fact)"),
    ("verification_level", "integer", "0 unverified, 1 verified (value, label on page, period, currency, scope), 2 also tied by a total or formula"),
    ("formula_check_status", "string", "Active inferred formula validation status"),
]

CSV_PROVENANCE_FIELDS = [
    ("source_filename", "string", "Source PDF filename"),
    ("source_file_hash", "string", "SHA-256 hash of source PDF"),
    ("source_page", "integer", "1-based page number in source PDF"),
    ("model_used", "string", "LLM identifier used for extraction"),
    ("fallback_used", "boolean", "Whether fallback reasoning or vision model ran"),
]


def build_frictionless_schema(include_provenance: bool = True) -> dict[str, Any]:
    fields = list(CSV_BASE_FIELDS)
    if include_provenance:
        fields.extend(CSV_PROVENANCE_FIELDS)
    return {
        "$schema": "https://specs.frictionlessdata.io/schemas/table-schema.json",
        "name": "vouch_mapped_financial_data",
        "title": "Vouch Mapped Financial Ledger Export",
        "fields": [
            {"name": name, "type": ftype, "description": desc}
            for name, ftype, desc in fields
        ],
        "primaryKey": ["observation_id"],
    }


def rows_to_csv_bytes(rows: list[dict[str, Any]], include_provenance: bool = True) -> bytes:
    field_defs = list(CSV_BASE_FIELDS)
    if include_provenance:
        field_defs.extend(CSV_PROVENANCE_FIELDS)
    fieldnames = [f[0] for f in field_defs]

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: r.get(k, "") for k in fieldnames})
    return buf.getvalue().encode("utf-8")


def rows_to_csv_zip_bytes(rows: list[dict[str, Any]], include_provenance: bool = True) -> bytes:
    csv_bytes = rows_to_csv_bytes(rows, include_provenance=include_provenance)
    schema_bytes = json.dumps(
        build_frictionless_schema(include_provenance=include_provenance),
        indent=2,
    ).encode("utf-8")

    out = io.BytesIO()
    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data.csv", csv_bytes)
        zf.writestr("schema.json", schema_bytes)
    return out.getvalue()
