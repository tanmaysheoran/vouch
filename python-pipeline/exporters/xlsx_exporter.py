from __future__ import annotations

import io
import re
from collections import defaultdict
from decimal import Decimal
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from exporters.csv_exporter import CSV_BASE_FIELDS, CSV_PROVENANCE_FIELDS


def _style_header(ws) -> None:
    fill = PatternFill(start_color="1F3A5F", end_color="1F3A5F", fill_type="solid")
    font = Font(bold=True, color="FFFFFF")
    for cell in ws[1]:
        cell.fill = fill
        cell.font = font
    ws.freeze_panes = "A2"


def rows_to_xlsx_bytes(
    rows: list[dict[str, Any]],
    metric_definitions: list[dict[str, Any]],
    active_formulas: list[dict[str, Any]],
) -> bytes:
    wb = Workbook()

    # Tab 1: Schema_Dictionary
    ws_schema = wb.active
    ws_schema.title = "Schema_Dictionary"
    ws_schema.append(["Section", "Name / Code", "Type / Category", "Details / Expression"])
    for name, ftype, desc in CSV_BASE_FIELDS + CSV_PROVENANCE_FIELDS:
        ws_schema.append(["Column", name, ftype, desc])
    for m in metric_definitions:
        ws_schema.append([
            "Discovered_Metric",
            m["canonical_code"],
            f"{m['category']} ({m['value_type']})",
            m.get("display_name", ""),
        ])
    for f in active_formulas:
        ws_schema.append([
            "Validation_Formula",
            f["target_metric_code"],
            f"{f['status']} (v{f['version']}, pass_rate={f['backtest_pass_rate']:.2%})",
            f"{f['expression']} — {f.get('rationale', '')}",
        ])
    _style_header(ws_schema)

    # Tab 2: Mapped_Data
    ws_data = wb.create_sheet("Mapped_Data")
    data_cols = [f[0] for f in CSV_BASE_FIELDS]
    ws_data.append(data_cols)
    for r in rows:
        ws_data.append([_xlsx_safe(r.get(c)) for c in data_cols])
    _style_header(ws_data)

    # Tab 3: Period_Rollup_Summary
    ws_rollup = wb.create_sheet("Period_Rollup_Summary")
    ws_rollup.append([
        "entity_name",
        "metric_code",
        "currency",
        "period_granularity",
        "period_start",
        "period_end",
        "observation_count",
        "total_value_normalized",
    ])
    rollup: dict[tuple[Any, ...], list[Decimal]] = defaultdict(list)
    for r in rows:
        key = (
            str(r.get("entity_name") or ""),
            str(r.get("metric_code") or ""),
            str(r.get("currency") or ""),
            str(r.get("period_granularity") or ""),
            str(r.get("period_start") or ""),
            str(r.get("period_end") or ""),
        )
        val = r.get("value_normalized")
        if val is not None:
            rollup[key].append(Decimal(str(val)))

    for key, vals in sorted(rollup.items()):
        ws_rollup.append([
            *key,
            len(vals),
            float(sum(vals, Decimal("0"))),
        ])
    _style_header(ws_rollup)

    # Tab 4: Audit_Provenance
    ws_audit = wb.create_sheet("Audit_Provenance")
    audit_cols = [
        "observation_id",
        "entity_name",
        "metric_code",
        "period_label_raw",
        "source_filename",
        "source_file_hash",
        "source_page",
        "model_used",
        "fallback_used",
        "math_verified",
        "formula_check_status",
    ]
    ws_audit.append(audit_cols)
    for r in rows:
        ws_audit.append([_xlsx_safe(r.get(c)) for c in audit_cols])
    _style_header(ws_audit)

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


_ILLEGAL_XML_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _xlsx_safe(val: Any) -> Any:
    if isinstance(val, Decimal):
        return float(val)
    if isinstance(val, str):
        return _ILLEGAL_XML_RE.sub("", val)
    return val
