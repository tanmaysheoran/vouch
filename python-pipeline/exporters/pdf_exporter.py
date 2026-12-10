from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal
from typing import Any

from pdf_oxide import Align, Column, DocumentBuilder

_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


def _wrap_cell(val: Any, max_chars: int) -> str:
    cleaned = _CONTROL_RE.sub(" ", str(val or "")).strip()
    if not cleaned:
        return ""
    tokens: list[str] = []
    for tok in cleaned.split():
        if len(tok) <= max_chars:
            tokens.append(tok)
        else:
            for i in range(0, len(tok), max_chars):
                tokens.append(tok[i : i + max_chars])
    return " ".join(tokens)


def rows_to_pdf_bytes(
    rows: list[dict[str, Any]],
    active_formulas: list[dict[str, Any]],
) -> bytes:
    rollup: dict[tuple[str, str, str, str], Decimal] = defaultdict(lambda: Decimal("0"))
    sources: dict[tuple[str, int], str] = {}
    verified_count = 0

    for r in rows:
        if r.get("math_verified"):
            verified_count += 1
        key = (
            _wrap_cell(r.get("entity_name"), 28),
            _wrap_cell(r.get("metric_code"), 30),
            _wrap_cell(r.get("period_label_raw") or f"{r.get('period_start')}..{r.get('period_end')}", 20),
            _wrap_cell(r.get("currency"), 8) or "-",
        )
        if r.get("value_normalized") is not None:
            rollup[key] += Decimal(str(r["value_normalized"]))
        fname = _wrap_cell(r.get("source_filename") or "unknown.pdf", 42)
        page = int(r.get("source_page") or 1)
        sources[(fname, page)] = _wrap_cell(r.get("model_used"), 45)

    builder = DocumentBuilder()
    page = builder.page(792.0, 612.0)

    page.heading(1, "Vouch Financial Intelligence Executive Report")
    page.font("Helvetica", 9.0)
    page.paragraph(
        f"Total Mapped Observations: {len(rows)}   |   "
        f"Math Verified: {verified_count}/{len(rows)}   |   "
        f"Active Validation Formulas: {len(active_formulas)}"
    )
    page.space(10.0)

    # Section 1: Period Rollup Summary
    page.heading(2, "Period Rollup Summary")
    page.space(6.0)
    page.font("Helvetica", 8.0)
    rollup_cols = [
        Column("Entity", width=180.0, align=Align.LEFT),
        Column("Metric", width=190.0, align=Align.LEFT),
        Column("Period", width=110.0, align=Align.LEFT),
        Column("Ccy", width=45.0, align=Align.CENTER),
        Column("Normalized Value", width=120.0, align=Align.RIGHT),
    ]
    st_rollup = page.streaming_table(rollup_cols, repeat_header=True, mode="fixed")
    if rollup:
        for (ent, m, per, cur), val in sorted(rollup.items())[:200]:
            st_rollup.push_row([ent, m, per, cur, f"{val:,.2f}"])
    else:
        st_rollup.push_row(
            ["No mapped observations match the selected filters.", "-", "-", "-", "-"]
        )
    page = st_rollup.finish()

    # Section 2: AI-Inferred & Active Validation Formulas
    page.space(14.0)
    if page.remaining_space() < 110.0:
        page = page.new_page_same_size()
    page.heading(2, "AI-Inferred & Active Validation Formulas")
    page.space(6.0)
    page.font("Helvetica", 8.0)
    formula_cols = [
        Column("Name", width=145.0, align=Align.LEFT),
        Column("Target Metric", width=120.0, align=Align.LEFT),
        Column("Expression", width=215.0, align=Align.LEFT),
        Column("Status", width=70.0, align=Align.CENTER),
        Column("Back-Test", width=95.0, align=Align.RIGHT),
    ]
    st_formulas = page.streaming_table(formula_cols, repeat_header=True, mode="fixed")
    if active_formulas:
        for f in active_formulas:
            acc = (
                f"{f['backtest_pass_rate']:.1%} "
                f"({f['backtest_pass_count']}/{f['backtest_sample_count']})"
            )
            st_formulas.push_row(
                [
                    _wrap_cell(f["name"], 24),
                    _wrap_cell(f["target_metric_code"], 20),
                    _wrap_cell(f["expression"], 34),
                    _wrap_cell(f["status"], 12),
                    acc,
                ]
            )
    else:
        st_formulas.push_row(["No active formulas registered yet.", "-", "-", "-", "-"])
    page = st_formulas.finish()

    # Section 3: Source Audit Lineage
    page.space(14.0)
    if page.remaining_space() < 110.0:
        page = page.new_page_same_size()
    page.heading(2, "Source Audit Lineage")
    page.space(6.0)
    page.font("Helvetica", 8.0)
    audit_cols = [
        Column("Source Document", width=285.0, align=Align.LEFT),
        Column("Page", width=55.0, align=Align.CENTER),
        Column("Extraction Model", width=305.0, align=Align.LEFT),
    ]
    st_audit = page.streaming_table(audit_cols, repeat_header=True, mode="fixed")
    if sources:
        for (fname, pg), mod in sorted(sources.items())[:80]:
            st_audit.push_row([fname, str(pg), mod or "-"])
    else:
        st_audit.push_row(["No source citations.", "-", "-"])
    page = st_audit.finish()

    return bytes(page.done().build())
