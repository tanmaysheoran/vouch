"""Synthetic evaluation fixtures and their ground truth.

Expected values are parsed out of the same markdown literals that generate the PDFs, so the
two cannot drift. The three original fixtures come from
python-pipeline/tests/fixtures/generate_pdfs.py (unchanged, also used by the e2e test); the
additional fixtures below target cases the original set lacks. In mock mode most of the new
fixtures measure plumbing only, because the mock extractor only understands the original
table shapes.

Runs inside the python image (pdf_oxide available, PYTHONPATH=/app).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

UNIT_MULTIPLIERS = {
    "units": Decimal("1"),
    "thousands": Decimal("1000"),
    "millions": Decimal("1000000"),
    "billions": Decimal("1000000000"),
    "lakhs": Decimal("100000"),
    "crores": Decimal("10000000"),
}

# Accepted canonical codes per expected metric. The real LLM is free to choose codes, so
# matching uses these sets; exact-code agreement is reported separately.
METRIC_ALIASES: dict[str, set[str]] = {
    "revenue": {"revenue", "total_revenue", "revenues", "net_revenue", "net_sales", "sales"},
    "revenue_from_operations": {"revenue_from_operations", "revenue", "total_revenue", "revenue_from_operations_net"},
    "cost_of_revenue": {"cost_of_revenue", "cost_of_sales", "cost_of_goods_sold", "cogs"},
    "gross_profit": {"gross_profit"},
    "operating_expenses": {"operating_expenses", "total_operating_expenses", "opex"},
    "operating_income": {"operating_income", "operating_profit", "operating_income_loss", "income_from_operations"},
    "net_income": {"net_income", "net_profit", "net_income_loss", "profit_after_tax", "net_profit_after_tax", "profit_for_the_period"},
    "depreciation_amortization": {"depreciation_amortization", "depreciation_and_amortization", "d_and_a", "depreciation_amortisation"},
    "ebitda": {"ebitda"},
    "interest_expense": {"interest_expense", "finance_costs", "interest_expenses"},
    "tax_expense": {"tax_expense", "income_tax_expense", "provision_for_income_taxes", "income_taxes", "taxes"},
    "disbursement_amount": {"disbursement_amount", "disbursement", "disbursements", "disbursed_amount", "drawdown_amount"},
    "advisory_fee_offset": {"advisory_fee_offset", "advisory_fee_offsets", "fee_offset"},
    "total_expenses": {"total_expenses", "expenses", "total_operating_expenses"},
    "profit_before_tax": {"profit_before_tax", "income_before_tax", "pretax_income", "income_before_income_taxes", "earnings_before_tax"},
    "basic_eps": {"basic_eps", "eps_basic", "earnings_per_share_basic", "basic_earnings_per_share"},
    "other_income_expense_net": {"other_income_expense_net", "other_income_expense", "other_income_net", "other_expense_net", "other_income", "non_operating_income_expense"},
    "gross_margin": {"gross_margin", "gross_margin_pct", "gross_margin_percent", "gross_margin_percentage"},
    "diluted_eps": {"diluted_eps", "eps_diluted", "earnings_per_share_diluted", "diluted_earnings_per_share"},
    "total_assets": {"total_assets"},
    "total_liabilities": {"total_liabilities"},
    "total_equity": {"total_equity", "partners_capital", "total_partners_capital", "stockholders_equity", "total_stockholders_equity"},
    "operating_cash_flow": {"operating_cash_flow", "net_cash_from_operating_activities", "cash_flow_from_operations", "net_cash_provided_by_operating_activities"},
    "investing_cash_flow": {"investing_cash_flow", "net_cash_used_in_investing_activities", "cash_flow_from_investing", "net_cash_from_investing_activities"},
    "financing_cash_flow": {"financing_cash_flow", "net_cash_used_in_financing_activities", "cash_flow_from_financing", "net_cash_from_financing_activities"},
    "water_sales_revenue": {"water_sales_revenue", "water_sales", "water_revenue"},
    "wastewater_fees": {"wastewater_fees", "wastewater_fee_revenue", "wastewater_revenue"},
    "total_operating_revenues": {"total_operating_revenues", "total_operating_revenue", "operating_revenues", "total_revenue", "revenue"},
    "operations_and_maintenance": {"operations_and_maintenance", "operations_and_maintenance_expense", "o_and_m_expense", "operations_maintenance"},
}


@dataclass(frozen=True)
class Period:
    start: date
    end: date
    granularity: str


def Q(year: int, q: int) -> Period:
    import calendar

    start_month = (q - 1) * 3 + 1
    end_month = q * 3
    return Period(date(year, start_month, 1), date(year, end_month, calendar.monthrange(year, end_month)[1]), "quarter")


def CY(year: int) -> Period:
    return Period(date(year, 1, 1), date(year, 12, 31), "year")


def AT(d: date) -> Period:
    return Period(d, d, "point_in_time")


@dataclass
class RowSpec:
    metric: str
    unit_scale: str | None = None  # overrides the table scale (percentages, per-share)
    currency: str | None | bool = True  # True = table currency; None = no currency
    optional: bool = False  # totals the pipeline may or may not emit; never counted as FP or FN


@dataclass
class StatementTable:
    page: int  # 1-based page of the PDF
    index: int  # n-th pipe table on that page literal
    entity: str
    currency: str | None
    unit_scale: str
    columns: dict[str, Period]
    rows: dict[str, RowSpec]
    header: list[str] | None = None  # for continuation pages whose table has no header row


@dataclass
class ScheduleTable:
    page: int
    index: int
    entity: str
    currency: str
    unit_scale: str
    metric: str
    counterparty_col: str
    period_col: str
    value_col: str
    periods: dict[str, Period]


@dataclass
class ProseFact:
    page: int
    evidence: str  # must occur verbatim in the page literal
    entity: str
    metric: str
    value_raw: str
    unit_scale: str
    currency: str | None
    period: Period
    counterparty: str | None = None
    optional: bool = False
    note: str = ""
    display: str = ""  # the number as printed, e.g. "(2.5)"


@dataclass
class Fixture:
    filename: str
    pages: list[str]
    entity_aliases: dict[str, list[str]]
    specs: list[Any]
    units_lines: list[str] = field(default_factory=list)
    units_phrase: str = ""  # core of the units line, searched case-insensitively in prompt text
    phase: int = 1
    cases: list[str] = field(default_factory=list)
    restatement_group: str | None = None


# -----------------------------------------------------------------------------
# Markdown table parsing (shared by truth derivation and the Rust-side checks)
# -----------------------------------------------------------------------------

def pipe_tables(page_md: str) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    cur: list[list[str]] = []
    for line in page_md.splitlines():
        t = line.strip()
        if t.startswith("|"):
            cells = [c.strip() for c in t.strip("|").split("|")]
            if all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                continue
            cur.append(cells)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    return tables


def parse_amount(cell: str) -> Decimal:
    s = cell.strip().replace("\u2212", "-").replace("$", "").replace("₹", "").replace(",", "").replace("%", "").strip()
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()").strip()
    val = Decimal(s)
    return -val if neg else val


def number_tokens(cell: str) -> str:
    """Bare digits of a cell as it would appear in parsed text, e.g. '(1,250.5)' -> '1,250.5'."""
    return cell.replace("\u2212", "").replace("$", "").replace("₹", "").replace("%", "").strip().strip("()").strip()


def _row(fixture: Fixture, entity: str, metric: str, period: Period, currency: str | None,
         unit_scale: str, raw: Decimal, page: int, label: str, counterparty: str | None = None,
         optional: bool = False, display: str = "", note: str = "") -> dict[str, Any]:
    return {
        "doc": fixture.filename,
        "entity": entity,
        "entity_aliases": fixture.entity_aliases.get(entity, [entity]),
        "counterparty": counterparty,
        "counterparty_aliases": fixture.entity_aliases.get(counterparty, [counterparty]) if counterparty else [],
        "metric_code": metric,
        "metric_aliases": sorted(METRIC_ALIASES.get(metric, {metric})),
        "period_start": period.start.isoformat(),
        "period_end": period.end.isoformat(),
        "granularity": period.granularity,
        "currency": currency,
        "unit_scale": unit_scale,
        "value_raw": str(raw),
        "value_normalized": str(raw * UNIT_MULTIPLIERS[unit_scale]),
        "page": page,
        "label": label,
        "raw_display": display,
        "optional": optional,
        "note": note,
        "restatement_group": fixture.restatement_group,
    }


def expected_rows(fixture: Fixture) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for spec in fixture.specs:
        if isinstance(spec, ProseFact):
            page_md = fixture.pages[spec.page - 1]
            if spec.evidence not in page_md:
                raise AssertionError(f"{fixture.filename}: evidence {spec.evidence!r} not on page {spec.page}")
            out.append(_row(fixture, spec.entity, spec.metric, spec.period, spec.currency, spec.unit_scale,
                            Decimal(spec.value_raw), spec.page, spec.evidence, spec.counterparty,
                            spec.optional, spec.display or spec.value_raw, spec.note))
            continue
        tables = pipe_tables(fixture.pages[spec.page - 1])
        table = tables[spec.index]
        if isinstance(spec, StatementTable):
            if spec.header is not None:
                header, body = spec.header, table
            else:
                header, body = table[0], table[1:]
            seen_labels = set()
            for cells in body:
                label = cells[0]
                if label not in spec.rows:
                    raise AssertionError(f"{fixture.filename}: row {label!r} has no RowSpec")
                seen_labels.add(label)
                rs = spec.rows[label]
                for col, cell in zip(header[1:], cells[1:]):
                    if col not in spec.columns or not re.search(r"\d", cell):
                        continue
                    currency = spec.currency if rs.currency is True else rs.currency
                    out.append(_row(fixture, spec.entity, rs.metric, spec.columns[col], currency,
                                    rs.unit_scale or spec.unit_scale, parse_amount(cell), spec.page,
                                    f"{label} / {col}", optional=rs.optional, display=cell))
            missing = set(spec.rows) - seen_labels
            if missing:
                raise AssertionError(f"{fixture.filename}: RowSpec without table row: {missing}")
        elif isinstance(spec, ScheduleTable):
            header, body = table[0], table[1:]
            ci, pi, vi = (header.index(spec.counterparty_col), header.index(spec.period_col),
                          header.index(spec.value_col))
            for cells in body:
                is_total = cells[ci].lower().startswith("total")
                out.append(_row(fixture, spec.entity, spec.metric, spec.periods[cells[pi]], spec.currency,
                                spec.unit_scale, parse_amount(cells[vi]), spec.page, " / ".join(cells[:3]),
                                counterparty=None if is_total else cells[ci], optional=is_total,
                                display=cells[vi], note="schedule total" if is_total else ""))
    return out


# -----------------------------------------------------------------------------
# Original fixtures (literals live in the test generator)
# -----------------------------------------------------------------------------

def _original_fixtures() -> list[Fixture]:
    from tests.fixtures.generate_pdfs import PDF1_PAGES, PDF2_PAGES, PDF3_PAGES

    apex = "Apex Infra Fund II"
    aliases = {
        apex: [apex, "Apex Infrastructure Fd. 2", "Apex Infrastructure Fund II", "Apex Infra Fund 2"],
        "SolarGrid Holdings": ["SolarGrid Holdings"],
        "MetroRail Partners": ["MetroRail Partners"],
    }
    is_rows = {
        "Revenue": RowSpec("revenue"),
        "Cost of Revenue": RowSpec("cost_of_revenue"),
        "Gross Profit": RowSpec("gross_profit"),
        "Operating Expenses": RowSpec("operating_expenses"),
        "Operating Income": RowSpec("operating_income"),
        "Net Income": RowSpec("net_income"),
    }
    sched = dict(entity=apex, currency="USD", unit_scale="millions", metric="disbursement_amount",
                 counterparty_col="Recipient", period_col="Period", value_col="Amount")
    periods = {"Q1 2025": Q(2025, 1), "Q2 2025": Q(2025, 2), "Q3 2025": Q(2025, 3), "H1 2025": Period(date(2025, 1, 1), date(2025, 6, 30), "half_year")}
    return [
        Fixture(
            filename="apex_q1_q2_2025.pdf",
            pages=PDF1_PAGES,
            entity_aliases=aliases,
            units_phrase="in $ millions",
            units_lines=["(in $ millions)"],
            cases=["original", "footnote on distant page", "schedule continued with repeated header"],
            specs=[
                StatementTable(1, 0, apex, "USD", "millions", {"Q1 2025": Q(2025, 1), "Q2 2025": Q(2025, 2)}, is_rows),
                ScheduleTable(1, 1, periods=periods, **sched),
                ScheduleTable(2, 0, periods=periods, **sched),
                ProseFact(3, "advisory fee offset (2.5)", apex, "advisory_fee_offset", "-2.5", "millions", "USD", Q(2025, 1),
                          display="(2.5)"),
            ],
        ),
        Fixture(
            filename="apex_q3_2025.pdf",
            pages=PDF2_PAGES,
            entity_aliases=aliases,
            units_phrase="in $ millions",
            units_lines=["(in $ millions)"],
            cases=["original", "entity alias"],
            specs=[
                StatementTable(1, 0, apex, "USD", "millions", {"Q3 2025": Q(2025, 3)}, is_rows),
                ScheduleTable(2, 0, periods=periods, **sched),
            ],
        ),
        Fixture(
            filename="apex_q4_2025_expanded.pdf",
            pages=PDF3_PAGES,
            entity_aliases=aliases,
            units_phrase="in $ millions",
            units_lines=["(in $ millions)"],
            cases=["original", "new metrics"],
            specs=[
                StatementTable(1, 0, apex, "USD", "millions", {"Q4 2025": Q(2025, 4)}, {
                    **is_rows,
                    "Depreciation & Amortization": RowSpec("depreciation_amortization"),
                    "EBITDA": RowSpec("ebitda"),
                    "Interest Expense": RowSpec("interest_expense"),
                    "Tax Expense": RowSpec("tax_expense"),
                }),
            ],
        ),
    ]


# -----------------------------------------------------------------------------
# Additional fixtures
# -----------------------------------------------------------------------------

NORTHWIND_PAGES = [
    """# Northwind Logistics Inc. - Annual Report 2025

All figures are for the fiscal years ended December 31, 2025 and 2024.

## Consolidated Statement of Operations

(in thousands)

| Line Item | FY2025 | FY2024 |
| --- | --- | --- |
| Revenue | 482,150 | 455,300 |
| Cost of Revenue | 301,420 | 290,110 |
| Gross Profit | 180,730 | 165,190 |
| Operating Expenses | 95,400 | 91,250 |
| Operating Income | 85,330 | 73,940 |
| Net Income | 61,870 | 52,410 |
""",
]

BHARAT_PAGES = [
    """# Bharat Steel Limited - Unaudited Financial Results for the Quarter Ended December 31, 2025

The Company follows the Indian financial year from April 1 to March 31.

## Statement of Standalone Financial Results

(₹ in crores, except per share data)

| Particulars | Q3 FY26 | Q3 FY25 | FY 2024-25 |
| --- | --- | --- | --- |
| Revenue from Operations | 12,480.55 | 11,902.10 | 46,215.80 |
| Total Expenses | 10,915.20 | 10,640.75 | 41,380.45 |
| Profit Before Tax | 1,565.35 | 1,261.35 | 4,835.35 |
| Tax Expense | 398.10 | 321.60 | 1,230.90 |
| Net Profit | 1,167.25 | 939.75 | 3,604.45 |
| Basic EPS (Rs. per share) | 23.45 | 18.90 | 72.10 |
""",
]

CRESTLINE_PAGES = [
    """# Crestline Software Corp. - Q2 2025 Earnings Summary

## Condensed Statement of Operations (in millions, except per-share data and percentages)

| Metric | Q2 2025 | Q2 2024 |
| --- | --- | --- |
| Revenue | 812.4 | 745.9 |
| Operating Income (Loss) | (42.7) | 18.3 |
| Net Income (Loss) | (51.2) | 15.0 |
| Gross Margin | 68.4% | 66.1% |
| Diluted EPS | (0.38) | 0.11 |

Other income (expense), net was \u22126.1 million in Q2 2025, compared with 2.4 million in Q2 2024.
""",
]

HARBOR_PAGES = [
    """# Harbor Freight Partners LP - Annual Financial Statements 2025

(in USD thousands)

## Balance Sheet as of December 31, 2025

| Item | Dec 31, 2025 |
| --- | --- |
| Total Assets | 1,284,600 |
| Total Liabilities | 702,350 |
| Total Equity | 582,250 |

## Cash Flow Summary for the Year Ended December 31, 2025

| Item | FY2025 |
| --- | --- |
| Operating Cash Flow | 143,900 |
| Investing Cash Flow | (88,200) |
| Financing Cash Flow | (31,450) |
""",
]

MERIDIAN_PAGES = [
    """# Meridian Water Utility - Statement of Revenues and Expenses

The utility reports on a calendar fiscal year.

## Statement of Revenues and Expenses (in $ millions, fiscal years ended December 31)

| Line Item | FY2025 | FY2024 |
| --- | --- | --- |
| Water Sales Revenue | 210.4 | 198.6 |
| Wastewater Fees | 95.3 | 90.1 |
| Total Operating Revenues | 305.7 | 288.7 |
| Operations and Maintenance | 142.8 | 135.2 |
""",
    """| Depreciation & Amortization | 48.6 | 45.9 |
| Interest Expense | 22.1 | 23.4 |
| Total Expenses | 213.5 | 204.5 |
| Net Income | 92.2 | 84.2 |
""",
]

SUMMIT_ORIGINAL_PAGES = [
    """# Summit Retail Group - Annual Report 2024

## Consolidated Income Statement (in $ millions)

| Metric | FY2024 |
| --- | --- |
| Revenue | 1,250.0 |
| Net Income | 96.5 |
""",
]

SUMMIT_RESTATED_PAGES = [
    """# Summit Retail Group - Restated Annual Report 2024 (Amendment No. 1)

The figures below restate the previously reported results for fiscal year 2024.

## Consolidated Income Statement - As Restated (in $ millions)

| Metric | FY2024 |
| --- | --- |
| Revenue | 1,212.0 |
| Net Income | 81.3 |
""",
]


def _new_fixtures() -> list[Fixture]:
    usd = "USD"
    two_years = {"FY2025": CY(2025), "FY2024": CY(2024)}
    summit = {"Summit Retail Group": ["Summit Retail Group", "Summit Retail Group Inc."]}
    return [
        Fixture(
            filename="northwind_fy2025_thousands.pdf",
            pages=NORTHWIND_PAGES,
            entity_aliases={"Northwind Logistics Inc.": ["Northwind Logistics Inc.", "Northwind Logistics"]},
            units_phrase="in thousands",
            units_lines=["(in thousands)"],
            cases=["units as caption line (thousands)", "units line without digits",
                   "no currency stated: expected null, a USD answer is a default"],
            specs=[StatementTable(1, 0, "Northwind Logistics Inc.", None, "thousands", two_years, {
                "Revenue": RowSpec("revenue"),
                "Cost of Revenue": RowSpec("cost_of_revenue"),
                "Gross Profit": RowSpec("gross_profit"),
                "Operating Expenses": RowSpec("operating_expenses"),
                "Operating Income": RowSpec("operating_income"),
                "Net Income": RowSpec("net_income"),
            })],
        ),
        Fixture(
            filename="bharat_steel_q3_fy26_crores.pdf",
            pages=BHARAT_PAGES,
            entity_aliases={"Bharat Steel Limited": ["Bharat Steel Limited", "Bharat Steel Ltd", "Bharat Steel"]},
            units_phrase="in crores",
            units_lines=["(₹ in crores, except per share data)"],
            cases=["crores caption", "INR", "April-March fiscal year", "Q3 FY26 label", "per-share not scaled"],
            specs=[StatementTable(1, 0, "Bharat Steel Limited", "INR", "crores", {
                "Q3 FY26": Period(date(2025, 10, 1), date(2025, 12, 31), "quarter"),
                "Q3 FY25": Period(date(2024, 10, 1), date(2024, 12, 31), "quarter"),
                "FY 2024-25": Period(date(2024, 4, 1), date(2025, 3, 31), "year"),
            }, {
                "Revenue from Operations": RowSpec("revenue_from_operations"),
                "Total Expenses": RowSpec("total_expenses"),
                "Profit Before Tax": RowSpec("profit_before_tax"),
                "Tax Expense": RowSpec("tax_expense"),
                "Net Profit": RowSpec("net_income"),
                "Basic EPS (Rs. per share)": RowSpec("basic_eps", unit_scale="units"),
            })],
        ),
        Fixture(
            filename="crestline_q2_2025_negatives.pdf",
            pages=CRESTLINE_PAGES,
            entity_aliases={"Crestline Software Corp.": ["Crestline Software Corp.", "Crestline Software Corporation", "Crestline Software"]},
            units_phrase="in millions",
            units_lines=["(in millions, except per-share data and percentages)"],
            cases=["parenthetical negatives", "unicode minus in prose", "percentages not scaled", "per-share not scaled",
                   "no currency stated: expected null, a USD answer is a default"],
            specs=[
                StatementTable(1, 0, "Crestline Software Corp.", None, "millions", {"Q2 2025": Q(2025, 2), "Q2 2024": Q(2024, 2)}, {
                    "Revenue": RowSpec("revenue"),
                    "Operating Income (Loss)": RowSpec("operating_income"),
                    "Net Income (Loss)": RowSpec("net_income"),
                    "Gross Margin": RowSpec("gross_margin", unit_scale="units", currency=None),
                    "Diluted EPS": RowSpec("diluted_eps", unit_scale="units"),
                }),
                ProseFact(1, "net was \u22126.1 million in Q2 2025", "Crestline Software Corp.", "other_income_expense_net",
                          "-6.1", "millions", None, Q(2025, 2), note="unicode minus sign", display="\u22126.1"),
                ProseFact(1, "compared with 2.4 million in Q2 2024", "Crestline Software Corp.", "other_income_expense_net",
                          "2.4", "millions", None, Q(2024, 2), display="2.4"),
            ],
        ),
        Fixture(
            filename="harbor_fy2025_two_tables.pdf",
            pages=HARBOR_PAGES,
            entity_aliases={"Harbor Freight Partners LP": ["Harbor Freight Partners LP", "Harbor Freight Partners", "Harbor Freight Partners L.P."]},
            units_phrase="in usd thousands",
            units_lines=["(in USD thousands)"],
            cases=["two tables share one units line", "balance sheet point in time"],
            specs=[
                StatementTable(1, 0, "Harbor Freight Partners LP", usd, "thousands", {"Dec 31, 2025": AT(date(2025, 12, 31))}, {
                    "Total Assets": RowSpec("total_assets"),
                    "Total Liabilities": RowSpec("total_liabilities"),
                    "Total Equity": RowSpec("total_equity"),
                }),
                StatementTable(1, 1, "Harbor Freight Partners LP", usd, "thousands", {"FY2025": CY(2025)}, {
                    "Operating Cash Flow": RowSpec("operating_cash_flow"),
                    "Investing Cash Flow": RowSpec("investing_cash_flow"),
                    "Financing Cash Flow": RowSpec("financing_cash_flow"),
                }),
            ],
        ),
        Fixture(
            filename="meridian_fy2025_continued.pdf",
            pages=MERIDIAN_PAGES,
            entity_aliases={"Meridian Water Utility": ["Meridian Water Utility", "Meridian Water"]},
            units_phrase="in $ millions",
            units_lines=["(in $ millions, fiscal years ended December 31)"],
            cases=["table continued across page break without repeated header"],
            specs=[
                StatementTable(1, 0, "Meridian Water Utility", usd, "millions", two_years, {
                    "Water Sales Revenue": RowSpec("water_sales_revenue"),
                    "Wastewater Fees": RowSpec("wastewater_fees"),
                    "Total Operating Revenues": RowSpec("total_operating_revenues"),
                    "Operations and Maintenance": RowSpec("operations_and_maintenance"),
                }),
                StatementTable(2, 0, "Meridian Water Utility", usd, "millions", two_years, {
                    "Depreciation & Amortization": RowSpec("depreciation_amortization"),
                    "Interest Expense": RowSpec("interest_expense"),
                    "Total Expenses": RowSpec("total_expenses"),
                    "Net Income": RowSpec("net_income"),
                }, header=["Line Item", "FY2025", "FY2024"]),
            ],
        ),
        Fixture(
            filename="summit_fy2024_original.pdf",
            pages=SUMMIT_ORIGINAL_PAGES,
            entity_aliases=summit,
            units_phrase="in $ millions",
            units_lines=["(in $ millions)"],
            cases=["restatement pair: original"],
            restatement_group="summit_fy2024",
            specs=[StatementTable(1, 0, "Summit Retail Group", usd, "millions", {"FY2024": CY(2024)}, {
                "Revenue": RowSpec("revenue"), "Net Income": RowSpec("net_income")})],
        ),
        Fixture(
            filename="summit_fy2024_restated.pdf",
            pages=SUMMIT_RESTATED_PAGES,
            entity_aliases=summit,
            units_phrase="in $ millions",
            units_lines=["(in $ millions)"],
            cases=["restatement pair: restated, ingested after the original"],
            restatement_group="summit_fy2024",
            phase=2,
            specs=[StatementTable(1, 0, "Summit Retail Group", usd, "millions", {"FY2024": CY(2024)}, {
                "Revenue": RowSpec("revenue"), "Net Income": RowSpec("net_income")})],
        ),
    ]


def all_fixtures() -> dict[str, Fixture]:
    return {f.filename: f for f in _original_fixtures() + _new_fixtures()}


def generate_fixture_pdf(fixture: Fixture, out_dir: Path) -> Path:
    from tests.fixtures.generate_pdfs import _save_multipage_markdown_pdf

    return _save_multipage_markdown_pdf(fixture.pages, Path(out_dir) / fixture.filename)
