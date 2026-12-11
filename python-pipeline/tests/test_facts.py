from __future__ import annotations

import uuid
from datetime import date
from decimal import Decimal

import pytest

from extractor.facts import (
    build_facts,
    check_facts,
    check_table_totals,
    coverage_issue,
    fact_key,
    parse_cell,
    parse_quote,
    verification_summary,
)
from extractor.retrieval import ContextNode
from extractor.schemas import (
    ExtractedLineItemTable,
    ExtractedObservation,
    ExtractionBundleResult,
    TableColumn,
    TableRow,
)

FY24 = dict(period_start=date(2023, 7, 1), period_end=date(2024, 6, 30), period_granularity="year")
AT_JUNE24 = dict(period_label="June 30, 2024", period_start=date(2024, 6, 30), period_end=date(2024, 6, 30),
                 period_granularity="point_in_time")


def test_layout_binds_repeated_quarter_leaves_to_their_printed_fiscal_parent() -> None:
    raw = (
        "```text\n"
        "                           FY 26–27       FY 25–26\n"
        "                            Q2             Q2\n"
        "Starting                    1 Jul 2026     1 Jul 2025\n"
        "                            30 Sep 2026    30 Sep 2025\n"
        "Operating income            456            321\n"
        "```"
    )
    nodes = [ContextNode(uuid.uuid4(), 1, "table", None, raw, "", None)]
    table = ExtractedLineItemTable(
        entity_name="Example", scope="consolidated", table_title="Comparative results",
        statement_type="income_statement", currency="USD", unit_scale="millions", source_page=1,
        columns=[
            TableColumn(key="current", header="Q2", period_label="Q2 FY 25–26",
                        period_start=date(2026, 7, 1), period_end=date(2026, 9, 30), period_granularity="quarter"),
            TableColumn(key="prior", header="FY 25–26 Q2",
                        period_start=date(2025, 7, 1), period_end=date(2025, 9, 30), period_granularity="quarter"),
        ],
        rows=[TableRow(label="Operating income", value_type="amount", cells={"current": "456", "prior": "321"})],
    )
    facts = build_facts(ExtractionBundleResult(tables=[table])).facts
    check_facts(facts, nodes, [1])
    assert [(f.column_key, f.checks["period_header"]) for f in facts] == [("current", "failed"), ("prior", "passed")]

    table.columns[0].period_label = "Q2 FY 26–27"
    facts = build_facts(ExtractionBundleResult(tables=[table])).facts
    check_facts(facts, nodes, [1])
    assert [f.checks["period_header"] for f in facts] == ["passed", "passed"]

    table.columns[0].period_start = date(2026, 7, 2)
    facts = build_facts(ExtractionBundleResult(tables=[table])).facts
    check_facts(facts, nodes, [1])
    assert [f.checks["period_header"] for f in facts] == ["failed", "passed"]
    table.columns[0].period_start = date(2026, 7, 1)

    # The prior FY includes 2026, but its printed quarter ends in 2025.
    table.columns[1].period_start = date(2026, 7, 1)
    table.columns[1].period_end = date(2026, 9, 30)
    facts = build_facts(ExtractionBundleResult(tables=[table])).facts
    check_facts(facts, nodes, [1])
    assert [f.checks["period_header"] for f in facts] == ["passed", "failed"]

    nodes[0].raw_content = "\n".join(line for line in raw.splitlines() if " Jul " not in line and " Sep " not in line)
    facts = build_facts(ExtractionBundleResult(tables=[table])).facts
    check_facts(facts, nodes, [1])
    assert [f.checks["period_header"] for f in facts] == ["not_stated", "not_stated"]

    # Identical printed amounts cannot identify which leaf was used.
    table.rows[0].cells["prior"] = "456"
    nodes[0].raw_content = raw.replace("321", "456")
    facts = build_facts(ExtractionBundleResult(tables=[table])).facts
    check_facts(facts, nodes, [1])
    assert facts[0].checks["period_header"] == "not_stated"

    # A value can still be visible in another converter block when the
    # label/value cell cannot be uniquely located in the printed hierarchy.
    table.columns[0].header = "FY 26–27 Q2"
    table.rows[0].label = "Operating total"
    nodes.append(ContextNode(uuid.uuid4(), 1, "prose_snippet", None, "Operating total 456", "", None))
    facts = build_facts(ExtractionBundleResult(tables=[table])).facts
    check_facts(facts, nodes, [1])
    assert facts[0].checks["period_header"] == "not_stated"


@pytest.mark.parametrize(("translation", "shared", "expected_scale"), [
    ("U.S. Dollars in thousands", "", "thousands"),
    ("U.S. Dollars", "Both currencies are shown in millions\n", "millions"),
    ("U.S. Dollars", "", None),
])
def test_layout_checks_only_the_scale_of_its_own_currency_column(translation, shared, expected_scale) -> None:
    raw = (
        "```text\n"
        "(₹ in millions)\n"
        f"{shared}"
        "                 2024                  2024\n"
        "                                   Translation into\n"
        f"                                    {translation}\n"
        "Finance expenses (254)                  (3)\n"
        "```"
    ).replace("expenses (254)", "expenses   (254)")
    nodes = [ContextNode(uuid.uuid4(), 1, "table", None, raw, "", None)]
    table = ExtractedLineItemTable(
        entity_name="Example", scope="consolidated", table_title="Comparative results",
        statement_type="income_statement", currency="INR", unit_scale="units", source_page=1,
        columns=[TableColumn(key=k, header="2024", **FY24) for k in ("base", "translated")],
        rows=[TableRow(label="Finance expenses", value_type="amount", cells={"base": "(254)", "translated": "(3)"})],
    )
    facts = build_facts(ExtractionBundleResult(tables=[table])).facts
    check_facts(facts, nodes, [1])
    assert [(f.column_key, f.currency) for f in facts] == [("base", "INR"), ("translated", "USD")]
    assert facts[0].unit_scale == "millions"
    if expected_scale:
        assert facts[1].unit_scale == expected_scale
        assert facts[1].value_normalized == Decimal("-3000" if expected_scale == "thousands" else "-3000000")
        assert facts[1].checks["scale"] == "stated_on_page"
    else:
        assert facts[1].value_normalized == Decimal("-3")
        assert facts[1].checks["scale"] == "not_stated_for_column"
        assert not verification_summary(facts[1].checks)


@pytest.mark.parametrize("translation", [False, True])
def test_page_currency_does_not_verify_an_unbound_cell_on_a_mixed_currency_page(translation: bool) -> None:
    raw = (
        "```text\n"
        "(₹ in millions)\n"
        "                   2024                     2024\n"
        "                                     Translation into\n"
        "                                      U.S. Dollars\n"
        "Revenue            1,250                       15\n"
        "```"
    ) if translation else "Revenue 1,250 (₹ in millions)"
    nodes = [
        ContextNode(uuid.uuid4(), 1, "table", None, raw, "", None),
        ContextNode(uuid.uuid4(), 1, "prose_snippet", None, "Other income 7", "", None),
    ]
    table = ExtractedLineItemTable(
        entity_name="Example", scope="consolidated", table_title="Results",
        statement_type="income_statement", currency="USD" if translation else "INR",
        unit_scale="millions", source_page=1, columns=[TableColumn(key="year", header="2024", **FY24)],
        rows=[TableRow(label="Other income", value_type="amount", cells={"year": "7"})],
    )
    fact = build_facts(ExtractionBundleResult(tables=[table])).facts[0]
    check_facts([fact], nodes, [1])
    assert fact.checks["on_page"] == "passed"
    if translation:
        assert fact.currency is None
        assert fact.checks["currency"] == "ambiguous_column"
        assert not verification_summary(fact.checks)
    else:
        assert fact.currency == "INR"
        assert fact.checks["currency"] == "stated_on_page"


def test_mixed_page_cannot_override_currency_printed_in_an_observation_quote() -> None:
    nodes = [
        ContextNode(uuid.uuid4(), 5, "table", None, "(₹ in millions) | Convenience translation in USD", "", None),
        ContextNode(uuid.uuid4(), 5, "prose_snippet", None, "Other income was INR 7 million.", "", None),
    ]
    obs = _obs(metric_name="Other income", currency="USD", value_raw=Decimal("7"), raw_display="INR 7 million")
    fact = build_facts(ExtractionBundleResult(observations=[obs])).facts[0]
    check_facts([fact], nodes, [5])
    assert fact.currency == "INR"
    assert fact.checks["currency"] == "stated_on_page"


def test_fused_running_footer_cannot_supply_the_same_number_as_a_real_row() -> None:
    raw = "Operating costs 254 Annual Report 2025"
    nodes = [
        ContextNode(uuid.uuid4(), 1, "prose_snippet", None, raw, "", None),
        ContextNode(uuid.uuid4(), 1, "table", None, "Cash and equivalents    254", "", None),
    ]
    table = ExtractedLineItemTable(
        entity_name="Example", scope="consolidated", table_title="Results",
        statement_type="income_statement", currency="USD", unit_scale="units", source_page=1,
        columns=[TableColumn(key="year", header="2024", **FY24)],
        rows=[TableRow(label=label, value_type="amount", cells={"year": "254"})
              for label in ("Operating costs", "Cash and equivalents")],
    )
    facts = build_facts(ExtractionBundleResult(tables=[table])).facts
    physical = "Cash and equivalents    254\nOperating costs\n\n254   Annual Report 2025"
    check_facts(facts, nodes, [1], pdf_text={1: physical})
    assert facts[0].checks["on_page"] == "number_only"
    assert facts[0].checks["folio"] == "uncorroborated_label_after_footer_quarantine"
    assert facts[1].checks["on_page"] == "passed"
    assert nodes[0].raw_content == raw


@pytest.mark.parametrize(
    "text,values,scales",
    [
        ("$952 million", [Decimal("952")], ["millions"]),
        ("(1,237)", [Decimal("-1237")], [None]),
        ("\u22126.1 million", [Decimal("-6.1")], ["millions"]),
        ("-6.1", [Decimal("-6.1")], [None]),
        ("3,30,943", [Decimal("330943")], [None]),
        ("1 234 567", [Decimal("1234567")], [None]),
        ("12.5%", [Decimal("12.5")], [None]),
        ("\u20b92.78 trillion", [Decimal("2.78")], ["trillions"]),
        ("15 mn", [Decimal("15")], ["millions"]),
        ("£1.2bn", [Decimal("1.2")], ["billions"]),
        ("USD 952", [Decimal("952")], [None]),
        ("1.11% to 8.25% per annum", [Decimal("1.11"), Decimal("8.25")], [None, None]),
    ],
)
def test_parse_quote_formats(text, values, scales) -> None:
    parsed = parse_quote(text)
    assert [p.value for p in parsed] == values
    assert [p.scale for p in parsed] == scales


@pytest.mark.parametrize(
    "cell,value",
    [
        ("1,234", Decimal("1234")),
        ("(1,234)", Decimal("-1234")),
        ("$ (2.5)", Decimal("-2.5")),
        ("\u2212340", Decimal("-340")),
        ("12.5%", Decimal("12.5")),
        ("1,23,456", Decimal("123456")),
        ("$ 29,089", Decimal("29089")),
        ("4,056 (2)", Decimal("4056")),
        ("0.38", Decimal("0.38")),
        ("(38)", Decimal("-38")),
        ("1,234,567.", Decimal("1234567")),
        ("(-) 4,056", Decimal("-4056")),
        ("(1, 234,567)", Decimal("-1234567")),
        ("(2)", Decimal("-2")),
    ],
)
def test_parse_cell_numbers(cell, value) -> None:
    assert parse_cell(cell).value == value


@pytest.mark.parametrize("cell", ["—", "-", "", "n/a", "For Attention", "March 31, 2025", "\\| 160.0", "A+", "1.2y"])
def test_parse_cell_rejects_non_numbers(cell) -> None:
    assert parse_cell(cell) is None


def _calpers_like_table() -> ExtractedLineItemTable:
    """Four asset classes as rows, two measures as columns: four facts per column must stay apart."""
    rows = [
        ("Commingled/Pooled Funds", "$25,499,516", "$0"),
        ("Private Equity", "65,737,642", "7,730,294"),
        ("Real Assets", "79,526,922", "43,806,085"),
        ("Private Debt/Other Investments", "14,580,708", "22,329,821"),
    ]
    return ExtractedLineItemTable(statement_type="other", scope="consolidated",
        entity_name="CalPERS",
        table_title="Investments Measured at NAV (Dollars in Thousands)",
        currency="USD",
        unit_scale="thousands",
        source_page=67,
        columns=[
            TableColumn(key="fv", header="Fair Value", breakdown="Fair Value", **AT_JUNE24),
            TableColumn(key="uc", header="Unfunded Commitments", breakdown="Unfunded Commitments", **AT_JUNE24),
        ],
        rows=[
            TableRow(label=label, breakdown=label, metric_code="investments_at_nav", value_type="amount",
                     cells={"fv": fv, "uc": uc})
            for label, fv, uc in rows
        ]
        + [TableRow(label="Total", metric_code="investments_at_nav", value_type="amount", is_total=True,
                    sum_of_rows=[0, 1, 2, 3], cells={"fv": "185,344,788", "uc": "73,866,200"})],
    )


def test_multi_fund_table_builds_one_fact_per_cell_with_distinct_keys() -> None:
    result = ExtractionBundleResult(tables=[_calpers_like_table()])
    built = build_facts(result)
    facts, issues = built.facts, [str(i) for i in built.issues]
    assert issues == []
    assert len(facts) == 10
    pdo = [f for f in facts if f.line_label == "Private Debt/Other Investments" and f.column_key == "fv"][0]
    assert pdo.value_raw == Decimal("14580708")
    assert pdo.value_normalized == Decimal("14580708000")
    assert pdo.currency == "USD" and pdo.granularity == "point_in_time"
    assert pdo.raw_display == "14,580,708"
    doc, ent = uuid.uuid4(), uuid.uuid4()
    keys = {fact_key(doc, ent, None, f) for f in facts}
    assert len(keys) == 10  # no two asset classes or measures share a key

    check_table_totals(result, facts, tol_rel=0.005, tol_abs=1.0)
    assert all(f.checks["table_total"] == "passed" for f in facts)


def test_columns_that_differ_only_by_header_get_the_header_in_their_identity() -> None:
    cols = [TableColumn(key=k, header=h, **FY24) for k, h in
            [("a", "(a) Revenue and expenses per books"), ("b", "(b) Net investment income"),
             ("c", "(c) Adjusted net income")]]
    table = ExtractedLineItemTable(statement_type="other", scope="consolidated",
        entity_name="Packard Foundation", table_title="Part I Analysis of Revenue and Expenses",
        currency="USD", unit_scale="units", source_page=1, columns=cols,
        rows=[TableRow(label="Interest on savings", value_type="amount",
                       cells={"a": "1,200", "b": "1,150", "c": "1,100"})],
    )
    built = build_facts(ExtractionBundleResult(tables=[table]))
    facts, issues = built.facts, [str(i) for i in built.issues]
    assert issues == []
    assert [f.dimensions["column"] for f in facts] == [c.header for c in cols]
    doc, ent = uuid.uuid4(), uuid.uuid4()
    assert len({fact_key(doc, ent, None, f) for f in facts}) == 3


def test_change_column_labelled_with_a_single_period_is_not_stored() -> None:
    table = ExtractedLineItemTable(statement_type="other", scope="consolidated",
        entity_name="CalPERS", table_title="Changes in Fiduciary Net Position (Dollars in Thousands)",
        currency="USD", unit_scale="thousands", source_page=34,
        columns=[TableColumn(key="j24", header="2024", breakdown="JRF", **FY24),
                 TableColumn(key="jchg", header="Increase/(Decrease)", breakdown="JRF", **FY24),
                 TableColumn(key="l24", header="2024", breakdown="LRF", **FY24)],
        rows=[TableRow(label="Employer Contributions", value_type="amount",
                       cells={"j24": "212,532", "jchg": "3,747", "l24": "—"})],
    )
    built = build_facts(ExtractionBundleResult(tables=[table]))
    facts, issues = built.facts, [str(i) for i in built.issues]
    # the remaining 2024 column keeps the identity it would have without the change column
    assert [(f.value_raw, f.dimensions["column"]) for f in facts] == [(Decimal("212532"), "JRF")]
    assert issues == [] and len(built.notes) == 1 and "Increase/(Decrease)" in str(built.notes[0])


def test_headers_that_only_restate_the_period_do_not_join_the_identity() -> None:
    table = ExtractedLineItemTable(statement_type="other", scope="consolidated",
        entity_name="Acme", table_title="Segment results", currency="USD", unit_scale="millions", source_page=5,
        columns=[TableColumn(key="a", header="Net sales 2024", **FY24),
                 TableColumn(key="b", header="Operating income", **FY24),
                 TableColumn(key="c", header="Fiscal year ended June 30, 2024", breakdown="Total", **FY24)],
        rows=[TableRow(label="Industrial", value_type="amount", cells={"a": "100", "b": "20", "c": "120"})],
    )
    facts = build_facts(ExtractionBundleResult(tables=[table])).facts
    assert [f.dimensions.get("column") for f in facts] == ["Net sales 2024", "Operating income", "Total"]


def test_table_total_that_does_not_tie_fails_the_cells_involved() -> None:
    table = _calpers_like_table()
    table.rows[-1].cells["fv"] = "175,000,000"
    result = ExtractionBundleResult(tables=[table])
    facts = build_facts(result).facts
    notes = check_table_totals(result, facts, tol_rel=0.005, tol_abs=1.0)
    fv = [f for f in facts if f.column_key == "fv"]
    uc = [f for f in facts if f.column_key == "uc"]
    # a failed tie flags the cells for review; it does not reject values that are printed
    assert all(f.checks["table_total"] == "failed" and f.review_reasons == ["table_total_failed"] for f in fv)
    assert all(f.passed for f in facts)
    assert all(f.checks["table_total"] == "passed" and not f.review_reasons for f in uc)
    assert len(notes) == 1 and "column fv" in str(notes[0])


def test_totals_skip_growth_columns_and_ignore_a_total_listed_as_its_own_part() -> None:
    table = ExtractedLineItemTable(scope="consolidated",
        entity_name="Infosys Limited", table_title="Financial performance", statement_type="income_statement",
        currency="INR", unit_scale="crores", source_page=33,
        columns=[TableColumn(key="c1", header="2026", **FY24), TableColumn(key="g", header="% of total", value_type="percent", **FY24)],
        rows=[TableRow(label="Employee benefit expenses", value_type="amount", cells={"c1": "73,239", "g": "8.6%"}),
              TableRow(label="Other expenses", value_type="amount", cells={"c1": "10,000", "g": "35.7%"}),
              TableRow(label="Total expenses", value_type="amount", is_total=True, sum_of_rows=[0, 1, 2],
                       cells={"c1": "83,239", "g": "9.0%"})],
    )
    result = ExtractionBundleResult(tables=[table])
    facts = build_facts(result).facts
    assert check_table_totals(result, facts, tol_rel=0.005, tol_abs=1.0) == []
    assert {f.checks["table_total"] for f in facts if f.column_key == "c1"} == {"passed"}
    assert {f.checks["table_total"] for f in facts if f.column_key == "g"} == {"not_run"}


def test_percent_and_per_share_rows_are_not_scaled_and_dates_text_are_skipped() -> None:
    q = dict(period_label="Q2 2025", period_start=date(2025, 4, 1), period_end=date(2025, 6, 30),
             period_granularity="quarter")
    table = ExtractedLineItemTable(statement_type="other", scope="consolidated",
        entity_name="Crestline Software Corp.",
        table_title="Condensed Statement of Operations",
        currency="USD",
        unit_scale="millions",
        source_page=1,
        columns=[TableColumn(key="q2", header="Q2 2025", **q),
                 TableColumn(key="chg", header="% change", value_type="percent", **q)],
        rows=[
            TableRow(label="Revenue", value_type="amount", cells={"q2": "812.4", "chg": "8.9%"}),
            TableRow(label="Gross Margin", value_type="percent", cells={"q2": "68.4%"}),
            TableRow(label="Diluted EPS", value_type="per_share", cells={"q2": "(0.38)"}),
            TableRow(label="Shares outstanding", value_type="count", unit_scale="thousands", cells={"q2": "1,250"}),
            TableRow(label="Employees", value_type="count", cells={"q2": "4,100"}),
            TableRow(label="Rating", value_type="text", cells={"q2": "For Attention"}),
            TableRow(label="Report date", value_type="date", cells={"q2": "30/06/2025"}),
        ],
    )
    built = build_facts(ExtractionBundleResult(tables=[table]))
    facts, issues = built.facts, [str(i) for i in built.issues]
    by = {(f.line_label, f.column_key): f for f in facts}
    assert by[("Revenue", "q2")].value_normalized == Decimal("812400000.0")
    assert by[("Revenue", "q2")].currency == "USD"
    # a '% change' column beside a single period cannot say what it compares: not stored
    assert ("Revenue", "chg") not in by
    gm = by[("Gross Margin", "q2")]
    assert (gm.unit_scale, gm.currency, gm.value_normalized) == ("units", None, Decimal("68.4"))
    eps = by[("Diluted EPS", "q2")]
    assert (eps.unit_scale, eps.currency, eps.value_normalized) == ("units", "USD", Decimal("-0.38"))
    assert by[("Shares outstanding", "q2")].value_normalized == Decimal("1250000")
    emp = by[("Employees", "q2")]
    assert (emp.unit_scale, emp.currency, emp.value_normalized) == ("units", None, Decimal("4100"))
    assert ("Rating", "q2") not in by and ("Report date", "q2") not in by
    assert issues == [] and sorted(n.cls for n in built.notes) == ["change_column", "text_or_date_cells"]


def test_cells_without_a_period_are_not_guessed() -> None:
    table = ExtractedLineItemTable(statement_type="other", scope="consolidated",
        entity_name="X", table_title="T", currency="USD", unit_scale="units", source_page=1,
        columns=[TableColumn(key="a", header="Amount")],
        rows=[TableRow(label="Fees", value_type="amount", cells={"a": "100"})],
    )
    built = build_facts(ExtractionBundleResult(tables=[table]))
    facts, issues = built.facts, [str(i) for i in built.issues]
    assert facts == []
    assert len(issues) == 1 and "no period" in issues[0]


def _obs(**kw) -> ExtractedObservation:
    base = dict(entity_name="Reliance Industries Limited", entity_type="company", metric_name="EBITDA",
                suggested_canonical_code="ebitda", value_type="amount", value_raw=Decimal("15"),
                raw_display="15 mn", unit_scale="millions", currency="INR", period_label_raw="FY 2025-26",
                period_start=date(2025, 4, 1), period_end=date(2026, 3, 31), period_granularity="year",
                source_page=5, scope="consolidated")
    base.update(kw)
    return ExtractedObservation(**base)


def _node(page: int, text: str, node_type: str = "prose_snippet") -> ContextNode:
    return ContextNode(uuid.uuid4(), page, node_type, None, text, "", None)


def test_quote_check_catches_neighbour_cells_and_double_scaling() -> None:
    nodes = [_node(5, "EBITDA was 15 mn and capex 3,30,943 crore; revenue 2.78 trillion")]
    cases = {
        "ok": _obs(),
        "double_scaled": _obs(value_raw=Decimal("15000000")),
        "neighbour": _obs(value_raw=Decimal("302943"), raw_display="3,30,943", unit_scale="crores"),
        "wrong_scale_word": _obs(value_raw=Decimal("2.78"), raw_display="\u20b92.78 trillion", unit_scale="billions"),
    }
    facts = build_facts(ExtractionBundleResult(observations=list(cases.values()))).facts
    check_facts(facts, nodes, [5])
    got = dict(zip(cases, facts))
    assert got["ok"].checks["quote"] == "passed" and got["ok"].checks["on_page"] == "passed" and got["ok"].passed
    assert got["double_scaled"].checks["quote"] == "failed"
    assert got["neighbour"].checks["quote"] == "failed"
    assert got["wrong_scale_word"].checks["quote"] == "failed"


def test_page_checks_and_image_only_pages_are_skipped_not_passed() -> None:
    nodes = [
        _node(114, "Total assets ₹ 1,234 crore at the end of FY 2025-26"),
        _node(115, "Scanned page 115", node_type="scanned_page"),
    ]
    facts = build_facts(ExtractionBundleResult(observations=[
        _obs(metric_name="Total assets", value_raw=Decimal("1234"), raw_display="1,234", unit_scale="units", source_page=1),
        _obs(metric_name="Total assets", value_raw=Decimal("1234"), raw_display="1,234", unit_scale="units", source_page=114),
        _obs(value_raw=Decimal("999"), raw_display="999", unit_scale="units", source_page=114),
        _obs(value_raw=Decimal("777"), raw_display="777", unit_scale="units", source_page=115),
        _obs(value_raw=Decimal("1"), raw_display="1", unit_scale="units", source_page=3),
    ])).facts
    check_facts(facts, nodes, [114, 115])
    cover, good, missing, scanned, elsewhere = facts
    # cited a page outside the bundle, but printed with its label on a bundle page: citation corrected
    assert cover.checks["page"] == "corrected_from_1" and cover.source_page == 114 and cover.passed
    assert elsewhere.checks["page"] == "failed" and not elsewhere.passed
    assert good.checks["on_page"] == "passed" and good.passed
    assert missing.checks["on_page"] == "failed" and not missing.passed
    assert scanned.checks["on_page"] == "skipped_image_source" and scanned.passed
    assert verification_summary(good.checks)
    assert not verification_summary({"quote": "from_cell", "on_page": "skipped_image_source", "table_total": "not_run"})


def test_coverage_flags_an_empty_result_on_a_numeric_table() -> None:
    table_text = "\n".join(f"| Line {i} | {1000 + i * 37:,} | {2000 + i * 41:,} |" for i in range(10))
    nodes = [_node(3, table_text, node_type="table")]
    assert coverage_issue(ExtractionBundleResult(), [], nodes) is not None
    assert coverage_issue(ExtractionBundleResult(), [], [_node(3, "| a | 1 |", node_type="table")]) is None


def test_on_page_uses_the_whole_page_text_when_the_table_sits_in_another_bundle() -> None:
    bundle_nodes = [_node(1, "During Q1 2025 the fund deployed capital.")]
    page_nodes = [_node(1, "| Revenue | 100.0 | 120.0 |", node_type="table")]
    facts = build_facts(ExtractionBundleResult(observations=[
        _obs(metric_name="Revenue", value_raw=Decimal("100.0"), raw_display="100.0", unit_scale="millions", source_page=1),
        _obs(metric_name="Net income", value_raw=Decimal("100.0"), raw_display="100.0", unit_scale="millions", source_page=4),
    ])).facts
    check_facts(facts, bundle_nodes, [1], page_nodes=page_nodes)
    assert facts[0].checks["on_page"] == "passed"
    # page 4 was never shown to the model; the number is printed only on page 1, not by its label
    assert facts[1].checks["page"] == "corrected_from_4" and facts[1].checks["on_page"] == "number_only"


def test_on_page_falls_back_to_the_pdf_text_layer_when_the_parser_dropped_the_number() -> None:
    # 990-PF style: the parser kept the line labels but not the amounts printed beside them
    nodes = [_node(1, "**4 Dividends and interest from securities**")]
    facts = build_facts(ExtractionBundleResult(observations=[
        _obs(metric_name="Dividends and interest from securities", value_raw=Decimal("367013209"),
             raw_display="367,013,209", unit_scale="units", source_page=1),
        _obs(value_raw=Decimal("5555"), raw_display="5,555", unit_scale="units", source_page=1),
    ])).facts
    check_facts(facts, nodes, [1], pdf_text={1: "4 Dividends and interest from securities  367,013,209"})
    printed, invented = facts
    assert printed.checks["on_page"] == "passed" and printed.checks["on_page_source"] == "pdf_text_layer"
    assert printed.passed
    assert invented.checks["on_page"] == "failed" and not invented.passed


def test_on_page_reads_numbers_in_columns_separated_by_single_spaces() -> None:
    facts = build_facts(ExtractionBundleResult(observations=[
        _obs(metric_name="Due from banks", value_raw=Decimal("998"), raw_display="998", unit_scale="millions", source_page=2),
        _obs(metric_name="Due from banks", value_raw=Decimal("1234567"), raw_display="1 234 567", unit_scale="units",
             source_page=2),
    ])).facts
    check_facts(facts, [_node(2, "Due from banks 2,235 998 857 and 1 234 567")], [2])
    assert [f.checks["on_page"] for f in facts] == ["passed", "passed"]


def test_same_label_in_tables_for_different_funds_gets_different_keys() -> None:
    def table(title: str, value: str) -> ExtractedLineItemTable:
        return ExtractedLineItemTable(statement_type="other", scope="consolidated",
            entity_name="CalPERS", table_title=title, currency="USD", unit_scale="thousands", source_page=177,
            columns=[TableColumn(key="c1", header="2024", period_label="FY2024", **FY24)],
            rows=[TableRow(label="Total Deductions", value_type="amount", cells={"c1": value})],
        )

    facts = build_facts(ExtractionBundleResult(tables=[table("Changes in Net Position - LRF", "800"),
                                                          table("Changes in Net Position - JRF", "37,668")])).facts
    doc, ent = uuid.uuid4(), uuid.uuid4()
    assert fact_key(doc, ent, None, facts[0]) != fact_key(doc, ent, None, facts[1])


@pytest.mark.parametrize(
    "cell,value,marker",
    [
        ("$0\u00b2", Decimal("0"), "2"),        # superscript kept as a character
        ("$02", Decimal("0"), "2"),             # superscript flattened into the digits
        ("$115,4301", Decimal("115430"), "1"),  # last group of a grouped number has three digits
        ("(1,234)\u00b9", Decimal("-1234"), "1"),
        ("4,056 (2)", Decimal("4056"), "2"),
        ("1,23,456", Decimal("123456"), None),
        ("(40 bps)", Decimal("-40"), None),
        ("(7.6)%", Decimal("-7.6"), None),
        ("(0.2) pts", Decimal("-0.2"), None),
    ],
)
def test_footnote_markers_run_into_numbers_are_split_off(cell, value, marker) -> None:
    from extractor.facts import read_cell

    r = read_cell(cell)
    assert r.number is not None and r.number.value == value and r.number.marker == marker


def test_cells_that_cannot_be_read_are_rejected_with_a_reason_not_dropped() -> None:
    table = ExtractedLineItemTable(statement_type="other", scope="consolidated",
        entity_name="CalPERS", table_title="LRF 10-Year Review", currency="USD", unit_scale="thousands",
        source_page=173, columns=[TableColumn(key="c1", header="2018", **FY24)],
        rows=[TableRow(label=label, value_type="amount", cells={"c1": cell}) for label, cell in [
            ("Beginning of Year", "$95,669"), ("End of Year", "$102,624"), ("Benefits", "$115,430"),
            ("Glued", "1154301"), ("Range", "1-3.3"), ("Rating", "1.00000 On Track"), ("Dash", "—"), ("Odd", "12/3"),
            ("Noted dash", "- (4)"), ("FY", "2015-16"),
            ("Date", "30-Jan-2017")]],
    )
    built = build_facts(ExtractionBundleResult(tables=[table]))
    assert sorted(f.line_label for f in built.facts) == ["Beginning of Year", "Benefits", "End of Year"]
    assert sorted(c["line_label"] for c in built.rejected_cells) == ["Glued", "Odd"]
    assert all(c["reason"] for c in built.rejected_cells)
    assert any("2 date cells, 1 range cells, 1 text cells" in str(n) for n in built.notes)


def test_change_columns_are_stored_as_changes_with_both_periods_or_not_at_all() -> None:
    fy23 = dict(period_start=date(2022, 7, 1), period_end=date(2023, 6, 30), period_granularity="year")
    calpers = ExtractedLineItemTable(statement_type="other", scope="consolidated",
        entity_name="CalPERS", table_title="Changes in Fiduciary Net Position (Dollars in Thousands)",
        currency="USD", unit_scale="thousands", source_page=34,
        columns=[TableColumn(key="l24", header="2024", breakdown="LRF", **FY24),
                 TableColumn(key="l23", header="2023", breakdown="LRF", **fy23),
                 TableColumn(key="lchg", header="Increase/(Decrease)", breakdown="LRF", **FY24)],
        rows=[TableRow(label="Employer Contributions", value_type="amount",
                       cells={"l24": "212,532", "l23": "208,785", "lchg": "3,747"}),
              TableRow(label="Increase/(Decrease)", value_type="amount", cells={"l24": "5"})],
    )
    reliance = ExtractedLineItemTable(statement_type="other", scope="consolidated",
        entity_name="Reliance Industries Limited", table_title="Financial Performance", currency="INR",
        unit_scale="crores", source_page=13,
        columns=[TableColumn(key="c1", header="FY 2025-26", **FY24), TableColumn(key="c2", header="Y-o-Y Change", **FY24)],
        rows=[TableRow(label="Revenue", value_type="amount", cells={"c1": "6,62,401", "c2": "5.7%"})],
    )
    built = build_facts(ExtractionBundleResult(tables=[calpers, reliance]))
    by = {(f.line_label, f.column_key): f for f in built.facts}
    chg = by[("Employer Contributions", "lchg")]
    assert (chg.value_type, chg.value_raw, chg.currency, chg.period_end) == ("change", Decimal("3747"), "USD", date(2024, 6, 30))
    assert chg.dimensions["compared_with"] == "2022-07-01..2023-06-30"
    assert by[("Employer Contributions", "l24")].value_type == "amount"
    doc, ent = uuid.uuid4(), uuid.uuid4()
    assert fact_key(doc, ent, None, chg) != fact_key(doc, ent, None, by[("Employer Contributions", "l24")])
    # a change row is not a line item; a Y-o-Y column next to a single period cannot be placed
    assert ("Increase/(Decrease)", "l24") not in by and ("Revenue", "c2") not in by
    assert sorted(n.cls for n in built.notes) == ["change_column", "change_row"]


def test_balances_are_instants_and_continued_tables_inherit_their_periods() -> None:
    from extractor.facts import BuildContext

    fy = dict(period_kind="for_period", **FY24)
    changes = ExtractedLineItemTable(
        statement_type="changes_in_equity", scope="consolidated", entity_name="CalPERS", table_title="LRF Changes in Net Position",
        currency="USD", unit_scale="thousands", source_page=173,
        columns=[TableColumn(key="c1", header="2024", **fy)],
        rows=[TableRow(label="Member", value_type="amount", cells={"c1": "1,481"}),
              TableRow(label="Beginning of Year", value_type="amount", cells={"c1": "$95,669"}),
              TableRow(label="End of Year", value_type="amount", cells={"c1": "$92,475"}),
              TableRow(label="Balance, 31 December 2023", value_type="amount", cells={"c1": "7,139"})],
    )
    sheet = ExtractedLineItemTable(
        statement_type="balance_sheet", scope="consolidated", entity_name="CalPERS", table_title="Statement of Net Position",
        currency="USD", unit_scale="thousands", source_page=54,
        columns=[TableColumn(key="c1", header="2024", **FY24)],
        rows=[TableRow(label="Total assets", value_type="amount", cells={"c1": "9,000"})],
    )
    cont = ExtractedLineItemTable(
        statement_type="balance_sheet", scope="consolidated", entity_name="CalPERS", table_title="Statement of Net Position (continued)",
        currency="USD", unit_scale="thousands", source_page=55, columns=[TableColumn(key="c1", header="2024")],
        rows=[TableRow(label="Total liabilities", value_type="amount", cells={"c1": "4,000"})],
    )
    orphan = ExtractedLineItemTable(
        statement_type="other", scope="consolidated", entity_name="ADB", table_title="Tranche details", currency="USD",
        unit_scale="millions", source_page=13, columns=[TableColumn(key="c1", header="Amount")],
        rows=[TableRow(label="Tranche 2", value_type="amount", cells={"c1": "89.5"})],
    )
    linked = orphan.model_copy(update={"table_title": "Project 1 tranche table", "source_page": 14})
    donor = orphan.model_copy(update={"table_title": "Basic data", "source_page": 12,
                                      "columns": [TableColumn(key="c1", header="Amount", **AT_JUNE24)]})
    built = build_facts(ExtractionBundleResult(tables=[changes, sheet, cont, donor, orphan, linked]),
                        BuildContext(continued_from={14: [12]}))
    by = {f.line_label: f for f in built.facts}
    assert (by["Member"].period_start, by["Member"].granularity) == (date(2023, 7, 1), "year")
    assert (by["Beginning of Year"].period_start, by["Beginning of Year"].period_end,
            by["Beginning of Year"].granularity) == (date(2023, 6, 30), date(2023, 6, 30), "point_in_time")
    assert by["End of Year"].period_start == by["End of Year"].period_end == date(2024, 6, 30)
    assert by["Balance, 31 December 2023"].period_end == date(2023, 12, 31)
    assert by["Total assets"].granularity == "point_in_time" and by["Total assets"].period_end == date(2024, 6, 30)
    # the continuation states no period: inherited from the same table, recorded as such
    assert by["Total liabilities"].period_end == date(2024, 6, 30)
    assert by["Total liabilities"].checks["period_source"] == "inherited_from_page_54:as_at"
    # linked by the parser's continuation edge; the unrelated table on page 13 is not guessed
    assert [f.source_page for f in built.facts if f.line_label == "Tranche 2" and f.source_page != 12] == [14]
    assert [str(i) for i in built.issues] == ["table 4 'Tranche details' row 'Tranche 2' column 'Amount': "
                                              "no period stated for this cell; not stored"]


@pytest.mark.parametrize(
    "header,end,expected",
    [
        ("March 31, 2024", date(2025, 3, 31), "failed"),  # Toyota prints the older year first
        ("March 31, 2025", date(2025, 3, 31), "passed"),
        ("As at 31st March, 2026", date(2026, 3, 31), "passed"),
        ("2024", date(2024, 6, 30), "passed"),
        ("2024", date(2025, 6, 30), "failed"),
        ("FY 2025-26", date(2026, 3, 31), "passed"),
        ("FY2024", date(2025, 3, 31), "passed"),  # fiscal year named after its start year
        ("Q2 2025", date(2025, 6, 30), "passed"),
        ("Q3 FY26", date(2025, 12, 31), "passed"),  # a quarter of the fiscal year ending March 2026
        ("Q3 FY27", date(2026, 10, 25), "passed"),
        ("FY2024", date(2023, 12, 31), "failed"),  # a whole fiscal year named 2024 does not end in 2023
        ("Amount", date(2025, 6, 30), "not_stated"),
        ("Fair Value", date(2024, 6, 30), "not_stated"),
    ],
)
def test_column_period_must_agree_with_its_header(header, end, expected) -> None:
    col = TableColumn(key="c1", header=header, period_start=end.replace(day=1), period_end=end,
                      period_granularity="point_in_time")
    table = ExtractedLineItemTable(statement_type="other", scope="consolidated", entity_name="X", table_title="T", currency="JPY",
                                   unit_scale="millions", source_page=1, columns=[col],
                                   rows=[TableRow(label="Cash", value_type="amount", cells={"c1": "6,892,817"})])
    f = build_facts(ExtractionBundleResult(tables=[table])).facts[0]
    assert f.checks["period_header"] == expected
    assert f.passed == (expected != "failed")
    if expected == "failed":
        assert f.failure_classes == ["period_header"]


def _cells(page: int, *rows: tuple[str, str]) -> list:
    table = ExtractedLineItemTable(
        statement_type="other", scope="consolidated", entity_name="X", table_title="T", currency="USD", unit_scale="thousands",
        source_page=page, columns=[TableColumn(key="c1", header="2024", **FY24)],
        rows=[TableRow(label=label, value_type="amount", cells={"c1": cell}) for label, cell in rows],
    )
    return build_facts(ExtractionBundleResult(tables=[table])).facts


def test_on_page_needs_the_label_next_to_the_number() -> None:
    page = (
        "STATEMENT OF ACTIVITIES\n"
        "   EXPENSES\n"
        "     Technical assistance—net (Notes E and G)            (1,991)       (4,136)\n"
        "         Total                                           (2,135)       (4,260)\n"
        "   CONTRIBUTIONS AND REVENUE IN EXCESS OF\n"
        "     (LESS THAN) EXPENSES                                 1,173        (3,651)\n"
        "INCREASE (DECREASE) IN NET ASSETS                         1,234        (3,689)\n"
        "NET ASSETS AT BEGINNING OF YEAR                           1,205         4,894\n"
        "Discount rate (1)\n"
        "                                        6.5      6.5\n"
        "Retirement, Death & Survivor\n"
        "  Benefits                                $7,436     $7,088\n"
        "Investment Income/(Loss)                    4,904        601\n"
        "243\n"
    )
    facts = _cells(250,
                   ("NET ASSETS AT BEGINNING OF YEAR", "(4,136)"),       # value from another row
                   ("INCREASE (DECREASE) IN NET ASSETS", "(3,689)"),
                   ("CONTRIBUTIONS AND REVENUE IN EXCESS OF (LESS THAN) EXPENSES", "1,173"),  # wrapped label
                   ("Discount rate", "6.5"),                             # numbers on the line below the label
                   ("Retirement, Death & Survivor", "$7,436"),           # label wrapped onto the numbers' line
                   ("Investment Income/", "4,904"),                      # label cut at a line break
                   ("Page", "243"))
    check_facts(facts, [_node(250, page, node_type="table")], [250])
    got = {f.raw_display: f for f in facts}
    assert got["(4,136)"].checks["on_page"] == "number_only" and got["(4,136)"].passed
    assert got["(3,689)"].checks["on_page"] == "passed"
    assert got["1,173"].checks["on_page"] == "passed"
    assert got["6.5"].checks["on_page"] == "passed"
    assert got["$7,436"].checks["on_page"] == "passed"
    assert got["$7,436"].line_label == "Retirement, Death & Survivor Benefits"
    assert got["4,904"].line_label == "Investment Income/(Loss)" and got["4,904"].checks["label"] == "completed_from_page"
    assert got["243"].checks["on_page"] == "failed" and got["243"].failure_classes == ["page_folio"]


def test_a_number_cited_one_page_off_is_moved_to_the_page_that_prints_it_with_its_label() -> None:
    p341 = "Weighted average duration of defined benefit obligation   5.7 years   12 years"
    p342 = "Sensitivity                         Gratuity    Pension\nCompensation sensitivity        70       12"
    facts = _cells(341, ("Compensation sensitivity", "12"))
    check_facts(facts, [_node(341, p341), _node(342, p342, node_type="table")], [341, 342])
    assert facts[0].source_page == 342 and facts[0].checks["page"] == "corrected_from_341"
    assert facts[0].checks["on_page"] == "passed"


def test_metric_codes_that_contradict_the_printed_row_are_replaced_and_rows_name_themselves() -> None:
    fy = dict(period_kind="for_period", **FY24)
    apple = ExtractedLineItemTable(
        statement_type="income_statement", scope="consolidated", entity_name="Apple Inc.", table_title="Consolidated Statements of Operations",
        currency="USD", unit_scale="millions", source_page=32, columns=[TableColumn(key="c1", header="2024", **fy)],
        rows=[TableRow(label="Products", group="Net sales", metric_code="products_revenue", value_type="amount",
                       cells={"c1": "307,003"}),
              TableRow(label="Services", group="Net sales", metric_code="services_revenue", value_type="amount",
                       cells={"c1": "109,158"}),
              TableRow(label="Services", group="Cost of sales", metric_code="services_revenue", value_type="amount",
                       cells={"c1": "26,844"}),
              TableRow(label="Other", group="Operating expenses", metric_code="other_current_liabilities",
                       value_type="amount", cells={"c1": "12"})],
    )
    sheet = ExtractedLineItemTable(
        statement_type="balance_sheet", scope="consolidated", entity_name="Apple Inc.", table_title="Consolidated Balance Sheets",
        currency="USD", unit_scale="millions", source_page=34, columns=[TableColumn(key="c1", header="2024", **FY24)],
        rows=[TableRow(label="Inventories", metric_code="inventories_change", value_type="amount", cells={"c1": "5,718"})],
    )
    production = ExtractedLineItemTable(
        statement_type="other", scope="consolidated", entity_name="Reliance Industries Limited", table_title="Production Meant for Sale",
        currency=None, unit_scale="millions", source_page=13, columns=[TableColumn(key="c1", header="2024", **fy)],
        rows=[TableRow(label=p, metric_code="gasoil_production", value_type="count", cells={"c1": v})
              for p, v in (("Gasoil", "26.8"), ("PTA", "2.1"))],
    )
    plan = ExtractedLineItemTable(
        statement_type="other", scope="consolidated", entity_name="Infosys Limited", table_title="Major plan assets", currency=None,
        unit_scale="units", source_page=341, columns=[TableColumn(key="c1", header="2024", **FY24)],
        rows=[TableRow(label="Equity", metric_code="equity", value_type="percent", cells={"c1": "37"}),
              TableRow(label="Unlabeled line item", metric_code="x", value_type="amount", cells={"c1": "5"})],
    )
    built = build_facts(ExtractionBundleResult(tables=[apple, sheet, production, plan]))
    by = {(f.dimensions.get("group"), f.line_label): f for f in built.facts}
    assert by[("Net sales", "Products")].metric_code == "products_revenue"
    assert by[("Net sales", "Services")].metric_code == "services_revenue"
    assert by[("Cost of sales", "Services")].metric_code == "services"
    assert by[("Cost of sales", "Services")].checks["metric_code"] == "from_label:unsupported_revenue"
    assert by[("Operating expenses", "Other")].metric_code == "other"
    assert by[("Operating expenses", "Other")].display_label == "Operating expenses: Other"
    assert by[(None, "Inventories")].metric_code == "inventories"
    assert {by[(None, "Gasoil")].metric_code, by[(None, "PTA")].metric_code} == {"gasoil_production", "pta"}
    assert by[(None, "PTA")].display_label == "PTA"
    assert by[(None, "Equity")].metric_code == "equity_pct"
    assert [c["line_label"] for c in built.rejected_cells] == ["Unlabeled line item"]


def test_reporting_currency_is_read_from_the_document() -> None:
    from extractor.facts import reporting_currency

    pages = [(1, "Annual report 2025"), (3, "The financial statements are presented in Indian Rupees, the "
                                            "functional currency of the Company."), (47, "(in millions, except per share data)")]
    assert reporting_currency(pages) == ("INR", 3)
    assert reporting_currency([(5, "Expressed in Millions of US Dollars")]) == ("USD", 5)
    assert reporting_currency([(9, "Interest on savings 1,200")]) is None


def test_currency_is_checked_against_the_page_and_inherited_from_the_document() -> None:
    def fact(currency):
        f = _cells(47, ("Revenue", "8,90,884"))[0]
        f.currency = currency
        return f

    wipro_text = "Consolidated Statement of Income (₹ in millions, except per share data)\nRevenue  8,90,884"
    cases = {
        "contradicted": (fact("USD"), wipro_text, None),
        "stated": (fact("INR"), wipro_text, None),
        "inherit": (fact(None), "(in millions, except per share data)\nRevenue  8,90,884", ("INR", 3)),
        "none": (fact(None), "Revenue  8,90,884", None),
        "dollar": (fact("USD"), "Revenue  $ 8,90,884", None),
    }
    for name, (f, text, doc) in cases.items():
        check_facts([f], [_node(47, text, node_type="table")], [47], doc_currency=doc)
    got = {k: v[0] for k, v in cases.items()}
    assert got["contradicted"].checks["currency"] == "contradicted"
    assert got["contradicted"].review_reasons == ["currency_contradicted"] and got["contradicted"].passed
    assert got["stated"].checks["currency"] == "stated_on_page"
    assert (got["inherit"].currency, got["inherit"].checks["currency"]) == ("INR", "inherited_from_document_page_3")
    assert (got["none"].currency, got["none"].checks["currency"]) == (None, "not_stated")
    assert got["dollar"].checks["currency"] == "stated_on_page"


def test_prose_figures_keep_the_sign_they_are_printed_with() -> None:
    text = ("Cost of revenue was ₹ 6,22,640 million. Net cash used in investing activities was ¥3,094 billion. "
            "The advisory fee offset (2.5) applies.")
    facts = build_facts(ExtractionBundleResult(observations=[
        _obs(metric_name="Cost of revenue", value_raw=Decimal("-622640"), raw_display="₹ 6,22,640 million",
             unit_scale="millions", currency="INR"),
        _obs(metric_name="Net cash used in investing activities", value_raw=Decimal("3094"),
             raw_display="¥3,094 billion", unit_scale="billions", currency="JPY"),
        _obs(metric_name="Advisory fee offset", value_raw=Decimal("-2.5"), raw_display="(2.5)", unit_scale="millions"),
    ])).facts
    check_facts(facts, [_node(5, text)], [5])
    cost, investing, offset = facts
    assert cost.value_raw == Decimal("622640") and cost.checks["sign"] == "corrected_to_printed" and cost.passed
    assert investing.value_raw == Decimal("3094") and investing.checks["sign"] == "direction_in_words"
    assert offset.value_raw == Decimal("-2.5") and offset.checks["sign"] == "as_printed"


def test_verification_levels() -> None:
    from extractor.facts import verification

    page = ("Statement of Net Position ($ in thousands)   2024\nTotal assets   9,000\nNote: 12 funds are included\n"
            "Total liabilities   4,000\nNet position  5,000\nDeferred inflows   —\nEnd of statement")
    table = ExtractedLineItemTable(
        statement_type="balance_sheet", scope="consolidated", entity_name="X", table_title="Statement of Net Position", currency="USD",
        unit_scale="thousands", source_page=7, columns=[TableColumn(key="c1", header="2024", **FY24)],
        rows=[TableRow(label="Total assets", value_type="amount", cells={"c1": "9,000"}),
              TableRow(label="Total liabilities", value_type="amount", cells={"c1": "4,000"}),
              TableRow(label="Net position", value_type="amount", is_total=True, sum_of_rows=[0], cells={"c1": "5,000"}),
              TableRow(label="Deferred inflows", value_type="amount", cells={"c1": "12"})],
    )
    result = ExtractionBundleResult(tables=[table])
    facts = build_facts(result).facts
    check_facts(facts, [_node(7, page, node_type="table")], [7])
    check_table_totals(result, facts, tol_rel=0.005, tol_abs=1.0)
    levels = {f.line_label: verification(f.checks, bool(f.review_reasons)) for f in facts}
    assert levels["Total liabilities"] == (1, [])
    assert levels["Total assets"][0] == 0 and "table_total:failed" in levels["Total assets"][1]  # 9,000 != 5,000
    assert levels["Deferred inflows"] == (0, ["on_page:number_only"])  # '12' is printed, not by its label
    ok = dict(facts[1].checks, table_total="passed")
    assert verification(ok) == (2, [])
    assert verification(dict(ok, currency="not_on_page"))[0] == 0
    assert verification({"reviewer": "passed"}) == (1, [])


def test_every_row_says_whose_figure_it_is_and_in_what_unit() -> None:
    from extractor.facts import verification

    fy = dict(period_kind="for_period", **FY24)
    segments = ExtractedLineItemTable(
        statement_type="income_statement", scope="segment", scope_name="Reliance Retail", entity_name="Reliance Industries Limited",
        table_title="Financial Performance", currency="INR", unit_scale="crores", source_page=7,
        columns=[TableColumn(key="c1", header="2024", **fy)],
        rows=[TableRow(label="Revenue from Operations", value_type="amount", cells={"c1": "3,28,202"})],
    )
    media = segments.model_copy(update={"scope_name": "JioStar", "scope": "other_entity", "source_page": 11})
    unnamed = segments.model_copy(update={"scope_name": None, "source_page": 9})
    unknown = segments.model_copy(update={"scope": "unknown", "scope_name": None, "source_page": 10})
    production = ExtractedLineItemTable(
        statement_type="other", scope="segment", scope_name="Oil to Chemicals", entity_name="Reliance Industries Limited",
        table_title="Production Meant for Sale (In MMT)", currency=None, unit_scale="millions", unit="tonnes",
        source_page=13, columns=[TableColumn(key="c1", header="2024", **fy)],
        rows=[TableRow(label="Gasoil", value_type="quantity", cells={"c1": "26.8"}),
              TableRow(label="Employees", value_type="count", unit="employees", cells={"c1": "4,100"})],
    )
    built = build_facts(ExtractionBundleResult(tables=[segments, media, unnamed, unknown, production]))
    by = {(f.source_page, f.line_label): f for f in built.facts}
    retail, jio = by[(7, "Revenue from Operations")], by[(11, "Revenue from Operations")]
    assert (retail.scope, retail.scope_name, retail.checks["scope"]) == ("segment", "Reliance Retail", "stated")
    doc, ent = uuid.uuid4(), uuid.uuid4()
    assert fact_key(doc, ent, None, retail) != fact_key(doc, ent, None, jio)
    assert by[(9, "Revenue from Operations")].checks["scope"] == "name_missing"
    assert by[(10, "Revenue from Operations")].checks["scope"] == "unknown"
    assert "scope:unknown" in verification(by[(10, "Revenue from Operations")].checks)[1]
    gasoil = by[(13, "Gasoil")]
    assert (gasoil.value_normalized, gasoil.unit, gasoil.currency, gasoil.checks["unit"]) == (
        Decimal("26800000.0"), "tonnes", None, "stated")
    emp = by[(13, "Employees")]
    assert (emp.value_normalized, emp.unit) == (Decimal("4100"), "employees")  # the table's scale is not a count's


def test_cells_that_print_their_own_scale_word_are_read() -> None:
    fy = dict(period_kind="for_period", **FY24)
    table = ExtractedLineItemTable(
        statement_type="other", scope="consolidated", entity_name="Reliance Industries Limited",
        table_title="Value Added Statement", currency="INR", unit_scale="units", source_page=3,
        columns=[TableColumn(key="c1", header="2024", **fy)],
        rows=[TableRow(label="Contribution to National Exchequer", value_type="amount", cells={"c1": "₹2,16,472 Crore"}),
              TableRow(label="US$ equivalent", value_type="amount", cells={"c1": "$25.3 bn"})],
    )
    built = build_facts(ExtractionBundleResult(tables=[table]))
    got = {f.line_label: (f.value_raw, f.unit_scale, f.value_normalized) for f in built.facts}
    assert got["Contribution to National Exchequer"] == (Decimal("216472"), "crores", Decimal("2164720000000"))
    assert got["US$ equivalent"][1:] == ("billions", Decimal("25300000000.0"))


def test_periods_printed_only_in_the_table_title_are_used() -> None:
    from extractor.facts import _period_from_title

    assert _period_from_title("Lease liability maturities as of September 27, 2025") == (
        date(2025, 9, 27), date(2025, 9, 27), "point_in_time")
    assert _period_from_title("Results for the year ended 31 March 2026") == (date(2025, 4, 1), date(2026, 3, 31), "year")
    assert _period_from_title("Three months ended June 30, 2025") == (date(2025, 4, 1), date(2025, 6, 30), "quarter")
    assert _period_from_title("Statutory dues not deposited as on March 31, 2026 on account of disputes") == (
        date(2026, 3, 31), date(2026, 3, 31), "point_in_time")
    assert _period_from_title("Fair value measurements of plan assets") is None
    assert _period_from_title("Changes between December 31, 2024 and December 31, 2025") is None
    table = ExtractedLineItemTable(
        statement_type="other", scope="consolidated", entity_name="Apple Inc.",
        table_title="Lease liability maturities as of September 27, 2025", currency="USD", unit_scale="millions",
        source_page=46, columns=[TableColumn(key="c1", header="Operating Leases")],
        rows=[TableRow(label="2026", value_type="amount", cells={"c1": "2,063"})],
    )
    f = build_facts(ExtractionBundleResult(tables=[table])).facts[0]
    assert (f.period_end, f.granularity, f.checks["period_source"], f.checks["period_header"]) == (
        date(2025, 9, 27), "point_in_time", "table_title", "passed")


def test_a_figure_printed_in_parentheses_beside_its_words_is_negative() -> None:
    text = "Note 14: The $2.5 million advisory fee offset (2.5) applies to Tranche A disbursements in Q1 2025."
    facts = build_facts(ExtractionBundleResult(observations=[
        _obs(metric_name="Advisory fee offset", value_raw=Decimal("2.5"), raw_display="$2.5 million",
             unit_scale="millions", currency="USD", source_page=3)])).facts
    check_facts(facts, [_node(3, text, node_type="footnote")], [3])
    assert facts[0].value_raw == Decimal("-2.5") and facts[0].checks["sign"] == "parenthesized_on_page"


def test_change_columns_whose_breakdown_is_the_change_find_their_two_periods() -> None:
    fy23 = dict(period_start=date(2022, 7, 1), period_end=date(2023, 6, 30), period_granularity="year")
    table = ExtractedLineItemTable(
        statement_type="balance_sheet", scope="fund", entity_name="CalPERS", table_title="Fiduciary Net Position",
        currency="USD", unit_scale="thousands", source_page=34,
        columns=[TableColumn(key="c1", header="LRF 2024", **FY24), TableColumn(key="c2", header="LRF 2023", **fy23),
                 TableColumn(key="c3", header="LRF Increase/(Decrease)", breakdown="Increase/(Decrease)"),
                 TableColumn(key="c4", header="JRF 2024", **FY24), TableColumn(key="c5", header="JRF 2023", **fy23),
                 TableColumn(key="c6", header="JRF Increase/(Decrease)", breakdown="Increase/(Decrease)"),
                 TableColumn(key="c7", header="Change ($ million)")],
        rows=[TableRow(label="Cash & Cash Equivalents", value_type="amount",
                       cells={"c1": "$1,201", "c2": "$1,273", "c3": "($72)", "c4": "$3,351", "c5": "$3,377", "c6": "($26)"})],
    )
    built = build_facts(ExtractionBundleResult(tables=[table]))
    assert built.issues == []
    chg = {f.column_key: f for f in built.facts if f.value_type == "change"}
    assert sorted(chg) == ["c3", "c6"] and chg["c3"].value_raw == Decimal("-72")
    assert chg["c6"].dimensions["compared_with"] == "2022-07-01..2023-06-30"


def test_a_measure_code_shared_by_schedule_rows_is_kept_a_row_name_is_not() -> None:
    q2 = dict(period_start=date(2025, 4, 1), period_end=date(2025, 6, 30), period_granularity="quarter")
    schedule = ExtractedLineItemTable(
        statement_type="other", scope="consolidated", entity_name="Apex Infra Fund II",
        table_title="Schedule of Disbursements (Continued)", currency="USD", unit_scale="millions", source_page=2,
        columns=[TableColumn(key="amt", header="Amount", **q2), TableColumn(key="p", header="Period", value_type="text")],
        rows=[TableRow(label=r, metric_code="disbursement_amount", value_type="amount", cells={"amt": v, "p": "Q2 2025"})
              for r, v in (("MetroRail Partners", "$8.0"), ("SolarGrid Holdings", "$14.5"))],
    )
    taxes = ExtractedLineItemTable(
        statement_type="other", scope="standalone", entity_name="Infosys Limited", table_title="Statutory dues",
        currency="INR", unit_scale="crores", source_page=204, columns=[TableColumn(key="a", header="Amount", **q2)],
        rows=[TableRow(label=r, metric_code="income_tax", value_type="amount", cells={"a": v})
              for r, v in (("Income Tax", "1,308"), ("Sales Tax", "1"), ("Service Tax", "267"))],
    )
    built = build_facts(ExtractionBundleResult(tables=[schedule, taxes]))
    codes = {f.line_label: f.metric_code for f in built.facts}
    assert codes["MetroRail Partners"] == codes["SolarGrid Holdings"] == "disbursement_amount"
    assert (codes["Income Tax"], codes["Sales Tax"], codes["Service Tax"]) == ("income_tax", "sales_tax", "service_tax")
    assert built.rejected_cells == []  # 'Q2 2025' in a text column is a period, not an unreadable number


def test_a_number_printed_on_one_other_bundle_page_is_cited_there_even_without_its_label() -> None:
    facts = _cells(184, ("Total liabilities", "4,911"), ("Total assets", "9,999"))
    pages = [_node(215, "Balance sheet  2025\nOther   12"), _node(216, "Other items      4,911\n184")]
    check_facts(facts, pages, [215, 216])
    moved, invented = facts
    assert moved.source_page == 216 and moved.checks["page"] == "corrected_from_184"
    assert moved.checks["on_page"] == "number_only" and moved.passed  # stored, not verified
    assert not invented.passed


def test_table_scale_is_checked_against_the_printed_units_caption() -> None:
    from extractor.facts import printed_scales

    assert printed_scales("Table 3. Summary of Receipts and Outlays [$ millions]") == {"millions"}
    assert printed_scales("Changes in Net Position (Dollars in Thousands)") == {"thousands"}
    assert printed_scales("(In ₹ crore)") == {"crores"}
    assert printed_scales("revenue grew by $5 million in the year") == set()
    fy = dict(period_kind="for_period", **FY24)
    table = ExtractedLineItemTable(
        statement_type="other", scope="consolidated", entity_name="United States Government",
        table_title="Table 3. Summary of Receipts and Outlays of the U.S. Government", currency="USD",
        unit_scale="thousands", source_page=8, columns=[TableColumn(key="c1", header="2024", **fy)],
        rows=[TableRow(label="Total Receipts", value_type="amount", cells={"c1": "11,827"})],
    )
    facts = build_facts(ExtractionBundleResult(tables=[table])).facts
    check_facts(facts, [_node(8, "Table 3. Summary of Receipts and Outlays [$ millions]\nTotal Receipts  11,827", "table")], [8])
    f = facts[0]
    assert (f.unit_scale, f.value_normalized, f.checks["scale"]) == ("millions", Decimal("11827000000"), "corrected_from_thousands")


def test_a_price_per_unit_is_never_scaled_by_the_table() -> None:
    fy = dict(period_kind="for_period", **FY24)
    table = ExtractedLineItemTable(
        statement_type="other", scope="segment", scope_name="Oil and Gas", entity_name="Reliance Industries Limited",
        table_title="Financial Performance", currency="USD", unit_scale="crores", source_page=14,
        columns=[TableColumn(key="c1", header="2024", **fy)],
        rows=[TableRow(label="CBM Gas (US$/mmbtu)", value_type="amount", cells={"c1": "9.43"}),
              TableRow(label="KG D6 Gas", value_type="amount", unit="per mmbtu", cells={"c1": "9.81"}),
              TableRow(label="Revenue", value_type="amount", cells={"c1": "23,861"})],
    )
    got = {f.line_label: (f.unit_scale, f.value_normalized) for f in build_facts(ExtractionBundleResult(tables=[table])).facts}
    assert got["CBM Gas (US$/mmbtu)"] == ("units", Decimal("9.43"))
    assert got["KG D6 Gas"] == ("units", Decimal("9.81"))
    assert got["Revenue"] == ("crores", Decimal("238610000000"))
