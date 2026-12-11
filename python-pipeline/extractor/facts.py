"""Turns a model result into candidate ledger facts and checks them, deterministically.

Table cells become facts here, in code: the model states scale and currency once per table and
period / breakdown once per column, and the number comes from the cell text itself. The
free-standing `observations` are for figures outside tables and are checked against their
own quote. Nothing here calls a model or the database.

Each fact carries a verification record (`checks`):
  quote          passed | failed | from_cell        value_raw agrees with raw_display
  page           passed | failed                    the cited page is one of the bundle's pages
  on_page        passed | failed | skipped_image_source
                                                    the printed number occurs in the parsed text
                                                    of that page (skipped where the page's only
                                                    text source is an image)
  table_total    passed | failed | not_run          a row declared as the sum of other rows ties
  formula        passed | failed | not_applicable   active formulas (filled in by the worker)
  currency       stated | not_stated | not_applicable
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable
from uuid import UUID

from extractor.schemas import NAMED_SCOPES, UNIT_MULTIPLIERS, ExtractionBundleResult

NON_SCALED_TYPES = {"per_share", "percent", "ratio", "percent_change"}
NO_CURRENCY_TYPES = {"percent", "ratio", "count", "quantity", "percent_change"}
NOT_NUMERIC_TYPES = {"date", "text"}

_MINUS = "-\u2212\u2013\u2014\u2012"
_CURRENCY_SYMBOLS = "$€£¥₹₩₽₺₫฿"
_SCALE_WORDS = {
    "thousand": "thousands", "thousands": "thousands", "k": "thousands", "000s": "thousands",
    "million": "millions", "millions": "millions", "mn": "millions", "mln": "millions", "m": "millions", "mm": "millions",
    "billion": "billions", "billions": "billions", "bn": "billions", "b": "billions",
    "trillion": "trillions", "trillions": "trillions", "tn": "trillions", "trn": "trillions",
    "lakh": "lakhs", "lakhs": "lakhs", "lac": "lakhs", "lacs": "lakhs",
    "crore": "crores", "crores": "crores", "cr": "crores",
}
# A number with optional grouping: 1,234,567 | 1,23,45,678 (Indian) | 1 234 567 | 1234.5
_NUM = (r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?"            # 1,234,567 and Indian 1,23,45,678
        r"|\d{1,3}(?:[\u00a0\u202f ]\d{3})+(?:\.\d+)?"  # 1 234 567
        r"|\d+(?:\.\d+)?|\.\d+")
_QUOTE_TOKEN_RE = re.compile(
    rf"(?P<open>\()?\s*(?P<sign>[{_MINUS}+])?\s*[{_CURRENCY_SYMBOLS}]?\s*(?:[A-Z]{{3}}\s*)?"
    rf"(?P<num>{_NUM})\s*(?P<pct>%)?\s*(?P<scale>[A-Za-z]{{1,9}}\b)?\s*(?P<close>\))?"
)
_CELL_UNITS = {"bps": "bps", "bp": "bps", "years": "years", "year": "years", "yrs": "years",
               "months": "months", "days": "days", "x": "times", "times": "times",
               "pts": "percentage points", "pp": "percentage points", "ppt": "percentage points"}
_CELL_RE = re.compile(
    rf"^\s*[{_CURRENCY_SYMBOLS}]?\s*(?P<open>\()?\s*(?P<sign1>[{_MINUS}+])?\s*[{_CURRENCY_SYMBOLS}]?\s*(?P<sign2>[{_MINUS}+])?\s*"
    rf"(?P<num>{_NUM})\s*(?P<pct>%)?\s*(?P<unit>(?:bps|bp|pts|ppt|pp|years?|yrs|months|days|x|times)\b)?"
    rf"\s*(?P<scale>(?:thousands?|millions?|mn|mln|billions?|bn|trillions?|tn|lakhs?|lacs?|crores?|cr|m|k)\b\.?)?\s*(?P<close>\))?\s*(?P<pct2>%)?\s*(?P<unit2>(?:bps|bp|pts|ppt|pp)\b)?\s*"
    rf"(?P<marker>(?:\(\w{{1,2}}\)|[*†‡§]+|\[\d+\]))?\s*$",
    re.I,
)
# A footnote reference printed as a digit right after the number, as text extraction delivers
# it: '115,4301' is 115,430 with note 1 (the last group of a grouped number has three digits).
_GLUED_MARKER_RE = re.compile(
    rf"^(?P<pre>\s*[{_CURRENCY_SYMBOLS}]?\s*\(?\s*[{_MINUS}+]?\s*[{_CURRENCY_SYMBOLS}]?\s*)"
    rf"(?P<num>\d{{1,3}}(?:,\d{{2,3}})*,\d{{3}})(?P<glued>\d{{1,2}})(?P<post>\s*%?\s*\)?\s*)$"
)
# '0.03% – 5.75%', '1-3.3', '2028 – 2035': a range, not one number
_RANGE_CELL_RE = re.compile(r"^\s*[^\d\s]{0,2}\d[\d.,]*\s*%?\s*(?:[-–—]|to)\s*[^\d\s]{0,2}\d[\d.,]*\s*%?\s*$", re.I)
# '2009-10, 2021-22, 2024-25', '2015-16 and 2021-22': fiscal years
_YEARS_CELL_RE = re.compile(
    r"^\s*(?:(?:(?:Q[1-4]|H[12]|FY|CY)\s*'?)?(?:19|20)?\d{2}(?:\s*[-–/]\s*\d{2,4})?(?:\s*(?:,|and|to|&)\s*)?)+\s*$", re.I)
# a dash with a footnote reference: '- (4)', '—*'
_NOTED_NIL_RE = re.compile(rf"^\s*[{_MINUS}]\s*(?:\(\w{{1,2}}\)|[*†‡§]+|\[\d+\])\s*$")
_SUPERSCRIPTS = "⁰¹²³⁴⁵⁶⁷⁸⁹ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻ"
_DATE_CELL_RE = re.compile(
    r"^\s*(?:\d{1,2}[-/. ](?:\d{1,2}|[A-Za-z]{3,9})[-/. ]\d{2,4}|[A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}"
    r"|\d{4}-\d{2}-\d{2}|[A-Za-z]{3,9}[- ]\d{2,4})\s*$"
)
_NIL_CELL_RE = re.compile(rf"^\s*[{_MINUS}]?\s*$|^\s*(n/?a|nil|none|nm|—|–)\s*$", re.I)
_PAGE_NUMBER_RE = re.compile(rf"(?<![\d.]){_NUM}(?![\d])")
# Without the space-grouped form: flattened page text often separates columns by one space
# ("998 857"), which the grouped form would read as one number.
_PAGE_NUMBER_NO_SPACE_RE = re.compile(r"(?<![\d.])(?:\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\d])")


@dataclass
class ParsedNumber:
    value: Decimal  # signed, as printed (no scale applied)
    magnitude: Decimal
    percent: bool = False
    scale: str | None = None  # unit scale named in the text next to the number
    unit: str | None = None  # a unit printed in the cell ('bps', 'years')
    grouped: bool = False  # printed with thousands separators
    marker: str | None = None  # footnote marker printed with the number


@dataclass
class CellReading:
    """What a table cell says. Exactly one of number / skip / reject is set: a number, a cell
    left out on purpose (blank, dash, text, date), or a cell with digits that could not be read
    as one number with confidence (kept as rejected with the reason)."""

    number: ParsedNumber | None = None
    skip: str | None = None
    reject: str | None = None
    note: str | None = None  # how the reading was obtained, when not plain


def _to_decimal(num: str) -> Decimal | None:
    try:
        return Decimal(re.sub(r"[,\u00a0\u202f ]", "", num))
    except InvalidOperation:
        return None


def parse_quote(text: str | None) -> list[ParsedNumber]:
    """Every number in a quote such as '$952 million', '(1,237)', '−6.1', '3,30,943',
    '12.5%', '₹2.78 trillion', '15 mn', with its sign and any scale word next to it."""
    if not text:
        return []
    t = unicodedata.normalize("NFKC", text).replace("\u2212", "-")
    out: list[ParsedNumber] = []
    for m in _QUOTE_TOKEN_RE.finditer(t):
        mag = _to_decimal(m.group("num"))
        if mag is None:
            continue
        sign = m.group("sign")
        negative = bool(m.group("open") and m.group("close")) or bool(sign and sign in _MINUS)
        scale_word = (m.group("scale") or "").lower()
        scale = _SCALE_WORDS.get(scale_word)
        out.append(ParsedNumber(value=-mag if negative else mag, magnitude=mag,
                                percent=bool(m.group("pct")), scale=scale))
    return out


def _match_cell(t: str) -> ParsedNumber | None:
    m = _CELL_RE.match(t)
    if not m or bool(m.group("open")) != bool(m.group("close")):
        return None
    mag = _to_decimal(m.group("num"))
    if mag is None:
        return None
    sign = (m.group("sign1") or "") + (m.group("sign2") or "")
    negative = bool(m.group("open")) or any(c in _MINUS for c in sign)
    unit = _CELL_UNITS.get((m.group("unit") or m.group("unit2") or "").lower())
    marker = (m.group("marker") or "").strip("()[] ") or None
    scale = _SCALE_WORDS.get((m.group("scale") or "").lower().rstrip("."))
    return ParsedNumber(value=-mag if negative else mag, magnitude=mag, percent=bool(m.group("pct") or m.group("pct2")),
                        unit=unit, grouped="," in m.group("num"), marker=marker, scale=scale)


def read_cell(text: str | None) -> CellReading:
    """Reads a table cell holding one number: currency symbol, parentheses, sign, percent, a
    unit such as 'bps', and footnote markers, including markers that text extraction runs into
    the digits ('$0²' or '$02' is 0 with note 2; '115,4301' is 115,430 with note 1)."""
    if text is None:
        return CellReading(skip="blank")
    markers = [c for c in text if c in _SUPERSCRIPTS]
    raw = "".join(c for c in text if c not in _SUPERSCRIPTS)
    t = unicodedata.normalize("NFKC", raw).replace("\u2212", "-").strip()
    t = re.sub(r"^\(\s*-\s*\)\s*", "-", t)  # '(-) 1,234' is a negative number (Indian statements)
    t = re.sub(r"(?<=\d)\.(?=\s*\)?\s*$)", "", t)  # '1,234.' as printed on forms: no decimals follow
    t = re.sub(r"(?<=\d,)\s+(?=\d{3})", "", t)  # '9, 999,999': a stray space after a separator
    if not t or _NIL_CELL_RE.match(t) or _NOTED_NIL_RE.match(t):
        return CellReading(skip="blank")
    sup = unicodedata.normalize("NFKC", "".join(markers)) or None
    p = _match_cell(t)
    if p is not None:
        num = re.sub(r"[^\d.,]", "", _CELL_RE.match(t).group("num"))
        if len(num) > 1 and num.startswith("0") and not num.startswith("0.") and "," not in num:
            # '$02': a zero with its footnote number run into it
            return CellReading(number=ParsedNumber(value=Decimal(0), magnitude=Decimal(0), percent=p.percent,
                                                   marker=num[1:]), note="footnote_marker_split")
        if sup:
            p.marker = sup
        return CellReading(number=p, note="footnote_marker_split" if sup else None)
    g = _GLUED_MARKER_RE.match(t)
    if g:
        p = _match_cell(g.group("pre") + g.group("num") + g.group("post"))
        if p is not None:
            p.marker = g.group("glued")
            return CellReading(number=p, note="footnote_marker_split")
    if not re.search(r"\d", t):
        return CellReading(skip="text")
    if _DATE_CELL_RE.match(t):
        return CellReading(skip="date")
    if _YEARS_CELL_RE.match(t):
        return CellReading(skip="date")
    if _RANGE_CELL_RE.match(t):
        return CellReading(skip="range")
    if len(re.findall(r"[A-Za-z]{2,}", t)) >= 2 or re.search(r"[A-Za-z]{4,}", t):
        # words with a number in them ('The Income Tax Act, 1961', '1.00000 On Track'): text
        return CellReading(skip="text")
    return CellReading(reject="cell holds digits that are not one number: " + repr(text))


def parse_cell(text: str | None) -> ParsedNumber | None:
    """The number in a table cell, or None (see read_cell)."""
    return read_cell(text).number


def _ungrouped_in_grouped_column(readings: list[ParsedNumber]) -> set[int]:
    """Indices of cells printed without thousands separators in a column whose other large
    numbers all have them: '1154301' among '95,669' and '102,624' is more likely a number with a
    footnote marker run into it than a number ten times larger."""
    large = [(i, p) for i, p in enumerate(readings) if p.magnitude >= 1000]
    grouped = [i for i, p in large if p.grouped]
    plain = [i for i, p in large if not p.grouped and p.magnitude == p.magnitude.to_integral_value()
             and p.magnitude >= 10000]
    if len(grouped) >= 2 and plain and all(p.grouped or i in plain for i, p in large):
        return set(plain)
    return set()


def normalize_label(text: str | None) -> str:
    t = unicodedata.normalize("NFKC", text or "").casefold()
    t = re.sub(r"\(\s*\d{1,2}\s*\)|\[\d+\]|[*†‡§]", " ", t)  # footnote markers
    t = re.sub(r"[^\w%]+", " ", t)
    return " ".join(t.split())


@dataclass
class Issue:
    """Something about a bundle's result as a whole. `cls` names the kind (used to count what
    caused retries); str() is the message the model is shown when the bundle is retried."""

    cls: str
    text: str

    def __str__(self) -> str:
        return self.text


@dataclass
class BuildResult:
    facts: list["CandidateFact"]
    # problems a retry can fix (cells that could not become facts without guessing)
    issues: list[Issue] = field(default_factory=list)
    # deliberate omissions, recorded and counted but never a reason to retry
    notes: list[Issue] = field(default_factory=list)
    # cells holding digits that could not be read with confidence: recorded as rejected
    rejected_cells: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class CandidateFact:
    origin: str  # table_cell | observation
    entity_name: str
    entity_type: str
    metric_name: str
    metric_code: str
    category: str
    line_label: str
    value_type: str
    value_raw: Decimal
    unit_scale: str
    value_normalized: Decimal
    currency: str | None
    period_label: str | None
    period_start: date
    period_end: date
    granularity: str
    source_page: int
    raw_display: str
    counterparty_name: str | None = None
    counterparty_type: str | None = None
    dimensions: dict[str, str] = field(default_factory=dict)
    scope: str | None = None
    scope_name: str | None = None
    unit: str | None = None
    statement_section: str | None = None
    footnote_refs: list[str] = field(default_factory=list)
    table_title: str | None = None
    column_header: str | None = None
    display_label: str | None = None
    table_index: int | None = None
    row_index: int | None = None
    column_key: str | None = None
    checks: dict[str, Any] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)
    failure_classes: list[str] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)

    def fail(self, cls: str, message: str) -> None:
        """A check this fact failed: it is not stored, and the bundle is retried with `message`."""
        self.failures.append(message)
        self.failure_classes.append(cls)

    def flag(self, reason: str) -> None:
        """Stored, but marked for review with `reason` (never a reason to retry)."""
        if reason not in self.review_reasons:
            self.review_reasons.append(reason)

    def describe(self) -> str:
        where = (f"table {self.table_index} row {self.row_index} '{self.line_label}' column {self.column_key}"
                 if self.origin == "table_cell" else f"observation '{self.metric_name}'")
        return f"{where} = {self.raw_display!r} (page {self.source_page}, {self.period_start}..{self.period_end})"

    @property
    def passed(self) -> bool:
        return not self.failures

    def identity_parts(self) -> dict[str, Any]:
        """What identifies the fact within one document, before entity ids are known."""
        return {
            # documents often say which fund or segment a table is for only in its title
            "table": normalize_label(self.table_title) if self.origin == "table_cell" else "",
            "label": normalize_label(self.line_label),
            "dimensions": {k: normalize_label(v) for k, v in sorted(self.dimensions.items()) if v},
            "scope": self.scope or "",
            "scope_name": normalize_label(self.scope_name),
            "period": [self.period_start.isoformat(), self.period_end.isoformat(), self.granularity],
            "value_type": self.value_type,
            "unit": self.unit or "",
        }

    def printed_parts(self) -> dict[str, Any]:
        """Where the number is printed: page, row (label and heading), column (header and
        breakdown), period end and value. Two readings of the same cell agree on these even when
        they disagree on the table's title, the scope, the currency or whether the period is a
        span or an instant; such a pair is one cell, stored once."""
        parts: dict[str, Any] = {
            "page": self.source_page,
            "label": normalize_label(self.line_label),
            "group": normalize_label(self.dimensions.get("group")),
            "row": normalize_label(self.dimensions.get("row")),
            "header": normalize_label(self.column_header),
            "column": normalize_label(self.dimensions.get("column")),
            "compared_with": self.dimensions.get("compared_with") or "",
            "period_end": self.period_end.isoformat(),
            "value": str(self.value_normalized.normalize()),
            "counterparty": normalize_label(self.counterparty_name),
        }
        if self.origin == "observation":
            parts["period_start"] = self.period_start.isoformat()
        return parts


def fact_key(doc_id: UUID, entity_id: UUID, counterparty_id: UUID | None, fact: CandidateFact) -> str:
    parts = {"doc": str(doc_id), "entity": str(entity_id), "counterparty": str(counterparty_id or ""),
             **fact.identity_parts()}
    return "v2:" + hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()


def printed_key(doc_id: UUID, fact: CandidateFact) -> str:
    parts = {"doc": str(doc_id), **fact.printed_parts()}
    return "p1:" + hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()


def table_key(doc_id: UUID, table: Any) -> str:
    parts = {
        "doc": str(doc_id),
        "page": table.source_page,
        "title": normalize_label(table.table_title),
        "columns": [[c.key, normalize_label(c.header)] for c in table.columns],
        "rows": [[normalize_label(r.label), sorted(r.cells.items())] for r in table.rows],
    }
    return "v1:" + hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _code(raw: str | None, fallback: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", (raw or "").strip().lower()).strip("_")
    if cleaned:
        return cleaned
    cleaned = re.sub(r"[^a-z0-9]+", "_", fallback.strip().lower()).strip("_")
    return cleaned or "custom_metric"


_CHANGE_HEADER_RE = re.compile(
    r"increase\s*/?\s*\(?\s*decrease|decrease\s*/?\s*\(?\s*increase|\by-?o-?y\b|^\W*change\s+from\b"
    r"|^\W*[$%£€¥₹]?\s*(?:change|variance|growth)s?\b|\byoy\b|\bvs\.?(?=\s|$)|\bversus\b",
    re.I,
)
# a row that is only a change heading ('Increase/(Decrease)'), not a line item such as
# 'Increase (decrease) in net position'
_CHANGE_ROW_RE = re.compile(
    r"^\W*(?:(?:net\s+)?(?:increase|decrease)\s*/?\s*\(?\s*(?:increase|decrease)?\s*\)?|change|variance|y-?o-?y(?:\s+change)?)\W*$",
    re.I,
)


@dataclass
class ChangeColumn:
    """A column of changes between two periods, stored as such: the period is the later one,
    and `compared_with` the earlier."""

    current: Any
    prior: Any


def _is_change_header(header: str | None, breakdown: str | None = None) -> bool:
    return bool(_CHANGE_HEADER_RE.search(header or "") or _CHANGE_HEADER_RE.search(breakdown or ""))


def _sibling_key(c: Any) -> tuple[str, str, Any, Any]:
    """What a column is for apart from its period and whether it is a change: the scope name, a
    breakdown that is not the change itself, and the header's remaining words ('LRF 2024', 'LRF
    2023' and 'LRF Increase/(Decrease)' are one group)."""
    breakdown = "" if _is_change_header(c.breakdown) else normalize_label(c.breakdown)
    header = _CHANGE_HEADER_RE.sub(" ", c.header or "")
    header = re.sub(r"(?i)\b(?:increase|decrease|change|growth|variance|y-?o-?y)\b|[()%$/]", " ", header)
    return (normalize_label(getattr(c, "scope_name", None)), breakdown or _header_residue(header, None),
            c.entity_name, c.scope)


def _column_plans(table: Any) -> tuple[dict[str, str | None], dict[str, ChangeColumn | None]]:
    """The `column` dimension per column key, and the change columns.

    A column is identified by its period, breakdown, entity, scope and value type. When two
    columns of one table agree on all of those (990-PF columns (a)-(d), "Net sales | Operating
    income", "Organic sales | Acquisitions"), their headers are what tells them apart, so the
    header joins the identity.

    One rule for change columns ("Increase/(Decrease)", "Y-o-Y Change", "% change"), wherever
    they are: a change is never stored as the level of a single period. It is stored as a change
    when the two periods it compares can be told from the table: the column's siblings (same
    breakdown, entity and scope) carry exactly two periods; the change is for the later and is
    compared with the earlier. Otherwise it is not stored (value None in the second mapping)."""
    dims: dict[str, str | None] = {c.key: c.breakdown for c in table.columns}
    numeric = [c for c in table.columns if c.value_type not in NOT_NUMERIC_TYPES]
    change_keys = {c.key for c in numeric if _is_change_header(c.header, c.breakdown)}
    changes: dict[str, ChangeColumn | None] = {}
    for c in numeric:
        if c.key not in change_keys:
            continue
        siblings = [o for o in numeric if o.key not in change_keys and _sibling_key(o) == _sibling_key(c)
                    and o.period_start and o.period_end and o.period_granularity]
        periods = {(o.period_start, o.period_end): o for o in siblings}
        if len(periods) == 2:
            prior, current = sorted(periods.values(), key=lambda o: (o.period_end, o.period_start))
            changes[c.key] = ChangeColumn(current=current, prior=prior)
            dims[c.key] = f"{c.breakdown} · {c.header.strip()}" if c.breakdown else c.header.strip()
        else:
            changes[c.key] = None
    groups: dict[tuple, list[Any]] = {}
    for c in numeric:
        if c.key in change_keys:
            continue
        ident = (c.period_start, c.period_end, c.period_granularity, c.breakdown, c.entity_name, c.scope, c.value_type)
        groups.setdefault(ident, []).append(c)
    for members in groups.values():
        if len(members) < 2:
            continue
        for c in members:
            if _header_residue(c.header, c.breakdown):
                header = c.header.strip()
                dims[c.key] = f"{c.breakdown} · {header}" if c.breakdown else header
    return dims, changes


_PERIOD_WORD_RE = re.compile(
    r"^(?:fy|fiscal|year|years|ended|ending|as|at|of|the|for|q[1-4]|h[12]|\d+|"
    r"jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|january|february|march|april|june|july|"
    r"august|september|october|november|december)$"
)


def _header_residue(header: str | None, breakdown: str | None) -> str:
    """What a column header says beyond its breakdown and its period."""
    skip = set(normalize_label(breakdown).split())
    words = [w for w in normalize_label(header).split() if w not in skip and not _PERIOD_WORD_RE.match(w)]
    return " ".join(words)


def _scale_and_currency(value_type: str, row_scale: str | None, col_or_table_scale: str,
                        row_currency: str | None, table_currency: str | None) -> tuple[str, str | None]:
    if value_type in NON_SCALED_TYPES:
        scale = "units"
    elif value_type in ("count", "quantity"):
        scale = row_scale or "units"  # the table's money scale does not apply to counts
    else:
        scale = row_scale or col_or_table_scale
    currency = None if value_type in NO_CURRENCY_TYPES else (row_currency or table_currency)
    return scale, (currency.upper() if currency else None)


@dataclass
class BuildContext:
    """What the bundle knows beyond the model's answer."""

    # page -> earlier pages whose table the parser says continues on this page (CONTINUES_TABLE)
    continued_from: dict[int, list[int]] = field(default_factory=dict)


def build_facts(result: ExtractionBundleResult, context: BuildContext | None = None) -> BuildResult:
    """Candidate facts from table cells and free-standing observations, plus bundle-level
    issues (cells that could not be turned into a fact without guessing) and notes (cells left
    out on purpose)."""
    facts: list[CandidateFact] = []
    issues: list[Issue] = []
    notes: list[Issue] = []
    rejected_cells: list[dict[str, Any]] = []

    context = context or BuildContext()
    for t_idx, table in enumerate(result.tables):
        first_fact = len(facts)
        cols = {c.key: c for c in table.columns}
        inherited = _inherited_periods(result.tables, t_idx, context)
        readings = _read_table_cells(table)
        skipped: dict[str, int] = {}
        unknown_keys = {k for r in table.rows for k in r.cells} - set(cols)
        if unknown_keys:
            issues.append(Issue("undefined_columns", f"table {t_idx} '{table.table_title}': cells reference undefined columns {sorted(unknown_keys)}"))
        column_dim, change_columns = _column_plans(table)
        for key, plan in sorted(change_columns.items()):
            if plan is None:
                notes.append(Issue("change_column", f"table {t_idx} '{table.table_title}' column '{cols[key].header}': "
                                   f"a change between periods whose two periods the table does not show; not stored"))
        for r_idx, row in enumerate(table.rows):
            if _is_placeholder_label(row.label):
                for key, text in row.cells.items():
                    if key in cols and readings[(r_idx, key)].number is not None:
                        rejected_cells.append({
                            "table_title": table.table_title, "line_label": row.label, "column_header": cols[key].header,
                            "cell_text": text, "source_page": row.source_page or table.source_page,
                            "reason": "row has no label on the page; a number without a label is not stored",
                        })
                continue
            if _CHANGE_ROW_RE.match(row.label or ""):
                if any(_has_digit(t) for t in row.cells.values()):
                    notes.append(Issue("change_row", f"table {t_idx} '{table.table_title}' row '{row.label}': a change "
                                       f"between periods given as a row; not stored"))
                continue
            for key, text in row.cells.items():
                col = cols.get(key)
                if col is None or (key in change_columns and change_columns[key] is None):
                    continue
                change = change_columns.get(key)
                value_type = col.value_type or row.value_type
                if value_type in NOT_NUMERIC_TYPES:
                    skipped[value_type] = skipped.get(value_type, 0) + 1
                    continue
                reading = readings[(r_idx, key)]
                if reading.reject:
                    rejected_cells.append({
                        "table_title": table.table_title, "line_label": row.label, "column_header": col.header,
                        "cell_text": text, "source_page": row.source_page or table.source_page, "reason": reading.reject,
                    })
                    continue
                if reading.number is None:
                    if reading.skip in ("text", "date", "range"):
                        skipped[reading.skip] = skipped.get(reading.skip, 0) + 1
                    continue
                parsed = reading.number
                period = _cell_period(table, row, change.current if change else col, inherited)
                if period is None:
                    issues.append(Issue("no_period", f"table {t_idx} '{table.table_title}' row '{row.label}' column "
                                        f"'{col.header}': no period stated for this cell; not stored"))
                    continue
                p_start, p_end, gran, period_source = period
                header_check = _period_header_check(table, row, change.current if change else col, period_source)
                scope, scope_name = _scope_of(table, row, col)
                row_scale = row.unit_scale
                if value_type == "quantity" and not row_scale and (table.unit or col.unit) and not table.currency:
                    row_scale = table.unit_scale  # a table of quantities states their scale on the table
                scale_source = "row" if row.unit_scale else "table"
                if parsed.scale and value_type not in NON_SCALED_TYPES:
                    row_scale = parsed.scale  # '₹2,16,472 Crore': the cell prints its own scale
                    scale_source = "cell"
                per_unit = _is_per_unit(row.unit or col.unit or table.unit, row.label)
                if per_unit and value_type == "amount":
                    row_scale, scale_source = "units", "per_unit"  # a price per mmbtu is never in crores
                scale, currency = _scale_and_currency(value_type, row_scale, table.unit_scale,
                                                      row.currency, table.currency)
                if parsed.percent and value_type not in ("percent", "ratio"):
                    value_type = "percent"
                    scale, currency = "units", None
                elif parsed.unit:
                    # '1.2x', '(40 bps)', '5.7 years': the cell names its unit; never scaled, no currency
                    value_type = "ratio" if parsed.unit in ("times", "bps", "percentage points") else "count"
                    scale, currency = "units", None
                dims = {}
                if change:
                    value_type = "percent_change" if value_type == "percent" else "change"
                    dims["compared_with"] = f"{change.prior.period_start.isoformat()}..{change.prior.period_end.isoformat()}"
                if column_dim.get(key):
                    dims["column"] = column_dim[key]
                if row.breakdown:
                    dims["row"] = row.breakdown
                if row.group:
                    dims["group"] = row.group
                facts.append(CandidateFact(
                    origin="table_cell",
                    entity_name=col.entity_name or table.entity_name,
                    entity_type=_entity_type_for(result, col.entity_name or table.entity_name),
                    metric_name=row.label,
                    metric_code=_code(row.metric_code, row.label),
                    category="table_line_item",
                    line_label=row.label,
                    value_type=value_type,
                    value_raw=parsed.value,
                    unit_scale=scale,
                    value_normalized=parsed.value * UNIT_MULTIPLIERS[scale],
                    currency=currency,
                    period_label=row.period_label or col.period_label or col.header,
                    period_start=min(p_start, p_end),
                    period_end=max(p_start, p_end),
                    granularity=gran,
                    source_page=row.source_page or table.source_page,
                    raw_display=text,
                    counterparty_name=row.counterparty_name,
                    counterparty_type="recipient" if row.counterparty_name else None,
                    dimensions=dims,
                    scope=scope,
                    scope_name=scope_name,
                    statement_section=table.statement_section or table.table_title,
                    footnote_refs=list(row.footnote_refs),
                    table_title=table.table_title,
                    table_index=t_idx,
                    row_index=r_idx,
                    column_key=key,
                    checks={"quote": "from_cell", "period_source": period_source, "period_header": header_check[0],
                            "scale_source": scale_source if value_type not in NON_SCALED_TYPES else "not_scaled",
                            **({"cell": reading.note} if reading.note else {})},
                    unit=parsed.unit or row.unit or col.unit or table.unit,
                ))
                _settle_scope_and_unit(facts[-1])
                facts[-1].column_header = col.header
                if parsed.marker:
                    facts[-1].footnote_refs.append(parsed.marker)
                if header_check[0] == "failed":
                    facts[-1].fail("period_header", header_check[1])
        settle_metric_codes(facts[first_fact:], table, table.rows)
        if skipped:
            notes.append(Issue("text_or_date_cells", f"table {t_idx} '{table.table_title}': left out "
                               + ", ".join(f"{n} {k} cells" for k, n in sorted(skipped.items()))))

    for obs in result.observations:
        if obs.value_type in NOT_NUMERIC_TYPES:
            continue
        scale, currency = _scale_and_currency(obs.value_type, obs.unit_scale, obs.unit_scale, obs.currency, None)
        dims = {"breakdown": obs.breakdown} if obs.breakdown else {}
        facts.append(CandidateFact(
            origin="observation",
            entity_name=obs.entity_name,
            entity_type=obs.entity_type,
            metric_name=obs.metric_name,
            metric_code=_code(obs.suggested_canonical_code, obs.metric_name),
            category=obs.category,
            line_label=obs.metric_name,
            value_type=obs.value_type,
            value_raw=obs.value_raw,
            unit_scale=scale,
            value_normalized=obs.value_raw * UNIT_MULTIPLIERS[scale],
            currency=currency,
            period_label=obs.period_label_raw,
            period_start=min(obs.period_start, obs.period_end),
            period_end=max(obs.period_start, obs.period_end),
            granularity=obs.period_granularity,
            source_page=obs.source_page,
            raw_display=obs.raw_display,
            counterparty_name=obs.counterparty_name,
            counterparty_type=obs.counterparty_type,
            dimensions=dims,
            scope=obs.scope,
            scope_name=obs.scope_name,
            unit=obs.unit,
            statement_section=obs.statement_section,
            footnote_refs=list(obs.footnote_refs),
        ))
        _settle_scope_and_unit(facts[-1])
        # unit_scale stated by the model for a non-scaled type is ignored; record it
        if obs.value_type in NON_SCALED_TYPES and obs.unit_scale != "units":
            facts[-1].checks["scale_note"] = f"model said {obs.unit_scale}; {obs.value_type} is not scaled"

    settle_metric_codes([f for f in facts if f.origin == "observation"], None, None)
    for f in facts:
        f.display_label = display_label(f.line_label, f.dimensions.get("group"), f.table_title)
        f.checks.setdefault("currency", "not_applicable" if f.value_type in NO_CURRENCY_TYPES
                            else ("stated" if f.currency else "not_stated"))
    return BuildResult(facts=facts, issues=issues, notes=notes, rejected_cells=rejected_cells)


_CONTINUED_RE = re.compile(r"\(?\s*(?:continued|contd\.?|cont['’]d|cont\.)\s*\)?", re.I)
_BEGIN_ROW_RE = re.compile(
    r"\b(?:beginning of (?:the )?(?:year|period|month|quarter)|opening balance|balance at (?:the )?(?:beginning|start)"
    r"|at (?:the )?(?:beginning|start) of (?:the )?(?:year|period))\b", re.I)
_END_ROW_RE = re.compile(
    r"\b(?:end of (?:the )?(?:year|period|month|quarter)|closing balance|balance at (?:the )?end"
    r"|at (?:the )?end of (?:the )?(?:year|period))\b", re.I)
_BALANCE_DATE_ROW_RE = re.compile(r"^\W*(?:balance|balances|as at|as of|at)\b", re.I)


def _title_key(title: str | None) -> str:
    return normalize_label(_CONTINUED_RE.sub(" ", title or ""))


def _inherited_periods(tables: list[Any], t_idx: int, context: BuildContext) -> dict[str, tuple[Any, int]]:
    """Periods for columns of a continued table that does not repeat them, taken from the
    same table's earlier part in this bundle: a table with the same title (ignoring
    '(continued)'), or one on a page the parser links to this page as continuing a table.
    Columns are matched by header, or by position when both parts have as many columns.
    Nothing is inherited from a table that is not the same table."""
    table = tables[t_idx]
    missing = [c for c in table.columns if c.value_type not in NOT_NUMERIC_TYPES
               and not (c.period_start and c.period_end and c.period_granularity)]
    if not missing:
        return {}
    linked_pages = set(context.continued_from.get(table.source_page, []))
    out: dict[str, tuple[Any, int]] = {}
    for donor in reversed(tables[:t_idx]):
        if donor.source_page > table.source_page:
            continue
        if _title_key(donor.table_title) != _title_key(table.table_title) and donor.source_page not in linked_pages:
            continue
        dated = [c for c in donor.columns if c.value_type not in NOT_NUMERIC_TYPES
                 and c.period_start and c.period_end and c.period_granularity]
        if not dated:
            continue
        by_header = {normalize_label(c.header): c for c in dated}
        own = [c for c in table.columns if c.value_type not in NOT_NUMERIC_TYPES]
        for c in missing:
            match = by_header.get(normalize_label(c.header))
            if match is None and len(own) == len(dated):
                match = dated[own.index(c)]
            if match is not None:
                out[c.key] = (match, donor.source_page)
        if out:
            return out
    return out


def _cell_period(table: Any, row: Any, col: Any, inherited: dict[str, tuple[Any, int]]
                 ) -> tuple[date, date, str, str] | None:
    """The period of one cell, and where it came from.

    Row periods (schedules) win over column periods; a column of a continued table that does
    not state its period inherits it from the table's earlier part. Then balances are made
    instants: every cell of a balance sheet, every column the model marks as_at, a row such as
    'Beginning of Year' (an instant the day before the period starts), 'End of Year' (an instant
    at its end), and 'Balance, 31 December 2025' (an instant at the printed date)."""
    source = "row" if (row.period_start and row.period_end and row.period_granularity) else "column"
    if source == "row":
        start, end, gran = row.period_start, row.period_end, row.period_granularity
    elif col.period_start and col.period_end and col.period_granularity:
        start, end, gran = col.period_start, col.period_end, col.period_granularity
    elif col.key in inherited:
        donor, page = inherited[col.key]
        start, end, gran = donor.period_start, donor.period_end, donor.period_granularity
        source = f"inherited_from_page_{page}"
    elif (titled := _period_from_title(table.table_title)) is not None:
        start, end, gran = titled
        source = "table_title"
    else:
        return None
    start, end = min(start, end), max(start, end)
    label = row.label or ""
    if gran != "point_in_time" or start != end:
        if _BEGIN_ROW_RE.search(label):
            d = start - timedelta(days=1)
            return d, d, "point_in_time", source + ":opening_balance"
        if _END_ROW_RE.search(label):
            return end, end, "point_in_time", source + ":closing_balance"
        if _BALANCE_DATE_ROW_RE.search(label):
            printed = _date_in(label)
            if printed is not None:
                return printed, printed, "point_in_time", source + ":balance_row_date"
        if getattr(table, "statement_type", None) == "balance_sheet" or getattr(col, "period_kind", None) == "as_at":
            return end, end, "point_in_time", source + ":as_at"
    return start, end, gran, source


_YEAR_RANGE_RE = re.compile(r"\b((?:19|20)\d{2})\s*[-–/]\s*(\d{2}|(?:19|20)\d{2})\b")
_FY_RE = re.compile(r"\b(?:FY|F\.Y\.|fiscal(?:\s+year)?)\s*'?((?:19|20)?\d{2})\b", re.I)
_YEAR_RE = re.compile(r"(?<![\d,.])((?:19|20)\d{2})(?![\d,.])")


def period_evidence(text: str | None) -> tuple[set[date], set[int], bool]:
    """What a header says about a period: the full dates it prints, the years it names (a
    range '2024-25' or 'FY 2025-26' names its end year), and whether it uses fiscal-year words
    (some issuers name a fiscal year after the calendar year it starts in)."""
    t = text or ""
    dates: set[date] = set()
    for rx, order in ((_DATE_DMY_RE, "dmy"), (_DATE_MDY_RE, "mdy")):
        for m in rx.finditer(t):
            mon = _MONTHS.get((m.group(2) if order == "dmy" else m.group(1))[:3].lower())
            day = int(m.group(1) if order == "dmy" else m.group(2))
            if mon:
                try:
                    dates.add(date(int(m.group(3)), mon, day))
                except ValueError:
                    pass
    for m in _DATE_ISO_RE.finditer(t):
        try:
            dates.add(date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            pass
    years: set[int] = set()
    rest = t
    for m in _YEAR_RANGE_RE.finditer(t):
        a, b = int(m.group(1)), m.group(2)
        end = int(b) if len(b) == 4 else (a // 100) * 100 + int(b)
        if 0 < end - a <= 1:
            years.add(end)
            rest = rest.replace(m.group(0), " ")
    fiscal = False
    for m in _FY_RE.finditer(rest):
        y = m.group(1)
        years.add(int(y) if len(y) == 4 else 2000 + int(y))
        fiscal = True
    years.update(int(y) for y in _YEAR_RE.findall(rest))
    years.update(d.year for d in dates)
    return dates, years, fiscal


_PART_OF_YEAR_RE = re.compile(r"\bQ[1-4]\b|\bH[12]\b|\b(?:9|nine|6|six|3|three)\s*M\b|quarter|half|months", re.I)


def _period_header_check(table: Any, row: Any, col: Any, period_source: str) -> tuple[str, str]:
    """Does the period given to a cell agree with the header it sits under? A header that names
    2024 cannot carry a period ending in 2025; a header that prints a date must carry that date.
    Checked against the column's (or a schedule row's) own period, before balance rows are made
    instants. Returns (passed | failed | not_stated, message)."""
    if period_source.startswith("table_title"):
        return "passed", ""  # the period was read from the title that prints it
    if period_source.startswith("row"):
        texts = [row.label] + [t for k, t in row.cells.items() if read_cell(t).number is None]
        end = row.period_end
    else:
        texts = [col.header]
        end = col.period_end
        if end is None and period_source.startswith("inherited"):
            return "not_stated", ""
    if end is None:
        return "not_stated", ""
    dates, years, fiscal = period_evidence(" ".join(t or "" for t in texts))
    if not dates and not years:
        return "not_stated", ""
    if dates:
        if end in dates:
            return "passed", ""
        return "failed", (f"column '{col.header}' prints {', '.join(sorted(d.isoformat() for d in dates))} but its "
                          f"period ends {end.isoformat()}")
    allowed = set(years)
    if fiscal:
        allowed |= {y + 1 for y in years}  # a fiscal year named after the year it starts in
        if _PART_OF_YEAR_RE.search(" ".join(t or "" for t in texts)):
            allowed |= {y - 1 for y in years}  # 'Q3 FY26' ends in 2025: a part of a fiscal year ending in 2026
    if end.year in allowed:
        return "passed", ""
    return "failed", (f"column '{col.header}' names {', '.join(str(y) for y in sorted(years))} but its period ends "
                      f"{end.isoformat()}")


_TITLE_SPAN_RE = re.compile(
    r"\b(?:(?P<n>three|six|nine|twelve)\s+months|(?P<fy>fiscal\s+)?years?|quarter|half[- ]year)\s+ended\b", re.I)
_TITLE_AT_RE = re.compile(r"\b(?:as\s+(?:of|at|on)|at)\b", re.I)


def _period_from_title(title: str | None) -> tuple[date, date, str] | None:
    """A period the table title prints, for columns that state none: 'as of September 27, 2025'
    is an instant at that date; 'year ended 31 March 2026' a year ending then, 'three/six months
    ended' a quarter / half year. Only a title naming exactly one date counts."""
    t = title or ""
    end = _date_in(t)
    if end is None:
        return None
    span = _TITLE_SPAN_RE.search(t)
    if span:
        months = {"three": 3, "six": 6, "nine": 9, "twelve": 12}.get((span.group("n") or "").lower())
        if months is None:
            word = span.group(0).lower()
            months = 3 if "quarter" in word else 6 if "half" in word else 12
        if months == 9:
            return None
        start_month = (end.month - months) % 12 + 1
        start_year = end.year - (1 if start_month > end.month else 0)
        start = date(start_year, start_month, 1) if end.day >= 28 else end - timedelta(days=round(months * 30.44) - 1)
        gran = {3: "quarter", 6: "half_year", 12: "year"}[months]
        return start, end, gran
    if _TITLE_AT_RE.search(t):
        return end, end, "point_in_time"
    return None


_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
_DATE_DMY_RE = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9})\.?,?\s+((?:19|20)\d{2})\b")
_DATE_MDY_RE = re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+((?:19|20)\d{2})\b")
_DATE_ISO_RE = re.compile(r"\b((?:19|20)\d{2})-(\d{2})-(\d{2})\b")


def _date_in(text: str) -> date | None:
    """The one date printed in `text` ('31 December 2025', 'March 31, 2025', '2025-03-31')."""
    found: set[date] = set()
    for m in _DATE_DMY_RE.finditer(text):
        mon = _MONTHS.get(m.group(2)[:3].lower())
        if mon:
            try:
                found.add(date(int(m.group(3)), mon, int(m.group(1))))
            except ValueError:
                pass
    for m in _DATE_MDY_RE.finditer(text):
        mon = _MONTHS.get(m.group(1)[:3].lower())
        if mon:
            try:
                found.add(date(int(m.group(3)), mon, int(m.group(2))))
            except ValueError:
                pass
    for m in _DATE_ISO_RE.finditer(text):
        try:
            found.add(date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            pass
    return found.pop() if len(found) == 1 else None


_PLACEHOLDER_LABELS = {"", "unlabeled line item", "unlabelled line item", "unlabeled", "unlabelled", "line item",
                       "item", "n a", "na", "none", "unknown", "row"}
_GENERIC_LABELS = {"other", "others", "total", "totals", "subtotal", "sub total", "net", "balance", "amount",
                   "value", "of which", "less", "add", "memo", "all other", "other net", "others net", "total net"}


def _is_placeholder_label(label: str | None) -> bool:
    return normalize_label(label) in _PLACEHOLDER_LABELS


def display_label(label: str | None, group: str | None, table_title: str | None) -> str:
    """How a row names itself: the label printed on the page, with the heading it sits under
    (or the table title) when the label alone does not identify it ('Other', 'Total')."""
    label = (label or "").strip()
    if normalize_label(label) in _GENERIC_LABELS or len(normalize_label(label)) <= 2:
        context = (group or table_title or "").strip()
        if context and normalize_label(context) != normalize_label(label):
            return f"{context}: {label}"
    return label


# Words folded together before comparing a metric code with the text printed around a cell.
_CODE_PHRASES = [
    (r"cost of (?:goods and services sold|goods sold|sales|revenues?|products sold|services)", " cogs "),
    (r"(?:share|stock)holders'? (?:funds|equity)|net worth", " equity "),
]
_CODE_SYNONYMS = {"sale": "revenue", "turnover": "revenue", "profit": "income", "earning": "income",
                  "expenditure": "expense", "expens": "expense", "cost": "expense", "stockholder": "equity",
                  "shareholder": "equity", "borrowing": "debt", "liabilitie": "liability",
                  "opening": "beginning", "closing": "ending", "end": "ending", "movement": "change",
                  "increase": "change", "decrease": "change", "noncurrent": "noncurrent"}
# Words that change what a code means: a code carrying one of these must find it (or a synonym)
# in the text around the cell. 'inventories_change' on a balance sheet, 'services_revenue' on a
# cost-of-sales row, 'income_tax' on a sales-tax row are not the row's metric.
_CODE_QUALIFIERS = {"change", "beginning", "ending", "average", "current", "noncurrent", "deferred", "cogs",
                    "revenue", "income", "expense", "tax", "equity", "liability", "asset", "inventory",
                    "receivable", "payable"}
_PERCENT_CODE_WORDS = {"pct", "percent", "percentage", "ratio", "rate", "margin", "yield", "return", "share",
                       "growth", "change", "roe", "roa", "roce", "coverage", "utilization", "utilisation"}


def _code_words(text: str) -> set[str]:
    t = " " + normalize_label(text.replace("_", " ")) + " "
    for pat, rep in _CODE_PHRASES:
        t = re.sub(pat, rep, t)
    out = set()
    for w in t.split():
        w = _stem(w)
        out.add(_CODE_SYNONYMS.get(w, w))
    return out


def _snake(text: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "_", normalize_label(text)).strip("_")


def settle_metric_codes(facts: list[CandidateFact], table: Any, rows: list[Any] | None) -> None:
    """Decides each fact's metric code.

    The metric code is a grouping aid: it lets the same concept be found across documents and
    lets formulas line up figures. It never names the row (the printed label does, see
    display_label), and it is kept only where it is consistent with what is printed:
      - a code word that changes the meaning (change, revenue, income, tax, current...) must
        appear, or a synonym, in the label, the heading, the column header or the table title;
      - one code may not stand for two different rows of the same column of one table unless the
        rows are told apart by a counterparty or a breakdown (a schedule of tranches is one
        measure, 'Gasoil' and 'PTA' are not);
      - percent, ratio and per-share values get a code that says so ('equity_pct' for the share
        of plan assets in equities is not 'equity').
    Otherwise the code is derived from the printed label. checks.metric_code records which."""
    for f in facts:
        code = f.metric_code
        context = " ".join(x or "" for x in (f.line_label, f.dimensions.get("group"), f.column_header,
                                              f.dimensions.get("row"), f.dimensions.get("column"),
                                              f.table_title if f.origin == "table_cell" else f.statement_section))
        missing = sorted((_code_words(code) & _CODE_QUALIFIERS) - _code_words(context))
        if missing:
            f.metric_code = _snake(f.line_label) or code
            f.checks["metric_code"] = f"from_label:unsupported_{missing[0]}"
        else:
            f.checks["metric_code"] = "model"
    if table is not None:
        groups: dict[tuple[str, str | None], dict[tuple[str, str], list[CandidateFact]]] = {}
        for f in facts:
            row = rows[f.row_index] if rows is not None and f.row_index is not None else None
            if row is not None and (row.breakdown or row.counterparty_name):
                continue
            key = (normalize_label(f.line_label), normalize_label(f.dimensions.get("group")))
            groups.setdefault((f.metric_code, f.column_key), {}).setdefault(key, []).append(f)
        for (code, _col), by_row in groups.items():
            if len(by_row) < 2:
                continue
            labels = [k[0] for k in by_row]
            # A code word that some rows' labels contain and others' do not names those rows
            # ('gasoil' names the Gasoil row, 'income' the Income Tax row). A code no label
            # names ('disbursement_amount' over recipients) is the measure the rows share.
            row_words = {k: _code_words(f"{k[1]} {k[0]}") for k in by_row}
            code_words = _code_words(code) - {"total", "net", "amount", "value", "other"}
            distinguishing = {w for w in code_words
                              if 0 < sum(1 for ws in row_words.values() if w in ws) < len(row_words)}
            if not distinguishing and not any(code_words <= ws for ws in row_words.values()):
                continue
            claimers = [k for k, ws in row_words.items() if distinguishing & ws or (code_words and code_words <= ws)]
            for (label, group), members in by_row.items():
                if len(claimers) == 1 and (label, group) == claimers[0]:
                    continue
                derived = _snake(label) if labels.count(label) == 1 else _snake(f"{group} {label}")
                for f in members:
                    f.metric_code = derived or code
                    f.checks["metric_code"] = "from_label:shared"
    for f in facts:
        words = set(f.metric_code.split("_"))
        if f.value_type in ("percent", "percent_change") and not words & _PERCENT_CODE_WORDS:
            f.metric_code += "_pct"
        elif f.value_type == "ratio" and not words & _PERCENT_CODE_WORDS:
            f.metric_code += "_ratio"
        elif f.value_type == "per_share" and not ({"per", "share"} <= words or "eps" in words):
            f.metric_code += "_per_share"


_PER_UNIT_RE = re.compile(r"^\s*per\b|/\s*(?:mmbtu|bbl|barrels?|tonnes?|tons?|t|kg|kwh|mwh|gj|unit|share|boe|mcf|scm|litre|liter)\b",
                          re.I)


def _is_per_unit(unit: str | None, label: str | None) -> bool:
    """A price or amount per physical unit ('per mmbtu', 'CBM Gas (US$/mmbtu)')."""
    return bool(_PER_UNIT_RE.search(unit or "") or re.search(r"[$€£¥₹]\s*/\s*[A-Za-z]", label or "")
                or _PER_UNIT_RE.search(label or "") and "/" in (label or ""))


# Units captions: '[$ millions]', '($ in thousands)', '(In ₹ crore)', 'Dollars in Thousands',
# 'Expressed in Millions of US Dollars', 'in millions of dollars'.
_SCALE_CAPTION_RES = [
    re.compile(r"[\(\[]\s*(?:in\s+)?(?:[$€£¥₹`]|us\$|rs\.?|inr|usd|eur|gbp|jpy)?\s*(?:in\s+)?"
               r"(thousands?|millions?|billions?|trillions?|crores?|lakhs?|mn|bn)\b", re.I),
    re.compile(r"\b(?:dollars?|rupees?|euros?|yen|pounds?|amounts?|figures|expressed|presented)\s+in\s+"
               r"(thousands|millions|billions|trillions|crores|lakhs)\b", re.I),
    re.compile(r"\bin\s+(thousands|millions|billions|trillions)\s+of\s+(?:u\.?s\.?\s+)?(?:dollars|rupees|euros|yen|pounds)\b", re.I),
]
_CAPTION_SCALE = {"thousand": "thousands", "million": "millions", "mn": "millions", "billion": "billions",
                  "bn": "billions", "trillion": "trillions", "crore": "crores", "lakh": "lakhs"}


def printed_scales(text: str | None) -> set[str]:
    """Scales that units captions in `text` state."""
    out: set[str] = set()
    for rx in _SCALE_CAPTION_RES:
        for m in rx.finditer(unicodedata.normalize("NFKC", text or "")):
            w = m.group(1).lower().rstrip("s")
            out.add(_CAPTION_SCALE.get(w, w + "s"))
    return out


def check_scale(f: CandidateFact, page_text: str) -> None:
    """The scale the model gave a table, against the units caption printed in the table's
    title or section, or else on its page. When exactly one scale is printed and the model's
    differs, the printed one is used and recorded (checks.scale = corrected_from_<model's>);
    agreement is stated_on_page; several scales on the page with none in the title leave the
    model's, recorded as ambiguous_on_page."""
    if f.origin != "table_cell" or f.checks.get("scale_source") != "table" or f.value_type != "amount":
        return
    in_title = printed_scales(f"{f.table_title or ''} {f.statement_section or ''}")
    printed = in_title or printed_scales(page_text)
    if not printed:
        f.checks["scale"] = "not_on_page"
    elif f.unit_scale in printed:
        f.checks["scale"] = "stated_on_page"
    elif len(printed) == 1:
        new = next(iter(printed))
        f.checks["scale"] = f"corrected_from_{f.unit_scale}"
        f.unit_scale = new
        f.value_normalized = f.value_raw * UNIT_MULTIPLIERS[new]
    else:
        f.checks["scale"] = "ambiguous_on_page"


def _scope_of(table: Any, row: Any, col: Any) -> tuple[str, str | None]:
    """Whose figure a cell is: the row's scope, else the column's, else the table's, each with
    the name stated at the same level. Never defaulted to the parent: unstated is 'unknown'."""
    for level in (row, col, table):
        if getattr(level, "scope", None):
            return level.scope, (getattr(level, "scope_name", None) or None)
    return "unknown", None


def _settle_scope_and_unit(f: CandidateFact) -> None:
    """Records whether a fact says whose figure it is and in what unit (checks.scope,
    checks.unit); a fact that does not is stored, but not verified."""
    if not f.scope or f.scope == "unknown":
        f.scope = "unknown"
        f.checks["scope"] = "unknown"
    elif f.scope in NAMED_SCOPES and not (f.scope_name or "").strip():
        f.checks["scope"] = "name_missing"
    else:
        f.checks["scope"] = "stated"
    if f.value_type == "quantity":
        f.checks["unit"] = "stated" if f.unit else "missing"
    elif f.unit:
        f.checks["unit"] = "stated"


def _has_digit(text: str | None) -> bool:
    return bool(text) and any(ch.isdigit() for ch in text)


def _read_table_cells(table: Any) -> dict[tuple[int, str], CellReading]:
    """Every cell's reading, with the column as evidence for numbers whose footnote marker was
    run into the digits."""
    readings = {(r_idx, key): read_cell(text) for r_idx, row in enumerate(table.rows) for key, text in row.cells.items()}
    for key in {k for row in table.rows for k in row.cells}:
        cells = [(pos, rd.number) for pos, rd in readings.items() if pos[1] == key and rd.number is not None]
        for i in _ungrouped_in_grouped_column([p for _, p in cells]):
            pos, p = cells[i]
            readings[pos] = CellReading(reject=f"{table.rows[pos[0]].cells[key]!r} is printed without thousands "
                                               f"separators in a column of grouped numbers (a footnote marker run "
                                               f"into the digits?)")
    return readings


def _entity_type_for(result: ExtractionBundleResult, name: str) -> str:
    key = (name or "").strip().lower()
    for e in result.entities:
        if e.name.strip().lower() == key:
            return e.entity_type or "unknown"
    return "unknown"


# -----------------------------------------------------------------------------
# Checks
# -----------------------------------------------------------------------------

@dataclass
class PageLine:
    text: str
    numbers: set[Decimal]
    words: set[str]


@dataclass
class PageText:
    """The text of the pages a bundle's facts cite, as lines: the parsed nodes' lines and the
    PDF text layer's lines are separate sequences, so 'adjacent line' means adjacent in one."""

    lines: dict[int, list[list[PageLine]]]
    image_only: set[int]  # pages whose only text sources are images (scanned page / figure)
    pages: set[int]  # the bundle's pages

    @property
    def numbers(self) -> dict[int, set[Decimal]]:
        return {p: {n for seq in seqs for ln in seq for n in ln.numbers} for p, seqs in self.lines.items()}


_STOP_WORDS = {"the", "of", "and", "for", "to", "in", "on", "from", "by", "at", "a", "an", "or", "as", "with",
               "its", "per", "is", "are", "was", "were", "be", "this", "that", "than", "into", "under", "over"}


def _stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def label_words(text: str | None) -> set[str]:
    return {_stem(w) for w in normalize_label(text).split()
            if w not in _STOP_WORDS and not w.replace(".", "").isdigit() and len(w) > 1}


def _page_line(text: str) -> PageLine:
    return PageLine(text=text, numbers=numbers_in_text(text), words=label_words(text))


def _lines_of(text: str | None) -> list[PageLine]:
    return [_page_line(t) for t in (text or "").splitlines() if t.strip()]


_RUNNING_FOOTER_RE = re.compile(
    r"^(?:(?P<left>\d{1,4}) {3,}(?P<left_caption>.*\b(?:annual|financial|integrated)\s+report\b.*)"
    r"|(?P<right_caption>.*\b(?:annual|financial|integrated)\s+report\b.*?) {3,}(?P<right>\d{1,4}))$",
    re.I,
)


def _folio_evidence(text: str) -> tuple[str, Decimal, re.Pattern[str]] | None:
    """Identify a running footer in physical layout, and its exact fused form
    in a converter node. Never match the folio number outside that span."""
    body, separator, footer = text.rstrip().rpartition("\n")
    if not separator or not body.endswith("\n") or not (match := _RUNNING_FOOTER_RE.fullmatch(footer.strip())):
        return None
    number = match["left"] or match["right"]
    caption = match["left_caption"] or match["right_caption"]
    parts = [re.escape(piece) for piece in caption.split()]
    parts.insert(0 if match["left"] else len(parts), re.escape(number))
    fused = re.compile(r"(?<![\w.,])" + r"[ \t]+".join(parts) + r"(?=[ \t|*]*$)", re.M)
    return body, Decimal(number), fused


def page_text_from_nodes(nodes: Iterable[Any], bundle_pages: Iterable[int],
                         pdf_text: dict[int, str] | None = None) -> PageText:
    lines: dict[int, list[list[PageLine]]] = {}
    text_pages: set[int] = set()
    image_pages: set[int] = set()
    pages = set(bundle_pages)
    for n in nodes:
        if n.node_type in ("scanned_page", "image_figure"):
            image_pages.add(n.page_num)
            if n.node_type == "scanned_page":
                continue
        if n.node_type != "image_figure":
            text_pages.add(n.page_num)
        lines.setdefault(n.page_num, []).append(_lines_of(unicodedata.normalize("NFKC", n.raw_content or "")))
    for page, text in (pdf_text or {}).items():
        seq = _lines_of(unicodedata.normalize("NFKC", text))
        if seq:
            lines.setdefault(page, []).append(seq)
            text_pages.add(page)
    return PageText(lines=lines, image_only=image_pages - text_pages, pages=pages)


def numbers_in_text(text: str | None) -> set[Decimal]:
    found: set[Decimal] = set()
    text = unicodedata.normalize("NFKC", text or "")
    for pattern in (_PAGE_NUMBER_RE, _PAGE_NUMBER_NO_SPACE_RE):
        for m in pattern.finditer(text):
            d = _to_decimal(m.group(0))
            if d is not None:
                found.add(d)
    return found


_DANGLING_LABEL_RE = re.compile(r"(?:[/&,\-–(]|\b(?:and|of|or|in|for|to|the|from|by|on|net))\s*$", re.I)
_LEADING_TEXT_RE = re.compile(r"^\s*([^\d$₹€£¥]*?[A-Za-z][^\d$₹€£¥]*?)(?=\s{2,}|\s*[$₹€£¥]|\s*\(?\d|$)")


@dataclass
class Located:
    how: str  # label | number_only | folio | absent
    completion: str | None = None  # text that continues a truncated label on the page
    source: str | None = None
    window: str = ""  # the lines the number and its label were found on


def _number_index(page_seqs: list[list[PageLine]]) -> dict[Decimal, list[tuple[int, int]]]:
    index: dict[Decimal, list[tuple[int, int]]] = {}
    for s_idx, seq in enumerate(page_seqs):
        for i, line in enumerate(seq):
            for n in line.numbers:
                index.setdefault(n, []).append((s_idx, i))
    return index


def _locate(target: Decimal, label: set[str], page_seqs: list[list[PageLine]], prose: bool,
            pdf_seq_start: int, index: dict[Decimal, list[tuple[int, int]]] | None = None,
            *, quarantined_folio: bool = False) -> Located:
    """Where `target` is printed on a page relative to the words of its label.

    label        on the same line as enough of the label's words (half of them, at least one);
                 for a table row, a line holding only the number may take its label from the
                 line above (a label printed over the numbers' line), and a label wrapped onto the
                 numbers' line ('Retirement, Death & Survivor' / 'Benefits  7,436') is accepted
                 when the line above holds the label; prose may wrap onto the next line
    folio        only as a bare number in the first or last lines (a printed page number)
    number_only  printed on the page, but not next to its label
    absent       not printed on the page"""
    need = max(1, -(-len(label) // 2))
    seen = False
    bare_edges = True
    positions = (index or _number_index(page_seqs)).get(target, [])
    for s_idx, i in positions:
        seq = page_seqs[s_idx]
        line = seq[i]
        source = "pdf_text_layer" if s_idx >= pdf_seq_start else "parsed_text"
        seen = True
        stripped = re.sub(r"(?i)\bpage\b", "", line.text).strip(" |-")
        if not (re.fullmatch(r"[\d.,]+", stripped) and (i < 3 or i >= len(seq) - 3)):
            bare_edges = False
        if not label:
            continue
        if quarantined_folio:
            # On a page with a competing footer occurrence, don't let
            # proximity attach the same amount from another row to its label.
            if label <= line.words:
                return Located("label", source=source, window=line.text)
            continue
        window = set(line.words)
        prev = seq[i - 1] if i > 0 else None
        if prose:
            window |= prev.words if prev else set()
            window |= seq[i + 1].words if i + 1 < len(seq) else set()
        elif prev is not None and not (line.words - label):
            window |= prev.words
            if i > 1 and not prev.numbers and not (prev.words - label):
                window |= seq[i - 2].words
        if len(label & window) >= need:
            around = seq[max(0, i - 1): i + 2] if prose else [line]
            return Located("label", source=source, window="\n".join(ln.text for ln in around))
        if not prose and prev is not None and not prev.numbers and len(label & prev.words) >= need:
            lead = _LEADING_TEXT_RE.match(line.text)
            if lead and 0 < len(lead.group(1).split()) <= 4:
                return Located("label", completion=lead.group(1).strip(), source=source, window=line.text)
    if not seen:
        return Located("folio" if quarantined_folio else "absent")
    if quarantined_folio:
        return Located("number_only", source="quarantined_folio")
    if label and not bare_edges:
        return Located("number_only")
    return Located("folio" if bare_edges else "number_only")


def _complete_label(label: str, page_seqs: list[list[PageLine]]) -> str | None:
    """The rest of a label the model cut off at a line break ('Investment Income/' ->
    'Investment Income/(Loss)'), read from the page: the text after it on its line, or the
    leading words of the next line."""
    if not _DANGLING_LABEL_RE.search(label):
        return None
    key = normalize_label(label)
    if not key:
        return None
    for seq in page_seqs:
        for i, line in enumerate(seq):
            norm = normalize_label(line.text)
            if not norm.startswith(key) and f" {key}" not in f" {norm}":
                continue
            raw = unicodedata.normalize("NFKC", line.text)
            pos = raw.lower().find(label.strip().lower())
            if pos >= 0:
                rest = _LEADING_TEXT_RE.match(raw[pos + len(label.strip()):] or "")
                if rest and rest.group(1).strip():
                    return rest.group(1).strip()
            if i + 1 < len(seq):
                nxt = _LEADING_TEXT_RE.match(seq[i + 1].text)
                if nxt and 0 < len(nxt.group(1).split()) <= 4:
                    return nxt.group(1).strip()
    return None


def _image_source_on(page: int, page_text: PageText, nodes_by_page_types: dict[int, set[str]]) -> bool:
    return page in page_text.image_only or "image_figure" in nodes_by_page_types.get(page, set())


_CURRENCY_WORDS: list[tuple[str, str]] = [
    (r"indian rupees?|\binr\b|₹|\brs\.(?=\s*\d)|\brupees?\b", "INR"),
    (r"u\.\s?s\.\s?dollars?|\bus dollars?|united states dollars?|\busd\b|\bus\$", "USD"),
    (r"pounds? sterling|\bsterling\b|\bgbp\b|£", "GBP"),
    (r"\beuros?\b|\beur\b|€", "EUR"),
    (r"japanese yen|\byen\b|\bjpy\b|¥", "JPY"),
    (r"danish kron(?:e|er)\b|\bdkk\b", "DKK"),
    (r"norwegian kron(?:e|er)\b|\bnok\b", "NOK"),
    (r"swedish kron(?:a|or)\b|\bsek\b", "SEK"),
    (r"swiss francs?|\bchf\b", "CHF"),
    (r"canadian dollars?|\bcad\b|\bc\$", "CAD"),
    (r"australian dollars?|\baud\b|\ba\$", "AUD"),
    (r"hong kong dollars?|\bhkd\b|\bhk\$", "HKD"),
    (r"renminbi|\brmb\b|\bcny\b|\byuan\b", "CNY"),
    (r"brazilian reais|\bbrl\b|\br\$", "BRL"),
]
_CURRENCY_WORD_RES = [(re.compile(p, re.I), code) for p, code in _CURRENCY_WORDS]
_BARE_DOLLAR_RE = re.compile(r"(?<![A-Za-z])\$")
DOLLAR_CODES = {"USD", "CAD", "AUD", "HKD", "SGD", "NZD", "MXN", "TWD"}


def currencies_in_text(text: str | None) -> tuple[set[str], bool]:
    """ISO codes a text names (by symbol, code or name), and whether it uses a bare '$'."""
    t = unicodedata.normalize("NFKC", text or "")
    codes = {code for rx, code in _CURRENCY_WORD_RES if rx.search(t)}
    return codes, bool(_BARE_DOLLAR_RE.search(t))


_REPORTING_CURRENCY_RES = [
    re.compile(r"(?:presented|expressed|reported|stated|denominated|prepared)\s+in\s+(?:(?:millions|thousands|"
               r"billions|crores|lakhs)\s+of\s+)?(?:the\s+)?(?P<cur>[^.,;:\n]{2,40})", re.I),
    re.compile(r"(?:reporting|presentation|functional)(?:\s+and\s+(?:reporting|presentation|functional))?\s+"
               r"currency\s+(?:of\s+[^.\n]{0,60}?\s+)?(?:is|are|was)\s+(?:the\s+)?(?P<cur>[^.,;:\n]{2,40})", re.I),
    re.compile(r"\(\s*(?:in\s+)?(?P<cur>₹|US\$|\$|€|£|¥|Rs\.?|INR|USD|EUR|GBP|JPY)\s*(?:in\s+)?"
               r"(?:millions?|thousands?|billions?|crores?|lakhs?)", re.I),
]


def reporting_currency(page_texts: Iterable[tuple[int, str]]) -> tuple[str, int] | None:
    """The currency a document says it reports in ('financial statements are presented in Indian
    Rupees', 'presentation currency is the euro', '(₹ in millions)'), and the first page that
    says so: the code stated most often. None when the document states none."""
    counts: dict[str, int] = {}
    first: dict[str, int] = {}
    for page, text in page_texts:
        t = unicodedata.normalize("NFKC", text or "")
        for rx in _REPORTING_CURRENCY_RES:
            for m in rx.finditer(t):
                cur = m.group("cur")
                codes, dollar = currencies_in_text(cur)
                if not codes and dollar:
                    codes = {"USD"}
                if len(codes) != 1:
                    continue
                code = codes.pop()
                counts[code] = counts.get(code, 0) + 1
                first[code] = min(first.get(code, page), page)
    if not counts:
        return None
    code = max(sorted(counts), key=lambda c: counts[c])
    return code, first[code]


def check_currency(f: CandidateFact, page_text: str, doc_currency: tuple[str, int] | None) -> None:
    """The currency of a monetary fact against what its page and its document state.

    stated_on_page               the page names the fact's currency (a bare '$' names a dollar)
    contradicted                 the page names other currencies and not this one: stored,
                                 flagged for review, not verified
    document                     the page names none; it is the document's reporting currency
    not_on_page                  neither the page nor the document states it: not verified
    from_page / inherited_from_document_page_N
                                 the model gave none; the page names exactly one, or else the
                                 document states its reporting currency (on page N)
    not_stated                   nothing states one: left empty"""
    if f.value_type in NO_CURRENCY_TYPES or f.unit in ("bps", "times", "percentage points"):
        f.checks["currency"] = "not_applicable"
        return
    codes, dollar = currencies_in_text(page_text)
    mc = (f.currency or "").upper() or None
    if mc:
        if mc in codes or (dollar and mc in DOLLAR_CODES):
            f.checks["currency"] = "stated_on_page"
        elif codes:
            f.checks["currency"] = "contradicted"
            f.checks["currency_on_page"] = sorted(codes)
            f.flag("currency_contradicted")
        elif doc_currency and mc == doc_currency[0]:
            f.checks["currency"] = "document"
        else:
            f.checks["currency"] = "not_on_page"
        return
    page_only = sorted(codes) if len(codes) == 1 and not (dollar and not codes & DOLLAR_CODES) else []
    if page_only:
        f.currency = page_only[0]
        f.checks["currency"] = "from_page"
    elif doc_currency and (not codes or doc_currency[0] in codes) and (not dollar or doc_currency[0] in DOLLAR_CODES):
        f.currency = doc_currency[0]
        f.checks["currency"] = f"inherited_from_document_page_{doc_currency[1]}"
    else:
        f.checks["currency"] = "not_stated"


_DIRECTION_WORDS_RE = re.compile(
    r"\b(?:used in|used for|outflows?|paid|payments?|repurchases?|purchases? of|decreases?|declines?|loss(?:es)?|"
    r"deficits?|write-?downs?|impairments?|net cash used)\b", re.I)


def _parenthesized_on(text: str, magnitude: Decimal) -> bool:
    for m in re.finditer(r"\(\s*[$€£¥₹]?\s*(\d[\d,]*(?:\.\d+)?)\s*\)", text or ""):
        if _to_decimal(m.group(1)) == abs(magnitude):
            return True
    return False


def _settle_printed_sign(f: CandidateFact, quoted: list[ParsedNumber]) -> None:
    """Prose figures follow the convention tables follow: the sign printed. A value made
    negative although its quote is printed unsigned is set back to the printed sign
    (checks.sign = corrected_to_printed). A figure whose direction is given only in words
    ('net cash used in investing activities was 3,094') has a sign a statement would print but
    the prose does not: it keeps the printed sign and is not verified (checks.sign =
    direction_in_words)."""
    printed_negative = any(q.value < 0 for q in quoted if q.magnitude == abs(f.value_raw))
    if f.value_raw < 0 and not printed_negative:
        f.value_raw = -f.value_raw
        f.value_normalized = -f.value_normalized
        f.checks["sign"] = "corrected_to_printed"
    if not printed_negative and _DIRECTION_WORDS_RE.search(f"{f.metric_name} {f.raw_display}"):
        f.checks["sign"] = "direction_in_words"
    else:
        f.checks.setdefault("sign", "as_printed")


_LAYOUT_CELL_RE = re.compile(r"\S(?: ?\S)*")
_FISCAL_PARENT_RE = re.compile(r"\bFY\s*(20\d{2}|\d{2})\s*[-–—/]\s*(20\d{2}|\d{2})\b", re.I)
_FISCAL_CLAIM_RE = re.compile(
    r"(?<![\w/–—-])(?:FY\s*)?(20\d{2}|\d{2})\s*[-–—/]\s*(20\d{2}|\d{2})(?![\w/–—-])", re.I
)
_QUARTER_LEAF_RE = re.compile(r"\bQ[1-4]\b", re.I)
_TRANSLATION_RE = re.compile(r"\b(?:convenience\s+)?translat(?:ion|ed)\b", re.I)
_SHARED_SCALE_RE = re.compile(
    r"\b(?:all (?:amounts|figures|columns|values)|(?:both|all) currencies)\b[^.;:\n]{0,60}?"
    r"\bin\s+(thousands?|millions?|billions?|trillions?|crores?|lakhs?|units)\b", re.I
)


def _layout_columns(blocks: list[str]) -> dict[tuple[str, Decimal], list[tuple[tuple[str, ...], float]]]:
    """Bind header evidence to a unique printed label/value cell, never to a
    model column index or just a year appearing somewhere on the page."""
    matches: dict[tuple[str, Decimal], list[tuple[tuple[str, ...], float]]] = {}
    for block in blocks:
        lines = block.splitlines()
        first_row: int | None = None
        for i, line in enumerate(lines):
            cells = list(_LAYOUT_CELL_RE.finditer(line))
            if len(cells) < 3:
                continue
            values = [(m, read_cell(m[0]).number) for m in cells[1:]]
            if sum(v is not None for _, v in values) < 2:
                continue
            if all(v is None or re.fullmatch(r"(?:19|20)\d{2}", m[0]) for m, v in values):
                continue
            if first_row is None:
                first_row = i
            label = normalize_label(cells[0][0].rstrip(" ."))
            if not label:
                continue
            for m, value in values:
                if value is not None:
                    matches.setdefault((label, value.value), []).append(
                        (tuple(lines[max(0, first_row - 15):first_row]), (m.start() + m.end()) / 2)
                    )
    return matches


def _fiscal_range(match: re.Match[str]) -> tuple[int, int]:
    start, end = match.groups()
    return int(start) + (2000 if len(start) == 2 else 0), int(end) + (2000 if len(end) == 2 else 0)


def _aligned_quarter_dates(header: tuple[str, ...], leaf_row: int, leaf_x: int) -> tuple[set[date], set[date]]:
    """Only dates printed inline or in a comparative date tier can
    resolve a day. A date in a report title does not identify a leaf."""
    starts: set[date] = set()
    ends: set[date] = set()
    for i, line in enumerate(header):
        if abs(i - leaf_row) > 3:
            continue
        dated = [(m, dates) for m in _LAYOUT_CELL_RE.finditer(line)
                 if (dates := period_evidence(m[0])[0])]
        for cell, dates in dated:
            inline = _QUARTER_LEAF_RE.search(cell[0])
            inline_leaf = i == leaf_row and inline and cell.start() + inline.start() == leaf_x
            comparative = len(dated) >= 2 and cell.start() - 3 <= leaf_x < cell.end() + 3
            if not (inline_leaf or comparative):
                continue
            qualifier = line[:dated[0][0].start()] + " " + cell[0]
            if len(dates) == 2 and re.search(r"\bfrom\b.+\b(?:to|through)\b", qualifier, re.I):
                starts.add(min(dates))
                ends.add(max(dates))
            elif re.search(r"\b(?:start(?:ing)?|beginn?ing)\b", qualifier, re.I):
                starts.update(dates)
            else:
                ends.update(dates)
    return starts, ends


def _check_layout_period(f: CandidateFact, header: tuple[str, ...], center: float) -> None:
    claim = f.column_header or ""
    leaf = _QUARTER_LEAF_RE.search(claim)
    if not leaf or f.checks.get("period_header") == "failed":
        return
    for i, line in enumerate(header):
        leaves = list(_QUARTER_LEAF_RE.finditer(line))
        if len(leaves) < 2:
            continue
        for parent_line in reversed(header[max(0, i - 5):i]):
            parents = list(_FISCAL_PARENT_RE.finditer(parent_line))
            if len(parents) < 2:
                continue
            f.checks["period_header"] = "not_stated"
            columns = [m for m in leaves if abs(center - (m.start() + m.end()) / 2) <= 5]
            if len(columns) != 1:
                return
            printed_leaf = columns[0]
            # Treat the tier as spans only when every parent has a unique
            # left edge aligned to a printed leaf and the first span starts
            # at the first leaf. Centered or irregular tiers stay unknown.
            edges = [[m.start() for m in leaves if abs(parent.start() - m.start()) <= 3] for parent in parents]
            if any(len(edge) != 1 for edge in edges):
                return
            starts = [edge[0] for edge in edges]
            if starts != sorted(set(starts)) or starts[0] != leaves[0].start():
                return
            i_parent = max(i for i, start in enumerate(starts) if start <= printed_leaf.start())
            parent = parents[i_parent]
            lo, hi = _fiscal_range(parent)
            assertions = (claim, f.period_label or "")
            fiscal = {_fiscal_range(m) for text in assertions for m in _FISCAL_CLAIM_RE.finditer(text)}
            quarters = {m[0].upper() for text in assertions for m in _QUARTER_LEAF_RE.finditer(text)}
            starts, ends = _aligned_quarter_dates(header, i, printed_leaf.start())
            claimed_dates = set().union(*(period_evidence(text)[0] for text in assertions))
            verified_start = next(iter(starts)) if len(starts) == 1 else None
            verified_end = next(iter(ends)) if len(ends) == 1 else None
            if (
                quarters != {printed_leaf[0].upper()}
                or (fiscal and fiscal != {(lo, hi)})
                or not lo <= f.period_start.year <= hi
                or not lo <= f.period_end.year <= hi
                or (f.checks.get("period_source") == "column" and f.granularity != "quarter")
                or (verified_start is not None and f.period_start != verified_start)
                or (verified_end is not None and (f.period_end != verified_end
                    or (claimed_dates and not claimed_dates <= {d for d in (verified_start, verified_end) if d})))
            ):
                f.checks["period_header"] = "failed"
                stated = f" ending {verified_end}" if verified_end else ""
                f.fail("period_header", f"printed column is {parent[0]} {printed_leaf[0]}{stated}; "
                       f"model asserted {claim!r}, {f.period_label!r}, ending {f.period_end}")
            elif verified_end is not None and hi == lo + 1 and f.checks.get("period_source") == "column":
                f.checks["period_header"] = "passed"
            return


def _layout_translation_units(header: tuple[str, ...], center: float) -> tuple[str | None, str | None, bool]:
    """A table-wide currency caption can be overridden by an aligned
    translation header, but a currency outside either scope is ambiguous."""
    groups = [
        (i, m.start(), m.end())
        for i, line in enumerate(header)
        for m in _LAYOUT_CELL_RE.finditer(line)
        if _TRANSLATION_RE.search(m[0])
    ]
    aligned_groups = [group for group in groups if group[1] > 8]
    if len(aligned_groups) != 1:
        return None, None, bool(aligned_groups)
    i, start, end = aligned_groups[0]
    translated = " ".join(
        m[0] for line in header[max(0, i - 1):i + 3] for m in _LAYOUT_CELL_RE.finditer(line)
        if start - 7 <= m.start() <= end
    )
    translations, _ = currencies_in_text(translated)
    if len(translations) != 1:
        return None, None, True
    base_caption = " ".join(
        line.strip() for line in header[:i]
        if _REPORTING_CURRENCY_RES[-1].match(line.strip())
    )
    if start - 3 <= center <= end + 4:
        caption, codes = translated, translations
    elif center < start - 8:
        caption = base_caption
        codes, _ = currencies_in_text(caption)
    else:
        return None, None, True
    scales = printed_scales(caption)
    if not scales:
        for line in header:
            if (match := _SHARED_SCALE_RE.search(line)) and not currencies_in_text(line)[0]:
                word = match[1].lower().rstrip("s")
                scales.add(_CAPTION_SCALE.get(word, word + "s"))
    return (next(iter(codes)) if len(codes) == 1 else None,
            next(iter(scales)) if len(scales) == 1 else None, True)


def check_facts(facts: list[CandidateFact], nodes: list[Any], bundle_pages: list[int],
                page_nodes: list[Any] | None = None, pdf_text: dict[int, str] | None = None,
                doc_currency: tuple[str, int] | None = None) -> None:
    """Checks every fact against the text of its page.

    `nodes` are the bundle's nodes (which pages the model was shown); `page_nodes` are all parsed
    nodes of the pages facts cite (the model may read a table from the page image although its
    text sits in another bundle); `pdf_text` is the PDF's own text layer (layout mode) for those
    pages, because the parser drops numbers from some pages.

    on_page is passed only when the number is printed on its page next to its label (see
    _locate): digits that merely occur somewhere on the page prove nothing ('12' matched '12
    years'; a value one row up passed). A number printed on the page but not by its label is
    stored as not verified (on_page = number_only), never rejected: where the parser has shredded
    the page into label-less fragments that is the right outcome, and the count measures it. A
    fact whose number and label are on another page of the bundle gets that page as its citation
    (checks.page = corrected_from_N). A number on no page of the bundle, or only as the printed
    page number, is a failed check."""
    bundle_page_set = set(bundle_pages) | {n.page_num for n in nodes}
    seen = {n.node_id for n in nodes}
    text_nodes = list(nodes) + [n for n in page_nodes or [] if n.node_id not in seen]
    folios = {page: evidence for page, text in (pdf_text or {}).items()
              if (evidence := _folio_evidence(unicodedata.normalize("NFKC", text)))}
    page_text = page_text_from_nodes(text_nodes, bundle_page_set)
    fused_labels: dict[int, list[set[str]]] = {}
    if folios:
        # Work on validation lines only; keep the original converter nodes,
        # document prompt and printed amounts in other rows intact.
        for page, (_, _, span) in folios.items():
            for seq in page_text.lines.get(page, []):
                for i, line in enumerate(seq):
                    cleaned = span.sub("", line.text)
                    if cleaned != line.text:
                        seq[i] = _page_line(cleaned)
                        fused_labels.setdefault(page, []).append(seq[i].words)
    pdf_start: dict[int, int] = {p: len(seqs) for p, seqs in page_text.lines.items()}
    for page, text in (pdf_text or {}).items():
        seq = _lines_of(folios[page][0] if page in folios else unicodedata.normalize("NFKC", text))
        if seq:
            pdf_start.setdefault(page, 0)
            page_text.lines.setdefault(page, []).append(seq)
            page_text.image_only.discard(page)
    page_text.pages = bundle_page_set
    types_by_page: dict[int, set[str]] = {}
    layout_blocks: dict[int, list[str]] = {}
    for n in text_nodes:
        types_by_page.setdefault(n.page_num, set()).add(n.node_type)
        if (n.node_type == "table" and n.raw_content.startswith("```text\n")
                and (_FISCAL_PARENT_RE.search(n.raw_content) or _TRANSLATION_RE.search(n.raw_content))):
            layout_blocks.setdefault(n.page_num, []).append(n.raw_content)
    columns_by_page = {p: _layout_columns(blocks) for p, blocks in layout_blocks.items()}
    fiscal_tier_pages = {
        page for page, blocks in layout_blocks.items()
        if any(len(list(_FISCAL_PARENT_RE.finditer(line))) >= 2
               for block in blocks for line in block.splitlines())
    }
    translation_pages = {
        page for page, columns in columns_by_page.items()
        if any(_layout_translation_units(header, center)[2]
               for matches in columns.values() for header, center in matches)
    }

    indexes = {page: _number_index(seqs) for page, seqs in page_text.lines.items()}
    mixed_currency_pages = {
        page for page, seqs in page_text.lines.items()
        if len(currencies_in_text(" ".join(ln.text.strip() for seq in seqs for ln in seq))[0]) >= 2
    }

    def locate(f: CandidateFact, page: int, target: Decimal, label: set[str]) -> Located:
        number_positions = indexes.get(page, {})
        quarantined = (page in folios and folios[page][1] == target and (
            target not in number_positions
            or any(label and len(label & words) * 2 >= len(label) for words in fused_labels.get(page, ()))
        ))
        return _locate(target, label, page_text.lines.get(page, []), f.origin == "observation",
                       pdf_start.get(page, 0), number_positions, quarantined_folio=quarantined)

    for f in facts:
        # quote agrees with value (free-standing observations; table cells are parsed from the quote)
        if f.origin == "observation":
            quoted = parse_quote(f.raw_display)
            same = [q for q in quoted if q.value == f.value_raw or (q.magnitude == abs(f.value_raw) and not _signed(f.raw_display))]
            if not same:
                f.checks["quote"] = "failed"
                f.fail("quote", f"value {f.value_raw} does not appear in its own quote {f.raw_display!r}")
            else:
                scale_words = {q.scale for q in same if q.scale}
                if scale_words and f.value_type not in NON_SCALED_TYPES and f.unit_scale not in scale_words:
                    f.checks["quote"] = "failed"
                    f.fail("quote", f"unit_scale {f.unit_scale} disagrees with the quote {f.raw_display!r}")
                else:
                    f.checks["quote"] = "passed"
                _settle_printed_sign(f, same)
            printed = [q.magnitude for q in quoted] or [abs(f.value_raw)]
            target = abs(f.value_raw) if abs(f.value_raw) in printed else printed[0]
            label = label_words(f.metric_name)
        else:
            target = abs(f.value_raw)
            label = label_words(f.line_label) or label_words(f.dimensions.get("group"))

        cited = f.source_page
        here = locate(f, cited, target, label) if cited in page_text.pages else Located("absent")
        if here.how != "label":
            # the number and its label on another page of the bundle: that is where it is printed
            others = [(p, locate(f, p, target, label)) for p in sorted(page_text.pages) if p != cited]
            moved = [(p, loc) for p, loc in others if loc.how == "label"]
            if not moved and here.how == "absent":
                # not printed on the cited page at all (models cite printed page numbers): printed on
                # exactly one page of the bundle, it is cited there, without its label not verified
                moved = [(p, loc) for p, loc in others if loc.how == "number_only"]
            if len(moved) == 1:
                f.source_page, here = moved[0]
                f.checks["page"] = f"corrected_from_{cited}"
        if cited not in page_text.pages and f.source_page == cited:
            f.checks["page"] = "failed"
            f.checks["on_page"] = "not_run"
            f.fail("page_not_in_bundle", f"cited page {cited} is not one of the bundle's pages {sorted(page_text.pages)}")
            continue
        f.checks.setdefault("page", "passed")

        if here.how == "label":
            f.checks["on_page"] = "passed"
            f.checks["on_page_source"] = here.source
            if f.origin == "observation" and f.value_raw > 0 and _parenthesized_on(here.window, f.value_raw):
                # 'the $2.5 million advisory fee offset (2.5)': the document prints the figure as a
                # negative next to the unsigned words; parentheses are its sign convention
                f.value_raw, f.value_normalized = -f.value_raw, -f.value_normalized
                f.checks["sign"] = "parenthesized_on_page"
            if f.origin == "observation":
                # prose has no column header: the sentence around the figure must name its period
                dates, years, fiscal = period_evidence(here.window)
                ok = f.period_end in dates or f.period_end.year in (years | ({y + 1 for y in years} if fiscal else set()))
                f.checks["period_header"] = "passed" if ok else "not_stated"
            if f.origin == "table_cell":
                completion = here.completion or _complete_label(f.line_label, page_text.lines.get(f.source_page, []))
                if completion and normalize_label(completion) not in normalize_label(f.line_label):
                    joiner = "" if f.line_label.rstrip().endswith(("/", "-", "(")) else " "
                    f.line_label = f.line_label.rstrip() + joiner + completion
                    f.metric_name = f.line_label
                    f.checks["label"] = "completed_from_page"
        elif here.how == "number_only":
            f.checks["on_page"] = "number_only"
            if here.source == "quarantined_folio":
                f.checks["folio"] = "uncorroborated_label_after_footer_quarantine"
        elif here.how == "folio":
            f.checks["on_page"] = "failed"
            f.fail("page_folio", f"{f.raw_display!r} occurs on page {f.source_page} only as the printed page number")
        elif _image_source_on(f.source_page, page_text, types_by_page):
            f.checks["on_page"] = "skipped_image_source"
        else:
            f.checks["on_page"] = "failed"
            f.fail("not_on_page", f"{f.raw_display!r} is not in the text of page {f.source_page}")
        page_str = "\n".join(ln.text for seq in page_text.lines.get(f.source_page, []) for ln in seq)
        mixed_currency = f.source_page in mixed_currency_pages
        currency, scale, is_translation = None, None, False
        physical = []
        if f.origin == "table_cell" and here.how == "label":
            physical = columns_by_page.get(f.source_page, {}).get((normalize_label(f.line_label), f.value_raw), [])
            if len(physical) == 1:
                header, center = next(iter(physical))
                _check_layout_period(f, header, center)
                currency, scale, is_translation = _layout_translation_units(header, center)
            elif (f.source_page in fiscal_tier_pages and _QUARTER_LEAF_RE.search(f.column_header or "")
                  and f.checks.get("period_header") != "failed"):
                f.checks["period_header"] = "not_stated"
            if len(physical) > 1:
                is_translation = any(_layout_translation_units(header, center)[2] for header, center in physical)
        needs_column_scale = is_translation
        if f.origin == "table_cell" and not physical:
            needs_column_scale = (f.source_page in translation_pages or
                                  (_TRANSLATION_RE.search(page_str) is not None and mixed_currency))
        if not needs_column_scale:
            check_scale(f, page_str)
        elif f.value_type == "amount" and f.checks.get("scale_source") == "table":
            if scale:
                f.unit_scale = scale
                f.value_normalized = f.value_raw * UNIT_MULTIPLIERS[scale]
                f.checks["scale"] = "stated_on_page"
            else:
                # Retain the provisional model value for review, without
                # normalizing it using another column's currency caption.
                f.checks["scale"] = "not_stated_for_column"
        if mixed_currency and len(physical) != 1 and f.value_type not in NO_CURRENCY_TYPES:
            quoted_codes, _ = currencies_in_text(f.raw_display)
            local_quote = (f.origin == "observation"
                           and " ".join(f.raw_display.split()) in " ".join(here.window.split()))
            f.currency = next(iter(quoted_codes)) if local_quote and len(quoted_codes) == 1 else None
            f.checks["currency"] = "stated_on_page" if f.currency else "ambiguous_column"
        elif is_translation and f.value_type not in NO_CURRENCY_TYPES and not currencies_in_text(f.raw_display)[0]:
            f.currency = currency
            f.checks["currency"] = "stated_on_page" if currency else "not_stated"
        else:
            check_currency(f, page_str, doc_currency)


def _signed(display: str | None) -> bool:
    t = (display or "").replace("\u2212", "-")
    return "(" in t or any(c in t for c in _MINUS)


NON_ADDITIVE_TYPES = {"percent", "ratio", "per_share", "percent_change"}


def check_table_totals(result: ExtractionBundleResult, facts: list[CandidateFact],
                       tol_rel: float, tol_abs: float) -> list[Issue]:
    """Rows that declare `sum_of_rows` must equal that sum, per value column.

    Only additive cells are summed: percentages, ratios, per-share values and change/growth
    columns are not (a column of growth rates does not add up). A total that does not tie is
    evidence that something in the table is off, not that each number in it is wrong: the cells
    involved are marked table_total=failed and flagged for review, never rejected, and the table
    is reported as a note. A row listed as a part of itself is ignored."""
    by_cell = {(f.table_index, f.row_index, f.column_key): f for f in facts if f.origin == "table_cell"}
    notes: list[Issue] = []
    for t_idx, table in enumerate(result.tables):
        change_cols = {c.key for c in table.columns if _CHANGE_HEADER_RE.search(c.header or "")}
        for r_idx, row in enumerate(table.rows):
            if not row.sum_of_rows:
                continue
            part_idx = [i for i in row.sum_of_rows if 0 <= i < len(table.rows) and i != r_idx]
            for key in row.cells:
                if key in change_cols:
                    continue
                total = by_cell.get((t_idx, r_idx, key))
                parts = [by_cell.get((t_idx, i, key)) for i in part_idx]
                parts = [p for p in parts if p is not None]
                if total is None or not parts:
                    continue
                if any(f.value_type in NON_ADDITIVE_TYPES for f in [total, *parts]):
                    continue
                computed = sum((p.value_raw for p in parts), Decimal(0))
                allowed = max(Decimal(str(tol_abs)), Decimal(str(tol_rel)) * abs(total.value_raw))
                ok = abs(computed - total.value_raw) <= allowed
                for f in [total, *parts]:
                    if f.checks.get("table_total") == "failed":
                        continue
                    f.checks["table_total"] = "passed" if ok else "failed"
                    if not ok:
                        f.flag("table_total_failed")
                if not ok:
                    notes.append(Issue("table_total", f"table {t_idx} '{table.table_title}' column {key}: row "
                                       f"'{row.label}' = {total.value_raw} but rows {part_idx} sum to {computed}"))
    for f in facts:
        f.checks.setdefault("table_total", "not_run")
    return notes


def coverage_issue(result: ExtractionBundleResult, facts: list[CandidateFact], nodes: list[Any],
                   min_numbers: int = 12, min_share: float = 0.2) -> Issue | None:
    """Flags a bundle whose table nodes hold many numbers of which the result covers almost none."""
    table_numbers: set[Decimal] = set()
    for n in nodes:
        if n.node_type != "table":
            continue
        for m in _PAGE_NUMBER_RE.finditer(unicodedata.normalize("NFKC", n.raw_content or "")):
            d = _to_decimal(m.group(0))
            if d is None or (d == d.to_integral_value() and 1900 <= d <= 2100) or d < 10:
                continue  # years and small integers (note numbers, indices) say little
            table_numbers.add(d)
    if len(table_numbers) < min_numbers:
        return None
    covered = {abs(f.value_raw) for f in facts}
    for t in result.tables:
        for r in t.rows:
            for text in r.cells.values():
                p = parse_cell(text)
                if p is not None:
                    covered.add(p.magnitude)
    share = len(table_numbers & covered) / len(table_numbers)
    if share < min_share:
        return Issue("coverage", f"result covers {len(table_numbers & covered)} of {len(table_numbers)} distinct "
                                 f"numbers in the bundle's tables ({share:.0%})")
    return None


VERIFIED_CURRENCY = ("stated_on_page", "document", "from_page", "not_applicable")


def verification(checks: dict[str, Any], needs_review: bool = False) -> tuple[int, list[str]]:
    """How far a stored row is verified, and why not further.

    0  unverified   any of the conditions below fails
    1  verified     the value agrees with its quote (a table cell is its own quote), the number
                    is printed on its page next to its label, its period agrees with its column
                    header (for prose: the sentence names it), its currency is stated on the page
                    or by the document (or it has none), its sign is the printed one, it says whose
                    figure it is (a scope, with the segment/fund/... name where one is needed) and,
                    for a quantity, its unit, and no check failed or flagged it for review
    2  tied         verified, and a table total ties or an active formula passes with it
    A reviewer's approval makes a row verified. 'The digits occur on the page' alone is level 0."""
    if checks.get("reviewer") == "passed":
        tied = checks.get("table_total") == "passed" or checks.get("formula") == "passed"
        return (2 if tied else 1), []
    why: list[str] = []
    if checks.get("quote") not in ("from_cell", "passed"):
        why.append("quote")
    if checks.get("on_page") != "passed":
        why.append(f"on_page:{checks.get('on_page')}")
    if checks.get("period_header") != "passed":
        why.append(f"period:{checks.get('period_header')}")
    currency = str(checks.get("currency") or "")
    if not (currency in VERIFIED_CURRENCY or currency.startswith("inherited_from_document")):
        why.append(f"currency:{currency}")
    if checks.get("sign") == "direction_in_words":
        why.append("sign:direction_in_words")
    if checks.get("scope") not in (None, "stated"):
        why.append(f"scope:{checks.get('scope')}")
    if checks.get("unit") == "missing":
        why.append("unit:missing")
    if checks.get("scale") == "not_stated_for_column":
        why.append("scale:not_stated_for_column")
    if any(v == "failed" for k, v in checks.items() if k not in ("table_total",)):
        why.append("failed_check")
    if checks.get("table_total") == "failed":
        why.append("table_total:failed")
    if needs_review:
        why.append("needs_review")
    if why:
        return 0, why
    tied = checks.get("table_total") == "passed" or checks.get("formula") == "passed"
    return (2 if tied else 1), []


def verification_summary(checks: dict[str, Any]) -> bool:
    """True if the row is verified (level 1 or 2)."""
    return verification(checks)[0] >= 1


def feedback_lines(facts: list[CandidateFact], issues: list[Any], limit: int = 40) -> list[str]:
    lines = [f"{f.describe()}: {'; '.join(f.failures)}" for f in facts if f.failures]
    lines += [str(i) for i in issues]
    if len(lines) > limit:
        lines = lines[:limit] + [f"... and {len(lines) - limit} more"]
    return lines
