from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

UNIT_MULTIPLIERS: dict[str, Decimal] = {
    "units": Decimal("1"),
    "thousands": Decimal("1000"),
    "millions": Decimal("1000000"),
    "billions": Decimal("1000000000"),
    "trillions": Decimal("1000000000000"),
    "lakhs": Decimal("100000"),
    "crores": Decimal("10000000"),
}

UnitScale = Literal["units", "thousands", "millions", "billions", "trillions", "lakhs", "crores"]
Granularity = Literal[
    "point_in_time", "day", "month", "quarter", "half_year", "year", "inception_to_date"
]
# amount: money (scaled, has a currency); per_share: money per share (not scaled);
# percent, ratio: not scaled, no currency; count: shares, employees, subscribers... (scaled only
# by an explicit row scale); quantity: a physical quantity with a unit (tonnes, barrels, BCF,
# exabytes); date and text cells are never stored as numbers.
ValueType = Literal["amount", "per_share", "percent", "ratio", "count", "quantity", "date", "text"]
# Whose figure it is. consolidated: the document's reporting entity as a whole (the group, or the
# whole fund or bank in a single-entity report); standalone: the parent company alone; segment,
# subsidiary, fund, project: a part of the reporting entity, named in scope_name; other_entity:
# another organisation (an associate, a joint venture, a peer, a counterparty); external: an
# industry, market or macroeconomic figure; unknown: the document does not say.
Scope = Literal[
    "consolidated", "standalone", "segment", "subsidiary", "fund", "project", "other_entity", "external", "unknown"
]
NAMED_SCOPES = ("segment", "subsidiary", "fund", "project", "other_entity", "external")
StatementType = Literal["balance_sheet", "income_statement", "cash_flow", "changes_in_equity", "other"]
# as_at: a balance at a date (point in time); for_period: a flow over a period
PeriodKind = Literal["as_at", "for_period"]


class ExtractedEntity(BaseModel):
    name: str
    entity_type: str = "fund"
    parent_entity_name: str | None = None


class ExtractedObservation(BaseModel):
    """A figure that is NOT a cell of a table in `tables` (e.g. a number in a sentence)."""

    entity_name: str
    entity_type: str
    counterparty_name: str | None = None
    counterparty_type: str | None = None
    metric_name: str
    suggested_canonical_code: str
    category: str = "custom"
    value_type: ValueType
    value_raw: Decimal = Field(description="The number exactly as printed in raw_display, with the sign it is printed with, before applying unit_scale.")
    raw_display: str = Field(description="The exact text the number was read from, e.g. '$952 million' or '(1,237)'.")
    unit_scale: UnitScale
    unit: str | None = Field(default=None, description="For quantities and counts, what is measured or counted ('tonnes', 'barrels per day', 'subscribers', 'years', 'bps'); for a price per unit, the denominator ('per mmbtu').")
    currency: str | None = Field(description="ISO code if the document states it; null if it does not or for non-monetary values.")
    period_label_raw: str
    period_start: date
    period_end: date
    period_granularity: Granularity
    scope: Scope = Field(description="Whose figure it is; 'unknown' if the document does not say.")
    scope_name: str | None = Field(default=None, description="The segment, subsidiary, fund, project, other organisation or statistic's source, when scope is one of those.")
    breakdown: str | None = Field(default=None, description="Fund, plan, segment, asset class, tranche, region... the figure is for, if any.")
    statement_section: str | None = None
    source_page: int = Field(description="Page number from the excerpt header the figure was read from.")
    footnote_refs: list[str] = Field(default_factory=list)


class TableColumn(BaseModel):
    key: str = Field(description="Short id used in the rows' `cells`, e.g. 'c1'.")
    header: str = Field(description="Column header text as printed (join multi-line headers).")
    period_label: str | None = None
    period_kind: PeriodKind | None = Field(default=None, description="as_at for balances at a date ('As at 31 March 2026', a balance sheet column); for_period for flows over a period ('Year ended ...').")
    period_start: date | None = None
    period_end: date | None = None
    period_granularity: Granularity | None = None
    breakdown: str | None = Field(default=None, description="What else the column denotes: a fund, plan, asset class, segment, region, measure (e.g. 'Fair Value', 'Unfunded Commitments').")
    entity_name: str | None = Field(default=None, description="Only if this column belongs to a different reporting entity than the table.")
    scope: Scope | None = Field(default=None, description="Only if it differs from the table's (standalone and consolidated columns side by side, one column per segment or fund).")
    scope_name: str | None = None
    unit: str | None = None
    value_type: ValueType | None = Field(default=None, description="Only if every cell in the column has this type, e.g. a '% change' column.")


class TableRow(BaseModel):
    label: str = Field(description="Row label as printed.")
    group: str | None = Field(default=None, description="Heading the row sits under inside the table, e.g. 'Current assets'.")
    metric_code: str | None = Field(default=None, description="snake_case canonical code for the line item.")
    value_type: ValueType
    unit_scale: UnitScale | None = Field(default=None, description="Only if this row's scale differs from the table's (e.g. shares in thousands).")
    unit: str | None = Field(default=None, description="For quantities and counts: the unit ('tonnes', 'bcf', 'subscribers'); for a price per unit, the denominator ('per bbl').")
    currency: str | None = Field(default=None, description="Only if this row's currency differs from the table's.")
    breakdown: str | None = Field(default=None, description="Fund, plan, asset class, segment, tranche... the row is for, if any.")
    scope: Scope | None = Field(default=None, description="Only if this row's figures belong to another scope than the table's (a segment row).")
    scope_name: str | None = None
    counterparty_name: str | None = None
    period_label: str | None = Field(default=None, description="Only for rows that carry their own period (schedules).")
    period_start: date | None = None
    period_end: date | None = None
    period_granularity: Granularity | None = None
    source_page: int | None = Field(default=None, description="Only if the row is printed on a different page than the table's source_page (tables continued over a page break).")
    is_total: bool = False
    sum_of_rows: list[int] = Field(default_factory=list, description="0-based indices of the rows this row is the sum of, if it is a simple sum.")
    cells: dict[str, str] = Field(default_factory=dict, description="column key -> cell text exactly as printed, e.g. '(1,234)', '12.5%', '—'.")
    footnote_refs: list[str] = Field(default_factory=list)


class ExtractedLineItemTable(BaseModel):
    entity_name: str
    table_title: str
    statement_type: StatementType = Field(description="balance_sheet for a statement of financial position / net position or any table of balances at a date; income_statement, cash_flow, changes_in_equity; other for everything else.")
    statement_section: str | None = None
    scope: Scope = Field(description="Whose figures the table holds; 'unknown' if the document does not say.")
    scope_name: str | None = Field(default=None, description="The segment, subsidiary, fund, project or other organisation the table is for, when scope is one of those (the table title or section heading usually says).")
    currency: str | None = Field(description="ISO code if the document states it; null if not stated.")
    unit_scale: UnitScale = Field(description="Scale stated for the table's amounts ('units' if printed in full); for a table of quantities, their scale (MMT -> millions).")
    unit: str | None = Field(default=None, description="For a table of quantities, their unit ('tonnes' for MMT).")
    source_page: int
    columns: list[TableColumn] = Field(default_factory=list)
    rows: list[TableRow] = Field(default_factory=list)


class ExtractionBundleResult(BaseModel):
    entities: list[ExtractedEntity] = Field(default_factory=list)
    observations: list[ExtractedObservation] = Field(default_factory=list)
    tables: list[ExtractedLineItemTable] = Field(default_factory=list)
    notes: str = ""
