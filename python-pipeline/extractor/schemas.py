from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field, model_validator

PAREN_NEG_RE = re.compile(r"^\(\s*[\d,]+(?:\.\d+)?\s*\)$")

UNIT_MULTIPLIERS: dict[str, Decimal] = {
    "units": Decimal("1"),
    "thousands": Decimal("1000"),
    "millions": Decimal("1000000"),
    "billions": Decimal("1000000000"),
    "lakhs": Decimal("100000"),
    "crores": Decimal("10000000"),
}


class ExtractedEntity(BaseModel):
    name: str
    entity_type: str = "fund"
    parent_entity_name: str | None = None


class ExtractedObservation(BaseModel):
    entity_name: str
    entity_type: str = "fund"
    counterparty_name: str | None = None
    counterparty_type: str | None = None
    metric_name: str
    suggested_canonical_code: str
    category: str = "custom"
    value_type: str = "currency"
    value_raw: Decimal
    raw_display: str | None = None
    is_negative_parenthetical: bool = False
    unit_scale: Literal["units", "thousands", "millions", "billions", "lakhs", "crores"] = "units"
    currency: str | None = "USD"
    period_label_raw: str
    period_start: date | None = None
    period_end: date | None = None
    period_granularity: Literal[
        "point_in_time", "day", "month", "quarter", "half_year", "year", "inception_to_date"
    ] = "quarter"
    statement_section: str | None = None
    source_page: int = 1
    footnote_refs: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_parenthetical_negative(self) -> ExtractedObservation:
        if self.is_negative_parenthetical or (
            self.raw_display and PAREN_NEG_RE.match(self.raw_display.strip())
        ):
            if self.value_raw > 0:
                raise ValueError(
                    f"Parenthetical negative '{self.raw_display or self.value_raw}' "
                    f"for metric '{self.metric_name}' must have a non-positive value_raw, got {self.value_raw}"
                )
        return self


class ExtractedTableRow(BaseModel):
    line_label: str
    metric_code: str | None = None
    counterparty_name: str | None = None
    is_total_row: bool = False
    values: dict[str, Decimal] = Field(default_factory=dict)
    row_total: Decimal | None = None
    footnote_refs: list[str] = Field(default_factory=list)


class ExtractedLineItemTable(BaseModel):
    entity_name: str
    table_title: str
    statement_section: str | None = None
    currency: str | None = "USD"
    unit_scale: Literal["units", "thousands", "millions", "billions", "lakhs", "crores"] = "units"
    period_label_raw: str | None = None
    period_start: date | None = None
    period_end: date | None = None
    period_granularity: (
        Literal[
            "point_in_time",
            "day",
            "month",
            "quarter",
            "half_year",
            "year",
            "inception_to_date",
        ]
        | None
    ) = None
    column_headers: list[str] = Field(default_factory=list)
    rows: list[ExtractedTableRow] = Field(default_factory=list)
    reported_totals: dict[str, Decimal] = Field(default_factory=dict)
    source_page: int = 1
    tolerance_rel: float = 0.005
    tolerance_abs: float = 1.0

    @model_validator(mode="after")
    def validate_table_math(self) -> ExtractedLineItemTable:
        errors = check_table_math(self, self.tolerance_rel, self.tolerance_abs)
        if errors:
            raise ValueError("; ".join(errors))
        return self


def check_table_math(
    table: ExtractedLineItemTable, tol_rel: float = 0.005, tol_abs: float = 1.0
) -> list[str]:
    errors: list[str] = []
    non_total_rows = [r for r in table.rows if not r.is_total_row]

    # Vertical column sum checks
    for col, reported in table.reported_totals.items():
        col_vals = [r.values[col] for r in non_total_rows if col in r.values]
        if not col_vals:
            continue
        computed = sum(col_vals, Decimal("0"))
        diff = abs(computed - reported)
        allowed = max(Decimal(str(tol_abs)), Decimal(str(tol_rel)) * abs(reported))
        if diff > allowed:
            errors.append(
                f"Table '{table.table_title}' column '{col}' sum mismatch: "
                f"computed={computed} vs reported={reported} (diff={diff}, allowed={allowed})"
            )

    # Horizontal row sum checks
    for row in table.rows:
        if row.row_total is not None and len(row.values) > 1:
            computed_row = sum(row.values.values(), Decimal("0"))
            diff = abs(computed_row - row.row_total)
            allowed = max(Decimal(str(tol_abs)), Decimal(str(tol_rel)) * abs(row.row_total))
            if diff > allowed:
                errors.append(
                    f"Table '{table.table_title}' row '{row.line_label}' sum mismatch: "
                    f"computed={computed_row} vs reported={row.row_total}"
                )

    return errors


class ExtractionBundleResult(BaseModel):
    entities: list[ExtractedEntity] = Field(default_factory=list)
    observations: list[ExtractedObservation] = Field(default_factory=list)
    tables: list[ExtractedLineItemTable] = Field(default_factory=list)
    notes: str = ""
