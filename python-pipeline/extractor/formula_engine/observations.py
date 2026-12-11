"""Observed grain and eligibility shared by formula discovery, backtests and validation."""

from datetime import date
from typing import NamedTuple


class ObservationSlice(NamedTuple):
    start: date
    end: date
    granularity: str
    currency: str
    scope: str
    scope_name: str
    unit: str
    value_type: str

    @property
    def period(self) -> tuple[date, date, str]:
        """Independent evidence: a second scope, unit or currency is still the same period."""
        return self.start, self.end, self.granularity


def candidate_slice(fact) -> ObservationSlice | None:
    scope = (fact.scope or "").strip()
    name = (fact.scope_name or "").strip()
    if not scope or scope == "unknown" or fact.counterparty_name or (fact.dimensions.keys() - {"table"}):
        return None
    if scope not in ("consolidated", "standalone") and not name:
        return None
    return ObservationSlice(
        fact.period_start, fact.period_end, fact.granularity, fact.currency or "",
        scope, name, (fact.unit or "").strip(), fact.value_type or "",
    )


def observation_slice(row) -> ObservationSlice:
    return ObservationSlice(
        row["period_start"], row["period_end"], row["period_granularity"], row["currency"],
        row["scope"], row["scope_name"], row["unit"], row["value_type"],
    )


SLICE_COLUMNS = "period_start, period_end, period_granularity, currency, scope, scope_name, unit, value_type"


def observation_groups(where: str = "TRUE") -> str:
    # Keep ambiguous codes as NULL rather than dropping their period from a time series.
    # A review-only value is ineligible; a conflicting value still makes its group ambiguous.
    return f"""
        SELECT o.entity_id, e.canonical_name AS entity_name, e.entity_type, m.canonical_code AS metric_code,
               o.period_start, o.period_end, o.period_granularity,
               COALESCE(o.currency, '') AS currency,
               btrim(o.scope) AS scope,
               COALESCE(btrim(o.scope_name), '') AS scope_name,
               COALESCE(btrim(o.unit), '') AS unit, COALESCE(o.value_type, '') AS value_type,
               CASE WHEN min(o.value_normalized) = max(o.value_normalized)
                         AND min(o.value_normalized) NOT IN ('NaN'::numeric, 'Infinity'::numeric, '-Infinity'::numeric)
                         AND bool_or(NOT o.needs_review)
                    THEN min(o.value_normalized) END AS value_normalized
        FROM core.metric_observations o
        JOIN core.entities e USING (entity_id)
        JOIN core.metric_definitions m USING (metric_id)
        WHERE o.counterparty_entity_id IS NULL
          AND (o.dimensions - 'table') = '{{}}'::jsonb
          AND NULLIF(btrim(o.scope), '') <> 'unknown'
          AND (btrim(o.scope) IN ('consolidated', 'standalone') OR NULLIF(btrim(o.scope_name), '') IS NOT NULL)
          AND ({where})
        GROUP BY o.entity_id, e.canonical_name, e.entity_type, m.canonical_code,
                 o.period_start, o.period_end, o.period_granularity,
                 COALESCE(o.currency, ''), btrim(o.scope),
                 COALESCE(btrim(o.scope_name), ''), COALESCE(btrim(o.unit), ''), COALESCE(o.value_type, '')
    """
