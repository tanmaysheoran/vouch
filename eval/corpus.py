"""Scoring adapter for the external stress corpus (data/stress_corpus, git-ignored).

The corpus ships its own self-describing ground truth (ground_truth/<doc>.facts.json): one row
per fact with an XBRL / 990 / Treasury source tag, a plain label, period, currency, unit type
and the value in base units, plus `check.matched_text` (how the number is printed) and
`check.pages`. Each document prints thousands of numbers and only some are expected, so this
adapter reports recall and, among matched facts, the error classes. It never reports precision
or F1.

Matching, per expected fact, against the ledger rows of the same document:

  key       entity (issuer name with legal suffixes ignored, or a listed alias) and period
            (duration: start and end equal; instant: period_end equal to the instant date),
            then currency (null only matches null).
  value     the ledger's normalized value equals the value as printed (matched_text times the
            display scale; this is what the document says, e.g. 313,122 million for an
            unrounded source value of 313,121,685,246.84), or the unrounded source value, or
            lies within half a unit of the printed precision of it.
  metric    reported separately: "plausible" when the ledger metric shares a head concept or
            enough content words with the expected label/tag.

Short numbers can coincide by chance: a value match whose printed form has fewer than three
significant digits counts as found only if the metric is also plausible; otherwise it is
reported as `short_value_unconfirmed` and not counted in recall.

Each expected fact gets exactly one outcome, checked in this order:
  found                   right entity, period, currency and value
  scale_error             same digits at another power of ten
  sign_error              same magnitude, opposite sign
  currency_error          right entity, period and value, other currency
  period_error            right entity and value (>= 3 significant digits), other period
  entity_error            right period and value (>= 3 significant digits), other entity
  plausible_metric_other_value
                          right entity, period, currency and a plausible metric code, other value.
                          Not necessarily wrong: generic codes such as `revenue` also carry
                          segment or sub-line values, so this is reported, not counted as matched
  short_value_unconfirmed value match on a number printed with < 3 significant digits, metric not
                          plausible (could be coincidence)
  missing:<cause>         attributed from the exports, see attribute_miss():
      page_never_in_a_bundle
      page_in_bundle_number_not_in_parsed_text      (parser lost it, or it is only in an image)
      page_in_bundle_number_in_parsed_text_model_returned_nothing
      returned_only_in_a_table_not_as_observation
      returned_but_bundle_sent_to_review
      returned_but_overwritten_by_another_document
      returned_but_not_in_ledger_under_this_key      (lost in promotion, e.g. unique-key collision)
      unattributable_no_page
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

LEGAL_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "llc",
    "lp", "sa", "ag", "nv", "se", "asa", "as", "a", "s", "the", "group", "consolidated", "and",
}
UNIT_MULTIPLIERS = {
    "units": Decimal("1"), "thousands": Decimal("1000"), "millions": Decimal("1000000"),
    "billions": Decimal("1000000000"), "lakhs": Decimal("100000"), "crores": Decimal("10000000"),
}

# Words folded together before comparing an expected label with a ledger metric name.
SYNONYMS = {
    "revenues": "revenue", "sales": "revenue", "turnover": "revenue", "receipts": "revenue",
    "profit": "income", "earnings": "income", "profits": "income",
    "costs": "cost", "expenses": "expense", "expenditure": "expense", "expenditures": "expense",
    "outlays": "expense", "disbursements": "expense",
    "stockholders": "equity", "shareholders": "equity", "shareholder": "equity", "stockholder": "equity",
    "amortisation": "amortization", "eps": "per_share", "borrowings": "debt",
    "dividend": "dividends", "liability": "liabilities", "asset": "assets", "inventories": "inventory",
}
QUALIFIERS = {"before", "after", "change", "changes", "increase", "decrease", "paid", "received", "excess",
              "per_share", "current", "noncurrent", "comprehensive_income", "noncontrolling", "average",
              "diluted", "basic", "gain", "proceeds", "purchase", "purchases", "payments", "deferred"}
STOP = {"period", "parent", "portion", "of", "and", "the", "for", "to", "in", "on", "from", "total", "net", "a", "an", "by", "or",
        "with", "at", "us", "gaap", "ifrs", "full", "attributable", "loss", "col", "line", "part",
        "excluding", "including", "table", "amount", "value", "end", "year"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dec(v: Any) -> Decimal | None:
    if v is None:
        return None
    try:
        return Decimal(str(v))
    except InvalidOperation:
        return None


def norm_entity(s: str | None) -> str:
    s = (s or "").lower().replace("&", " and ").replace(".", "")
    toks = [t for t in re.sub(r"[^a-z0-9 ]+", " ", s).split() if t not in LEGAL_SUFFIXES]
    return " ".join(toks)


STRICT_FOLD = {"incorporated": "inc", "corporation": "corp", "company": "co", "limited": "ltd"}


def strict_entity(s: str | None) -> str:
    """Keeps legal suffixes, for issuers that differ only by them (Blue Owl Capital Inc. vs
    Blue Owl Capital Corporation are two companies)."""
    s = (s or "").lower().replace("&", " and ").replace(".", "")
    return " ".join(STRICT_FOLD.get(t, t) for t in re.sub(r"[^a-z0-9 ]+", " ", s).split() if t != "the")


_CASHFLOW = r"(net )?cash (flows? )?((provided by|from|generated by|generated from|used in|\(used in\)|provided)\s*)*"
PHRASES = [
    (r"cost of (goods and services sold|goods sold|sales|revenues?|products sold)", "cogs"),
    (r"liabilities,? (and|&) (stockholders|shareholders|partners)?'? ?(equity|capital|deficit)", "liabilities_and_equity"),
    (r"comprehensive income", "comprehensive_income"),
    (_CASHFLOW + r"operating activities|operating cash flows?", "operating_cash_flow"),
    (_CASHFLOW + r"investing activities|investing cash flows?", "investing_cash_flow"),
    (_CASHFLOW + r"financing activities|financing cash flows?", "financing_cash_flow"),
]


def words(text: str | None) -> list[str]:
    """Content words in order, synonyms and a few phrases folded; XBRL tags split at CamelCase."""
    if not text:
        return []
    if ":" in text and " " not in text:  # e.g. us-gaap:NetIncomeLoss
        text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text.split(":", 1)[1])
    text = text.lower()
    for pat, rep in PHRASES:
        text = re.sub(pat, f" {rep} ", text)
    out: list[str] = []
    for w in re.split(r"[^a-z0-9_]+", text):
        w = SYNONYMS.get(w, w)
        if len(w) > 1 and w not in STOP and not w.isdigit() and w not in out:
            out.append(w)
    if "per" in out and "share" in out:
        out = [w for w in out if w not in ("per", "share")] + ["per_share"]
    return out


def metric_plausible(expected: dict[str, Any], ledger_row: dict[str, Any]) -> bool:
    """Conservative heuristic, tried against the label, the source tag and the source's label:
    after folding synonyms and a few phrases (cost of sales/goods sold -> cogs, cash flows from
    operating activities -> operating_cash_flow, ...), the two share at least two content words
    covering half of the smaller set, or the ledger metric is a single word equal to the
    label's first content word ("Revenue from contracts with customers" ~ revenue), or both
    are the same single word ("Total assets" ~ total_assets but not other_financial_assets).
    "Operating income" is not plausible for operating_cash_flow or net_income; "Gross profit"
    is not plausible for net_income."""
    # Only the canonical code: metric display names are global in core.metric_definitions and
    # come from whichever document created the code first ("revenue" may read "IT Products
    # segment revenue"), so they say nothing about this row.
    lw = set(words((ledger_row.get("metric_code") or "").replace("_", " ")))
    if not lw:
        return False
    for text in (expected["metric"], expected.get("source_tag"), expected.get("companyfacts_label")):
        ew_list = words(text)
        ew = set(ew_list)
        if not ew:
            continue
        common = ew & lw
        if (ew ^ lw) & QUALIFIERS:  # "income before tax" is not "tax", "tax paid" is not "tax expense"
            continue
        if len(common) >= 2 and len(common) * 2 >= min(len(ew), len(lw)):
            return True
        if len(lw) == 1 and ew_list[0] in lw:
            return True
        if len(ew) == 1 and ew == lw:
            return True
    return False


def significant_digits(text: str | None) -> int:
    digits = re.sub(r"\D", "", text or "").lstrip("0")
    return len(digits)


def _printed_value(row: dict[str, Any]) -> tuple[Decimal, Decimal, int]:
    """(value as printed in base units, tolerance, significant digits of the printed form)."""
    source = Decimal(row["value"])
    check = row.get("check") or {}
    text = check.get("matched_text")
    if not text:
        return source, Decimal(0), significant_digits(row["value"])
    cleaned = re.sub(r"[^\d.]", "", text)
    try:
        printed = Decimal(cleaned)
    except InvalidOperation:
        return source, Decimal(0), significant_digits(row["value"])
    decimals = len(cleaned.split(".", 1)[1]) if "." in cleaned else 0
    factors = []
    assumed = check.get("display_scale_assumed")
    if isinstance(assumed, (int, float)):
        factors.append(Decimal(str(assumed)))
    factors += [Decimal(x) for x in ("1", "0.01", "1000", "1000000", "1000000000")]
    for f in factors:
        unit = f * (Decimal(10) ** -decimals)
        candidate = printed * f
        if abs(abs(source) - candidate) <= unit / 2:
            signed = -candidate if source < 0 else candidate
            return signed, unit / 2, significant_digits(cleaned)
    return source, Decimal(0), significant_digits(cleaned)


def load_expected(corpus_root: Path, corpus_doc: str, issuer: str, filename: str) -> list[dict[str, Any]]:
    """Expected rows for one document; `doc` is the uploaded filename, as stored in the ledger."""
    doc = filename
    data = json.loads((corpus_root / "ground_truth" / f"{corpus_doc}.facts.json").read_text())
    seen: set[tuple] = set()
    rows: list[dict[str, Any]] = []
    for r in data["facts"]:
        if not r.get("use_for_scoring"):
            continue
        key = (r["metric"], r["value"], r["period_start"], r["period_end"], r["currency"], r["unit_type"])
        if key in seen:  # the collector listed a few facts twice
            continue
        seen.add(key)
        printed, tol, sig = _printed_value(r)
        rows.append({
            "fact_id": r["fact_id"],
            "doc": doc,
            "metric": r["metric"],
            "source_tag": r.get("source_tag"),
            "companyfacts_label": (r.get("source") or {}).get("companyfacts_label"),
            "period_type": r["period_type"],
            "period_start": r["period_start"],
            "period_end": r["period_end"],
            "currency": r["currency"],
            "unit_type": r["unit_type"],
            "value": r["value"],
            "printed_value": str(printed),
            "tolerance": str(tol),
            "significant_digits": sig,
            "pages": (r.get("check") or {}).get("pages") or [],
            "entity_names": sorted({issuer, r.get("entity_as_printed_in_document") or issuer}),
            "verification": r["verification"],
            "independent": r["verification"] != "hand-read",
            "currency_basis": r.get("currency_basis"),
        })
    return rows


class Scorer:
    def __init__(self, observations: list[dict[str, Any]], extractions: list[dict[str, Any]],
                 bundles_by_doc: dict[str, list[dict[str, Any]]], nodes: list[dict[str, Any]],
                 aliases: dict[str, list[str]]) -> None:
        self.obs_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for o in observations:
            self.obs_by_doc[o["doc"]].append(o)
        self.all_obs = observations
        self.extractions = extractions
        self.bundles_by_doc = bundles_by_doc
        self.node_text_by_doc_page: dict[tuple[str, int], str] = defaultdict(str)
        for n in nodes:
            self.node_text_by_doc_page[(n["doc"], n["page_num"])] += " " + (n["raw_content"] or "")
        self.aliases = aliases
        self.ambiguous: set[str] = set()

    def set_issuers(self, issuers: list[str]) -> None:
        by_core: dict[str, set[str]] = defaultdict(set)
        for name in issuers:
            by_core[norm_entity(name)].add(strict_entity(name))
        self.ambiguous = {core for core, variants in by_core.items() if len(variants) > 1}

    # -- predicates --------------------------------------------------------
    def entity_ok(self, e: dict[str, Any], name: str | None) -> bool:
        names = e["entity_names"] + self.aliases.get(e["doc"], [])
        if any(norm_entity(x) in self.ambiguous for x in names):
            return strict_entity(name) in {strict_entity(x) for x in names}
        return norm_entity(name) in {norm_entity(x) for x in names}

    @staticmethod
    def period_ok(e: dict[str, Any], a: dict[str, Any]) -> bool:
        if e["period_type"] == "instant":
            return a["period_end"] == e["period_end"]
        return a["period_start"] == e["period_start"] and a["period_end"] == e["period_end"]

    @staticmethod
    def currency_ok(e: dict[str, Any], a: dict[str, Any]) -> bool:
        return (a.get("currency") or "").upper() == (e["currency"] or "").upper()

    @staticmethod
    def value_ok(e: dict[str, Any], v: Decimal | None) -> bool:
        if v is None:
            return False
        printed, tol, source = Decimal(e["printed_value"]), Decimal(e["tolerance"]), Decimal(e["value"])
        return v == printed or v == source or (tol > 0 and abs(v - source) <= tol)

    def scale_k(self, e: dict[str, Any], v: Decimal | None) -> int | None:
        if v is None or v == 0:
            return None
        for k in range(-12, 13):
            if k and self.value_ok(e, v * (Decimal(10) ** -k)):
                return k
        return None

    # -- supplementary figures (outside the matching rules above) ---------
    @staticmethod
    def _printed(a: dict[str, Any]) -> tuple[Decimal | None, int, bool]:
        """The ledger row's own printed number: (half a unit of its last printed digit in base
        units, significant digits, printed negative)."""
        disp = ((a.get("line_item_context") or {}).get("raw_display") or "").replace("\u2212", "-")
        m = re.search(r"\d[\d,\u00a0 ]*(?:\.(\d+))?", disp)
        if not m:
            return None, 0, False
        decimals = len(m.group(1)) if m.group(1) else 0
        mult = UNIT_MULTIPLIERS.get(a.get("unit_scale") or "units", Decimal(1))
        negative = "(" in disp or bool(re.search(r"(^|\s)-\s*\d", disp))
        return (Decimal(10) ** -decimals) * mult / 2, significant_digits(m.group(0)), negative

    def supplementary(self, e: dict[str, Any], outcome: dict[str, Any]) -> None:
        """Two figures reported next to the frozen statuses, never changing them:
        right_at_document_precision  not found, but a ledger row with the right entity, period
            and currency equals the expected value at the precision the document printed it
            (8,982.4 billion against 8,982,404 million), printed with >= 3 significant digits;
        ledger_equals_printed_sign   a sign_error whose ledger row carries the sign the page
            prints (parentheses), where the ground truth uses the XBRL convention."""
        rows = self.obs_by_doc.get(e["doc"], [])
        key = [a for a in rows if self.entity_ok(e, a["entity"]) and self.period_ok(e, a) and self.currency_ok(e, a)]
        source = Decimal(e["value"])
        if outcome["status"] != "found":
            for a in key:
                half, sig, _ = self._printed(a)
                v = _dec(a["value_normalized"])
                if half is not None and v is not None and sig >= 3 and abs(v - source) <= half:
                    outcome["right_at_document_precision"] = True
                    outcome["right_at_document_precision_metric_plausible"] = metric_plausible(e, a)
                    break
        if outcome["status"] == "sign_error":
            for a in key:
                v = _dec(a["value_normalized"])
                if v is not None and v != 0 and self.value_ok(e, -v):
                    _, _, printed_negative = self._printed(a)
                    outcome["ledger_equals_printed_sign"] = (v < 0) == printed_negative
                    break

    # -- scoring -----------------------------------------------------------
    def score_fact(self, e: dict[str, Any]) -> dict[str, Any]:
        rows = self.obs_by_doc.get(e["doc"], [])
        v = lambda a: _dec(a["value_normalized"])  # noqa: E731
        ent = [a for a in rows if self.entity_ok(e, a["entity"])]
        key = [a for a in ent if self.period_ok(e, a)]
        short = e["significant_digits"] < 3

        def out(status: str, a: dict[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
            return {"fact_id": e["fact_id"], "status": status, "metric_plausible": bool(a and metric_plausible(e, a)),
                    "ledger": _view(a), **extra}

        hits = [a for a in key if self.currency_ok(e, a) and self.value_ok(e, v(a))]
        if hits:
            plaus = [a for a in hits if metric_plausible(e, a)]
            if short and not plaus:
                return out("short_value_unconfirmed", hits[0])
            return out("found", (plaus or hits)[0], ledger_rows_with_value=len(hits))
        for a in key:
            k = self.scale_k(e, v(a))
            if k is not None and self.currency_ok(e, a) and (not short or metric_plausible(e, a)):
                return out("scale_error", a, power_of_ten=k)
        for a in key:
            if self.currency_ok(e, a) and v(a) is not None and v(a) != 0 and self.value_ok(e, -v(a)) \
                    and (not short or metric_plausible(e, a)):
                return out("sign_error", a)
        for a in key:
            if not self.currency_ok(e, a) and self.value_ok(e, v(a)) and (not short or metric_plausible(e, a)):
                return out("currency_error", a)
        if not short:
            for a in ent:
                if self.value_ok(e, v(a)):
                    return out("period_error", a, period_off_by_days=_days_off(e, a))
            for a in rows:
                if self.period_ok(e, a) and self.value_ok(e, v(a)):
                    return out("entity_error", a)
        plaus = [a for a in key if self.currency_ok(e, a) and metric_plausible(e, a)]
        if plaus and not short:
            # if the model did return the expected value under this key, another value won the
            # (entity, metric, period, currency, section) upsert: a promotion loss
            returned_obs, _ = self.model_returned(e)
            same_key = [r for r in returned_obs
                        if r["period"][1] == e["period_end"] and self.entity_ok(e, r["entity"])]
            return out("plausible_metric_other_value", plaus[0],
                       model_returned_expected_value_for_this_key=bool(same_key))
        cause, detail = self.attribute_miss(e)
        return {"fact_id": e["fact_id"], "status": "missing", "cause": cause, "detail": detail,
                "metric_plausible": False, "ledger": None}

    def attribute_miss(self, e: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Why an expected fact is not in the ledger, as far as the exports can tell."""
        pages = set(e["pages"])
        if not pages:
            return "unattributable_no_page", {}
        bundles = self.bundles_by_doc.get(e["doc"], [])
        covering = [b for b in bundles if pages & set(b.get("pages", []))]
        if not covering:
            return "page_never_in_a_bundle", {"pages": sorted(pages)}
        returned_obs, returned_table = self.model_returned(e)
        if returned_obs:
            in_review = all(r["review"] for r in returned_obs)
            if in_review:
                return "returned_but_bundle_sent_to_review", {"returned": returned_obs[:3]}
            overwritten = self._overwritten_by_other_doc(e)
            if overwritten:
                return "returned_but_overwritten_by_another_document", {"returned": returned_obs[:3], "now": overwritten}
            return "returned_but_not_in_ledger_under_this_key", {"returned": returned_obs[:3]}
        if returned_table:
            return "returned_only_in_a_table_not_as_observation", {"returned": returned_table[:3]}
        printed = e["printed_value"]
        text = " ".join(self.node_text_by_doc_page.get((e["doc"], p), "") for p in pages
                        if any(p in b.get("pages", []) for b in covering))
        digits_present = _printed_digits_in(text, e)
        if digits_present:
            return "page_in_bundle_number_in_parsed_text_model_returned_nothing", {"pages": sorted(pages)}
        return "page_in_bundle_number_not_in_parsed_text", {"pages": sorted(pages), "printed_value": printed}

    def model_returned(self, e: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Observations / table cells the model returned with this value (either sign). Searches
        every extraction of the document, since the value may be printed on several pages."""
        returned_obs: list[dict[str, Any]] = []
        returned_table: list[dict[str, Any]] = []
        for x in self.extractions:
            if x["doc"] != e["doc"]:
                continue
            rj = x["raw_json"] or {}
            for o in rj.get("observations", []):
                val = _dec(o.get("value_raw"))
                if val is None:
                    continue
                norm = val * UNIT_MULTIPLIERS.get(o.get("unit_scale") or "units", Decimal(1))
                if self.value_ok(e, norm) or self.value_ok(e, -norm):
                    returned_obs.append({"extraction_id": x["extraction_id"], "review": x["needs_human_review"],
                                         "metric": o.get("suggested_canonical_code"),
                                         "period": [o.get("period_start"), o.get("period_end")],
                                         "period_label": o.get("period_label_raw"), "entity": o.get("entity_name"),
                                         "unit_scale": o.get("unit_scale"), "value_raw": o.get("value_raw")})
            for t in rj.get("tables", []):
                mult = UNIT_MULTIPLIERS.get(t.get("unit_scale") or "units", Decimal(1))
                for row in t.get("rows", []):
                    for val in (row.get("values") or {}).values():
                        d = _dec(val)
                        if d is not None and (self.value_ok(e, d * mult) or self.value_ok(e, -d * mult)):
                            returned_table.append({"extraction_id": x["extraction_id"], "line": row.get("line_label")})
        return returned_obs, returned_table

    def _overwritten_by_other_doc(self, e: dict[str, Any]) -> dict[str, Any] | None:
        for a in self.all_obs:
            if a["doc"] != e["doc"] and self.period_ok(e, a) and self.currency_ok(e, a) \
                    and metric_plausible(e, a) and self.entity_ok(e, a["entity"]):
                return {"doc": a["doc"], "value_normalized": a["value_normalized"], "metric_code": a["metric_code"]}
        return None


def _printed_digits_in(text: str, e: dict[str, Any]) -> bool:
    if not text:
        return False
    flat = text.replace(",", "").replace("\u00a0", "")
    printed = abs(Decimal(e["printed_value"]))
    candidates = set()
    for f in (Decimal(1), Decimal(1000), Decimal(1000000), Decimal(1000000000), Decimal("0.01")):
        x = printed / f
        if x == x.to_integral_value():
            candidates.add(str(x.to_integral_value()))
        else:
            candidates.add(format(x.normalize(), "f"))
    return any(re.search(r"(?<![\d.])" + re.escape(c) + r"(?![\d])", flat) for c in candidates if len(c) >= 2)


def _days_off(e: dict[str, Any], a: dict[str, Any]) -> int | None:
    try:
        ends = abs((date.fromisoformat(a["period_end"]) - date.fromisoformat(e["period_end"])).days)
        if e["period_type"] == "instant" or not e["period_start"]:
            return ends
        starts = abs((date.fromisoformat(a["period_start"]) - date.fromisoformat(e["period_start"])).days)
        return max(starts, ends)
    except (TypeError, ValueError):
        return None


def _view(a: dict[str, Any] | None) -> dict[str, Any] | None:
    if not a:
        return None
    return {k: a.get(k) for k in ("observation_id", "entity", "metric_code", "metric_name", "value_raw", "unit_scale",
                                  "value_normalized", "currency", "period_start", "period_end", "source_page")}


STATUS_ORDER = ["found", "scale_error", "sign_error", "currency_error", "period_error", "entity_error",
                "plausible_metric_other_value", "short_value_unconfirmed", "missing"]


def summarize(outcomes: list[dict[str, Any]], expected: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {e["fact_id"]: e for e in expected}
    st = Counter(o["status"] for o in outcomes)
    causes = Counter(o.get("cause") for o in outcomes if o["status"] == "missing")
    n = len(outcomes)
    found = st["found"]
    matched = found + st["scale_error"] + st["sign_error"] + st["currency_error"]
    instants = [o for o in outcomes if by_id[o["fact_id"]]["period_type"] == "instant"]
    exact_source = sum(1 for o in outcomes if o["status"] == "found"
                       and _dec(o["ledger"]["value_normalized"]) == Decimal(by_id[o["fact_id"]]["value"]))
    return {
        "expected": n,
        "found": found,
        "recall": round(found / n, 4) if n else None,
        "found_with_plausible_metric": sum(1 for o in outcomes if o["status"] == "found" and o["metric_plausible"]),
        "recall_with_plausible_metric": round(
            sum(1 for o in outcomes if o["status"] == "found" and o["metric_plausible"]) / n, 4) if n else None,
        "matched_on_key_and_digits": matched,
        "exact_among_matched": round(found / matched, 4) if matched else None,
        "period_errors_within_7_days": sum(1 for o in outcomes if o["status"] == "period_error"
                                           and (o.get("period_off_by_days") or 99) <= 7),
        "found_equal_to_unrounded_source": exact_source,
        "status_counts": {k: st[k] for k in STATUS_ORDER if st[k]},
        "plausible_metric_other_value_but_model_returned_expected": sum(
            1 for o in outcomes if o["status"] == "plausible_metric_other_value"
            and o.get("model_returned_expected_value_for_this_key")),
        "missing_causes": dict(causes.most_common()),
        # supplementary, outside the frozen matching rules (see Scorer.supplementary)
        "supplementary": {
            "right_at_document_precision_not_found": sum(1 for o in outcomes if o.get("right_at_document_precision")),
            "recall_including_document_precision": round(
                (found + sum(1 for o in outcomes if o.get("right_at_document_precision"))) / n, 4) if n else None,
            "recall_with_plausible_metric_including_document_precision": round(
                (sum(1 for o in outcomes if o["status"] == "found" and o["metric_plausible"])
                 + sum(1 for o in outcomes if o.get("right_at_document_precision_metric_plausible"))) / n, 4) if n else None,
            "sign_errors_where_ledger_equals_printed_sign": sum(1 for o in outcomes if o.get("ledger_equals_printed_sign")),
        },
        "instants_expected": len(instants),
        "instants_without_period_end_match": sum(
            1 for o in instants if o["status"] in ("missing", "period_error", "entity_error", "short_value_unconfirmed")),
        "instants_value_found_at_other_period": sum(1 for o in instants if o["status"] == "period_error"),
        "instants_with_no_ledger_row_ending_on_that_date": sum(
            1 for o in instants if not o.get("ledger_rows_ending_on_instant")),
    }


def score_corpus(expected: list[dict[str, Any]], data: dict[str, Any], bundles_by_doc: dict[str, list[dict[str, Any]]],
                 aliases: dict[str, list[str]]) -> dict[str, Any]:
    scorer = Scorer(data["observations"], data["extractions"], bundles_by_doc, data["nodes"], aliases)
    scorer.set_issuers(sorted({n for e in expected for n in e["entity_names"]}))
    outcomes = [scorer.score_fact(e) for e in expected]
    for e, o in zip(expected, outcomes):
        scorer.supplementary(e, o)
    for e, o in zip(expected, outcomes):
        if e["period_type"] == "instant":
            o["ledger_rows_ending_on_instant"] = sum(
                1 for a in scorer.obs_by_doc.get(e["doc"], [])
                if scorer.entity_ok(e, a["entity"]) and a["period_end"] == e["period_end"])
    by_doc: dict[str, Any] = {}
    for doc in sorted({e["doc"] for e in expected}):
        ids = {e["fact_id"] for e in expected if e["doc"] == doc}
        by_doc[doc] = summarize([o for o in outcomes if o["fact_id"] in ids], [e for e in expected if e["doc"] == doc])
    indep_ids = {e["fact_id"] for e in expected if e["independent"]}
    return {
        "note": "Recall only. Each document prints far more numbers than are expected, so unmatched "
                "ledger rows are not errors and no precision/F1 is reported.",
        "all": summarize(outcomes, expected),
        "independent_sources": summarize([o for o in outcomes if o["fact_id"] in indep_ids],
                                         [e for e in expected if e["independent"]]),
        "hand_read": summarize([o for o in outcomes if o["fact_id"] not in indep_ids],
                               [e for e in expected if not e["independent"]]),
        "by_doc": by_doc,
        "outcomes": outcomes,
    }
