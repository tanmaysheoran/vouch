from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import os
import re
import subprocess
import tempfile
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import instructor
import litellm

from extractor.formula_engine.discovery import FormulaDiscoveryResponse, ProposedFormula
from extractor.llm_replay import (
    create_replay_store,
    normalize_formula_context,
    normalize_prompt_context,
)
from extractor.retrieval import ExtractionBundle
from extractor.resolver import normalize_period
from extractor.schemas import (
    ExtractedEntity,
    ExtractedLineItemTable,
    ExtractedObservation,
    ExtractionBundleResult,
    TableColumn,
    TableRow,
)
from shared.config import LLMConfig, VisionConfig

logger = logging.getLogger(__name__)


def _mime_for_path(p: Path) -> str:
    ext = p.suffix.lower()
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    return "image/jpeg"


def _render_pdf_page_sync(doc_id: str, pdf_path: str, page_num: int, dpi: int) -> Path | None:
    data_dir = os.getenv("VOUCH_DATA_DIR", "/data")
    out_dir = Path(data_dir) / "rendered_pages" / doc_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_prefix = out_dir / f"page_{page_num}"
    jpg_path = Path(f"{out_prefix}.jpg")
    if jpg_path.exists():
        return jpg_path
    # Two bundles can request a page at once. Publish only a complete JPG; a
    # concurrent reader must never hash (or send) a partially written image.
    with tempfile.TemporaryDirectory(dir=out_dir) as temp_dir:
        temp_prefix = Path(temp_dir) / "page"
        proc = subprocess.run(
            [
                "pdftoppm", "-jpeg", "-r", str(dpi), "-f", str(page_num),
                "-l", str(page_num), "-singlefile", pdf_path, str(temp_prefix),
            ],
            capture_output=True,
            check=False,
        )
        temp_image = temp_prefix.with_suffix(".jpg")
        if proc.returncode == 0 and temp_image.exists():
            temp_image.replace(jpg_path)
            return jpg_path
    return None


async def _render_bundle_images(
    bundle: ExtractionBundle,
    vision_cfg: VisionConfig,
    model_tier: str,
) -> list[tuple[str, str]]:
    mode = (vision_cfg.attach_page_images or "smart").lower()
    should_attach = False
    if model_tier == "vision" or bundle.has_visual_content or bool(bundle.image_paths):
        should_attach = mode != "off"
    elif mode == "always":
        should_attach = True
    elif mode == "smart" and bundle.has_table:
        should_attach = True

    if not should_attach:
        return []

    max_imgs = max(1, vision_cfg.max_images_per_bundle)
    selected_paths: list[Path] = []
    seen_paths: set[str] = set()

    for raw_p in bundle.image_paths:
        p = Path(raw_p)
        if p.exists() and str(p) not in seen_paths:
            selected_paths.append(p)
            seen_paths.add(str(p))
            if len(selected_paths) >= max_imgs:
                break

    if len(selected_paths) < max_imgs and bundle.file_path:
        src = Path(bundle.file_path)
        if src.exists() and src.suffix.lower() == ".pdf":
            candidate_pages = bundle.page_nums or sorted({n.page_num for n in bundle.nodes})
            needed = [p for p in candidate_pages if len(selected_paths) < max_imgs][:max_imgs]
            rendered = await asyncio.gather(
                *[
                    asyncio.to_thread(
                        _render_pdf_page_sync,
                        str(bundle.doc_id),
                        str(src),
                        p_num,
                        vision_cfg.render_dpi,
                    )
                    for p_num in needed
                ]
            )
            for p_opt in rendered:
                if p_opt is not None and str(p_opt) not in seen_paths:
                    selected_paths.append(p_opt)
                    seen_paths.add(str(p_opt))
                    if len(selected_paths) >= max_imgs:
                        break

    encoded: list[tuple[str, str]] = []
    for p in selected_paths[:max_imgs]:
        encoded.append((_mime_for_path(p), base64.b64encode(p.read_bytes()).decode("ascii")))
    return encoded


class ModelAgnosticLLMClient:
    """100% model-agnostic extraction & formula inference client backed by LiteLLM + Instructor."""

    def __init__(
        self,
        cfg: LLMConfig,
        mock_mode: bool = False,
        vision_cfg: VisionConfig | None = None,
    ) -> None:
        self.cfg = cfg
        self.mock_mode = mock_mode
        self.vision_cfg = vision_cfg or VisionConfig()
        self._replay = create_replay_store(cfg.replay_mode, cfg.replay_dir)
        offline = self._replay is not None and self._replay.mode == "replay"
        if not mock_mode and not offline:
            litellm.drop_params = True
        self._client = None if mock_mode or offline else instructor.from_litellm(litellm.acompletion)

    def _model_for_tier(self, tier: str) -> str:
        if tier == "triage":
            return self.cfg.triage_model
        if tier == "fallback":
            return self.cfg.fallback_reasoning_model
        if tier == "vision":
            return self.cfg.vision_model
        if tier == "formula":
            return self.cfg.formula_inference_model
        return self.cfg.primary_model

    async def extract_bundle(
        self,
        bundle: ExtractionBundle,
        model_tier: str = "primary",
        error_feedback: list[str] | None = None,
        retry_of: str | None = None,
    ) -> tuple[ExtractionBundleResult, dict[str, Any]]:
        """`retry_of` identifies the answer a retry follows (a hash of the first attempt's normalized
        response, or of its error). Recordings key a retry on it rather than on the feedback text,
        so a change to the wording of a check message does not turn a replay into a miss."""
        if self.mock_mode and self._replay is None:
            return _mock_extract_bundle(bundle, model_tier, error_feedback)
        mock_key = (
            {
                "kind": "extract",
                "model": f"mock/{model_tier}",
                "tier": model_tier,
                "prompt_context": normalize_prompt_context(bundle.render_prompt_context()),
                **_retry_key(error_feedback, retry_of),
            }
            if self.mock_mode
            else None
        )
        if self.mock_mode and self._replay.mode == "record":
            async def _mock_call() -> tuple[ExtractionBundleResult, dict[str, Any]]:
                return _mock_extract_bundle(bundle, model_tier, error_feedback)

            return await self._replay.call(
                mock_key,
                ExtractionBundleResult,
                _mock_call,
                _bundle_record_extra(bundle, bundle.render_prompt_context(), error_feedback, []),
            )
        # Below: a real request. In mock mode this is only reached when replaying, so the
        # request is built (to compute its key) but never sent; real and mock recordings
        # can both be replayed in the mock stack.

        model_name = self._model_for_tier(model_tier)
        system_prompt = (
            "You are a precision financial data extractor. Report only figures that are printed in the "
            "provided excerpts or attached page images, with the entity, period, currency and unit scale the "
            "document states for them. Never fabricate or compute numbers.\n"
            "Rules:\n"
            "1. Use one clean canonical entity name per reporting organization (e.g. 'Infosys Limited', "
            "'Asian Development Bank', 'CalPERS') and an accurate entity_type ('company', 'development_bank', "
            "'pension_fund', 'fund', 'tranche', 'project', 'recipient', 'government', 'foundation').\n"
            "2. TABLES: put every financial table in `tables`, transcribed rather than summarized. State the "
            "table's unit_scale and currency ONCE on the table (currency null if the document does not state "
            "one), its entity_name, statement_type (balance_sheet for any statement or table of balances at a "
            "date, income_statement, cash_flow, changes_in_equity, other), its scope and the page number shown "
            "in the excerpt header as source_page.\n"
            "   - scope says whose figures they are, always: consolidated (the reporting entity as a whole), "
            "standalone (the parent company alone), segment, subsidiary, fund, project (a part of it), "
            "other_entity (an associate, joint venture, peer or other organisation), external (an industry, "
            "market or macro statistic), or unknown when the document does not say. For segment, subsidiary, "
            "fund, project, other_entity and external give scope_name: the segment, subsidiary, fund, facility "
            "or organisation (the table title or section heading usually names it, e.g. 'Reliance Retail', "
            "'JRF', 'Ulaanbaatar Urban Services Investment Program'). A column or row whose figures belong to a "
            "different scope than the table's states its own scope and scope_name.\n"
            "   - Quantities that are not money (production in tonnes, barrels, BCF, exabytes, subscribers, "
            "employees, years) get value_type quantity or count and a `unit` ('tonnes', 'barrels per day', "
            "'subscribers'); a table of quantities states their scale and unit once on the table ('(In MMT)' = "
            "unit_scale millions, unit 'tonnes'). A price per unit is an amount with its currency and the "
            "denominator as unit ('per mmbtu').\n"
            "   - `columns`: one entry per value column with a short key (c1, c2, ...), the header text exactly "
            "as printed, and what the column denotes: its period (ISO period_start, period_end, "
            "period_granularity) with period_kind as_at for a balance at a date (point_in_time, start == end; "
            "'As at 31st March, 2026') or for_period for a flow ('Year ended'), taken from the header the column "
            "sits under (read the header order on the page: some documents print the older year first), and, "
            "if it is not just a period, a `breakdown` (fund, plan, asset class, segment, region, or a measure "
            "such as 'Fair Value'). A column of percentages or per-share values gets value_type on the column. "
            "Transcribe change columns ('Increase/(Decrease)', 'Y-o-Y Change') like any other column, with the "
            "header as printed.\n"
            "   - `rows`: one entry per line item, label exactly as printed (including any part wrapped onto the "
            "next line; never invent a placeholder such as 'Unlabeled line item' - skip a row that has no label), "
            "the heading it sits under as `group`, a snake_case metric_code naming the concept, used only to group "
            "the same concept across documents (revenue, cost_of_revenue, gross_profit, operating_income, "
            "net_income, total_assets, total_liabilities, total_equity, cash_and_equivalents, "
            "operating_cash_flow, ...), value_type (amount, per_share, percent, ratio, count, quantity, date, "
            "text), and `cells`: column key -> the cell text EXACTLY as printed (keep '(1,234)', '12.5%', '—', "
            "and a footnote marker as printed, e.g. '$0²'). Do not "
            "convert, rescale or re-type cell numbers. If a row is a simple sum of other rows, list their "
            "0-based indices in sum_of_rows. Rows whose period or scale differs from the columns' (schedules, "
            "shares in thousands) state it on the row; a table continued over a page break is one table whose "
            "rows on the next page give that page as source_page; a table continued from an earlier page keeps "
            "the unit_scale and currency stated there (or in its section heading), even if the continuation "
            "page does not repeat them.\n"
            "   - In a schedule whose rows are recipients, tranches or projects, metric_code names the measure "
            "(e.g. disbursement_amount, committed_amount), the recipient goes in counterparty_name and the "
            "tranche or project in breakdown.\n"
            "   - Do NOT repeat table cells in `observations`.\n"
            "3. OBSERVATIONS: only for figures that are not in a table you returned (numbers in sentences, "
            "charts), each with its scope (and scope_name) as for tables. metric_name is the words the "
            "document uses for the figure. value_raw is the number as printed before scaling, raw_display the exact text it was "
            "read from (e.g. '$952 million', '(2.5)'), unit_scale the scale that text states, source_page the "
            "page in the excerpt header. A figure printed in parentheses, like '(2.5)', is negative: value_raw "
            "-2.5 and raw_display '(2.5)'. Never add a sign that is not printed: a figure whose direction is "
            "given in words ('net cash used in investing activities was 3,094') is reported as printed, 3,094. "
            "Report each figure once; if the same amount is printed both in "
            "words and in parentheses, report the parenthesized form. Always give ISO period_start, period_end and period_granularity "
            "(Indian FY 2025-26 = 2025-04-01..2026-03-31; a fiscal year ending June 30, 2024 = "
            "2023-07-01..2024-06-30).\n"
            "4. Currency: ISO code (USD, INR, EUR, ...) only where the document states it; null otherwise and "
            "for percentages, ratios and counts. Percentages, ratios and per-share values are never scaled.\n"
            "5. When page images are attached, use them to recover column headers, captions with units, and "
            "figures the text lost.\n"
            "6. If an excerpt contains no concrete financial figures (TOC, boilerplate), return empty lists.\n"
            "Always return your answer strictly by calling the provided ExtractionBundleResult tool; never reply in plain text."
        )
        prompt_context = bundle.render_prompt_context(max_chars=bundle.max_chars)
        user_text = prompt_context
        if error_feedback:
            user_text += (
                "\n\nYOUR PREVIOUS ANSWER FAILED THESE CHECKS. Return the full answer again with these fixed "
                "(quote the exact cell or text each number comes from, cite the page it is on, give every "
                "table column a period):\n"
                + "\n".join(f"- {e}" for e in error_feedback)
            )

        images = await _render_bundle_images(bundle, self.vision_cfg, model_tier)
        user_content: Any = user_text
        if images:
            blocks: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
            for mime, b64 in images:
                blocks.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"},
                    }
                )
            user_content = blocks

        kwargs: dict[str, Any] = {
            "model": model_name,
            "response_model": ExtractionBundleResult,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "max_retries": self.cfg.max_retries,
            "max_tokens": self.cfg.max_tokens,
            "reasoning_effort": "medium" if model_tier == "fallback" else "low",
            "timeout": self.cfg.timeout_seconds,
        }
        if self.cfg.api_base:
            kwargs["api_base"] = self.cfg.api_base
        if self.cfg.api_key_env:
            api_key = os.getenv(self.cfg.api_key_env, "")
            if api_key:
                kwargs["api_key"] = api_key

        async def _call() -> tuple[ExtractionBundleResult, dict[str, Any]]:
            result, raw_completion = await self._client.chat.completions.create_with_completion(
                **kwargs
            )
            return result, _extract_usage(raw_completion, model_name, self.cfg.api_base)

        if self._replay is None:
            return await _call()
        image_hashes = [hashlib.sha256(b64.encode("ascii")).hexdigest() for _, b64 in images]
        return await self._replay.call(
            {
                "kind": "extract",
                "model": model_name,
                "tier": model_tier,
                "system_prompt": system_prompt,
                "prompt_context": normalize_prompt_context(prompt_context),
                **_retry_key(error_feedback, retry_of),
                "images": image_hashes,
                "params": {
                    k: kwargs[k]
                    for k in ("max_retries", "max_tokens", "reasoning_effort", "api_base")
                    if k in kwargs
                },
            },
            ExtractionBundleResult,
            _call,
            _bundle_record_extra(bundle, user_text, error_feedback, image_hashes),
            alternatives=[mock_key] if self.mock_mode else None,
        )

    async def infer_formulas(
        self, context: dict[str, Any]
    ) -> tuple[FormulaDiscoveryResponse, dict[str, Any]]:
        if self.mock_mode and self._replay is None:
            return _mock_infer_formulas(context)
        norm_context, id_map = normalize_formula_context(context)
        mock_key = {"kind": "formula", "model": "mock/formula", "tier": "formula", "context": norm_context}
        if self.mock_mode and self._replay.mode == "record":
            async def _mock_call() -> tuple[FormulaDiscoveryResponse, dict[str, Any]]:
                return _mock_infer_formulas(context)

            return await self._replay.call(
                mock_key, FormulaDiscoveryResponse, _mock_call, {"context": context}, id_map
            )

        model_name = self._model_for_tier("formula")
        system_prompt = (
            "You are a quantitative financial analyst. Inspect the discovered canonical metrics, "
            "existing formulas, and sample observed data matrix. Propose deterministic accounting and "
            "financial validation formulas using ONLY exact canonical_code identifiers from `metrics` "
            "and safe arithmetic operators (+, -, *, /, abs, min, max, round, sum). Prefer universal "
            "accounting identities that hold on same-currency slices (e.g. gross_profit = revenue - cost_of_revenue, "
            "total_assets = total_liabilities + total_equity, operating_income = gross_profit - operating_expenses, "
            "net_change_in_fiduciary_net_position = total_additions - total_deductions). "
            "Look for repeated arithmetic across distinct periods or entities with comparable scope and granularity. "
            "A comparable_slices count is per metric; verify inputs and target actually appear together. "
            "Prefer at least min_backtest_samples supporting slices; avoid one-off coincidences and aliases. "
            "Review supported_identities first: these are preliminary accounting checks against unambiguous rows "
            "across the ledger, shown with passing and complete slice counts. Recommend sound checks from this list "
            "and look for others in the sample matrix. Full backtesting happens after your proposal. "
            "Use the observed signs and exact printed metric codes, which can differ from the examples. "
            "If newly discovered metrics allow refining an existing active formula, set refines_formula_id to that formula_id.\n"
            "Always return your answer strictly by calling the provided FormulaDiscoveryResponse tool; never reply in plain text."
        )
        kwargs: dict[str, Any] = {
            "model": model_name,
            "response_model": FormulaDiscoveryResponse,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": norm_context},
            ],
            "max_retries": self.cfg.max_retries,
            "max_tokens": self.cfg.max_tokens,
            "reasoning_effort": "medium",
            "timeout": self.cfg.timeout_seconds,
        }
        if self.cfg.api_base:
            kwargs["api_base"] = self.cfg.api_base
        if self.cfg.api_key_env:
            api_key = os.getenv(self.cfg.api_key_env, "")
            if api_key:
                kwargs["api_key"] = api_key

        async def _call() -> tuple[FormulaDiscoveryResponse, dict[str, Any]]:
            result, raw_completion = await self._client.chat.completions.create_with_completion(
                **kwargs
            )
            by_ref = {ref: formula_id for formula_id, ref in id_map.items()}
            for formula in result.formulas:
                if formula.refines_formula_id in by_ref:
                    formula.refines_formula_id = by_ref[formula.refines_formula_id]
            return result, _extract_usage(raw_completion, model_name, self.cfg.api_base)

        if self._replay is None:
            return await _call()
        return await self._replay.call(
            {
                "kind": "formula",
                "model": model_name,
                "tier": "formula",
                "system_prompt": system_prompt,
                "context": norm_context,
                "params": {
                    k: kwargs[k]
                    for k in ("max_retries", "max_tokens", "reasoning_effort", "api_base")
                    if k in kwargs
                },
            },
            FormulaDiscoveryResponse,
            _call,
            {"context": context, "system_prompt": system_prompt, "prompt": norm_context},
            id_map,
            alternatives=[mock_key] if self.mock_mode else None,
        )


def _retry_key(error_feedback: list[str] | None, retry_of: str | None) -> dict[str, Any]:
    if retry_of is not None:
        return {"retry_of": retry_of}
    return {"error_feedback": [normalize_prompt_context(e) for e in error_feedback or []]}


def _bundle_record_extra(
    bundle: ExtractionBundle,
    user_text: str,
    error_feedback: list[str] | None,
    image_hashes: list[str],
) -> dict[str, Any]:
    return {
        "doc_id": str(bundle.doc_id),
        "filename": bundle.filename,
        "bundle_index": bundle.bundle_index,
        "pages": list(bundle.page_nums),
        "node_ids": [str(n.node_id) for n in bundle.nodes],
        "error_feedback": list(error_feedback or []),
        "image_sha256": image_hashes,
        "prompt": user_text,
    }


def _extract_usage(
    completion: Any, model_name: str, api_base: str | None = None
) -> dict[str, Any]:
    usage_obj = getattr(completion, "usage", None)
    prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage_obj, "completion_tokens", 0) or 0)
    # Price the requested deployment, even when the response reports a different alias.
    # Use exact catalog entries: provider fallbacks can price a different model.
    price_key = model_name
    if model_name.startswith("openai/"):
        name = model_name.removeprefix("openai/")
        host = urlsplit(api_base or "").hostname or ""
        if host.endswith(".openai.azure.com"):
            price_key = f"azure/{name}"
        elif host in ("", "api.openai.com") and price_key not in litellm.model_cost:
            price_key = name
    rates = litellm.model_cost.get(price_key, {})
    input_rate = rates.get("input_cost_per_token")
    output_rate = rates.get("output_cost_per_token")
    if prompt_tokens > 272_000:
        input_rate = rates.get("input_cost_per_token_above_272k_tokens", input_rate)
        output_rate = rates.get("output_cost_per_token_above_272k_tokens", output_rate)
    cost = None
    if usage_obj is not None and input_rate is not None and output_rate is not None:
        cost = input_rate * prompt_tokens + output_rate * completion_tokens
    else:
        logger.warning("LLM cost unknown for %s: no exact token rates or usage", price_key)
    return {
        "model_used": model_name,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": cost,
    }


# =============================================================================
# Deterministic Offline Mock Extractor (MOCK_LLM_MODE=true for E2E & CI tests)
# =============================================================================

_METRIC_ALIASES = {
    "revenue": ("Revenue", "revenue", "income_statement"),
    "cost of revenue": ("Cost of Revenue", "cost_of_revenue", "income_statement"),
    "gross profit": ("Gross Profit", "gross_profit", "income_statement"),
    "operating expenses": ("Operating Expenses", "operating_expenses", "income_statement"),
    "operating income": ("Operating Income", "operating_income", "income_statement"),
    "interest expense": ("Interest Expense", "interest_expense", "income_statement"),
    "tax expense": ("Tax Expense", "tax_expense", "income_statement"),
    "depreciation & amortization": (
        "Depreciation & Amortization",
        "depreciation_amortization",
        "income_statement",
    ),
    "ebitda": ("EBITDA", "ebitda", "income_statement"),
    "net income": ("Net Income", "net_income", "income_statement"),
    "advisory fee offset": ("Advisory Fee Offset", "advisory_fee_offset", "fund_metric"),
}


_PERIOD_HEADER_RE = re.compile(r"(?i)Q[1-4]\s*20\d{2}|FY20\d{2}")


def _mock_period(label: str) -> dict[str, Any]:
    start, end, gran = normalize_period(label)
    return {"period_start": start, "period_end": end, "period_granularity": gran}


def _mock_extract_bundle(
    bundle: ExtractionBundle,
    model_tier: str,
    error_feedback: list[str] | None,
) -> tuple[ExtractionBundleResult, dict[str, Any]]:
    """Offline stand-in for the model: understands only the original synthetic fixtures'
    table shapes. Like the real model it transcribes tables (cell text as printed) and returns
    free-standing observations only for figures outside tables."""
    text = bundle.render_prompt_context()
    lower = text.lower()

    entity_name = "Apex Infra Fund II"
    if "apex infrastructure fd. 2" in lower:
        entity_name = "Apex Infrastructure Fd. 2"
    elif "apex infra fund i" in lower and "fund ii" not in lower:
        entity_name = "Apex Infra Fund I"

    unit_scale = "millions" if "in $ millions" in lower or "in millions" in lower else "units"

    entities = [ExtractedEntity(name=entity_name, entity_type="fund")]
    observations: list[ExtractedObservation] = []
    tables: list[ExtractedLineItemTable] = []

    for node in sorted(bundle.nodes, key=lambda n: n.page_num):
        if node.node_type != "table":
            continue
        lines = [ln.strip() for ln in node.raw_content.splitlines() if "|" in ln]
        if len(lines) < 3:
            continue
        headers = [c.strip() for c in lines[0].strip("|").split("|")]
        period_cols = [(i, h) for i, h in enumerate(headers) if i > 0 and _PERIOD_HEADER_RE.search(h)]

        # Case 1: Financial Statement table (Metric | Q1 2025 | Q2 2025 ...)
        if period_cols:
            columns = []
            for i, h in period_cols:
                try:
                    columns.append(TableColumn(key=f"c{i}", header=h, period_label=h, **_mock_period(h)))
                except ValueError:
                    continue
            rows = []
            for row_ln in lines[2:]:
                cells = [c.strip() for c in row_ln.strip("|").split("|")]
                if len(cells) < 2:
                    continue
                label = cells[0]
                key = label.lower()
                _display, code, _cat = _METRIC_ALIASES.get(
                    key, (label, re.sub(r"[^a-z0-9]+", "_", key).strip("_"), "custom")
                )
                rows.append(TableRow(
                    label=label,
                    metric_code=code,
                    value_type="amount",
                    is_total=("total" in key or "net income" in key or "gross profit" in key),
                    cells={c.key: cells[int(c.key[1:])] for c in columns if int(c.key[1:]) < len(cells)},
                ))
            tables.append(ExtractedLineItemTable(statement_type="other", scope="consolidated",
                entity_name=entity_name,
                table_title=node.proxy_text or "Financial Summary",
                statement_section=node.section_path or "Financial Summary",
                currency="USD",
                unit_scale=unit_scale,  # type: ignore[arg-type]
                source_page=node.page_num,
                columns=columns,
                rows=rows,
            ))

        # Case 2: Disbursement schedule (Recipient | Tranche | Period | Amount | Notes), one table per node
        elif any("recipient" in h.lower() for h in headers):
            rows = []
            for row_ln in lines[2:]:
                cells = [c.strip() for c in row_ln.strip("|").split("|")]
                if len(cells) < 4 or not re.search(r"\d", cells[3]):
                    continue
                recipient, tranche, period_lbl, amount = cells[0], cells[1], cells[2], cells[3]
                try:
                    period = _mock_period(period_lbl)
                except ValueError:
                    continue
                if recipient.lower().startswith("total"):
                    components = [i for i, r in enumerate(rows) if not r.is_total]
                    rows.append(TableRow(label=recipient, metric_code="disbursement_amount", value_type="amount",
                                         is_total=True, sum_of_rows=components, period_label=period_lbl,
                                         cells={"amount": amount}, **period))
                    continue
                footnote_refs = [cells[4]] if len(cells) > 4 and cells[4] and cells[4] != "-" else []
                entities.append(ExtractedEntity(name=recipient, entity_type="recipient"))
                rows.append(TableRow(
                    label=f"{recipient} ({tranche})",
                    metric_code="disbursement_amount",
                    value_type="amount",
                    counterparty_name=recipient,
                    breakdown=tranche,
                    period_label=period_lbl,
                    cells={"amount": amount},
                    footnote_refs=footnote_refs,
                    **period,
                ))
            if rows:
                tables.append(ExtractedLineItemTable(statement_type="other", scope="consolidated",
                    entity_name=entity_name,
                    table_title="Schedule of Disbursements",
                    statement_section=node.section_path,
                    currency="USD",
                    unit_scale=unit_scale,  # type: ignore[arg-type]
                    source_page=node.page_num,
                    columns=[TableColumn(key="amount", header="Amount")],
                    rows=rows,
                ))

    # Footnote advisory fee offset, a figure outside any table
    for node in bundle.nodes:
        if node.node_type == "footnote" and "(2.5)" in node.raw_content and "offset" in node.raw_content.lower():
            observations.append(
                ExtractedObservation(scope="consolidated",
                    entity_name=entity_name,
                    entity_type="fund",
                    metric_name="Advisory Fee Offset",
                    suggested_canonical_code="advisory_fee_offset",
                    category="fund_metric",
                    value_type="amount",
                    value_raw=Decimal("-2.5"),
                    raw_display="(2.5)",
                    unit_scale="millions",
                    currency="USD",
                    period_label_raw="Q1 2025",
                    statement_section="Explanatory Notes",
                    source_page=node.page_num,
                    **_mock_period("Q1 2025"),
                )
            )

    usage = {
        "model_used": f"mock/{model_tier}",
        "prompt_tokens": 120,
        "completion_tokens": 80,
        "cost_usd": 0.0,
    }
    return ExtractionBundleResult(entities=entities, observations=observations, tables=tables), usage


def _mock_infer_formulas(
    context: dict[str, Any]
) -> tuple[FormulaDiscoveryResponse, dict[str, Any]]:
    codes = {m["canonical_code"] for m in context.get("metrics", [])}
    existing = context.get("existing_formulas", [])
    existing_by_target = {f["target_metric_code"]: f for f in existing}
    proposals: list[ProposedFormula] = []

    if {"revenue", "cost_of_revenue", "gross_profit"}.issubset(codes):
        proposals.append(
            ProposedFormula(
                name="Gross Profit Identity",
                target_metric_code="gross_profit",
                expression="revenue - cost_of_revenue",
                scope_type="global",
                period_alignment="same_period",
                rationale="Gross profit equals revenue minus cost of revenue.",
            )
        )

    if {"gross_profit", "operating_expenses", "operating_income"}.issubset(codes):
        proposals.append(
            ProposedFormula(
                name="Operating Income Identity",
                target_metric_code="operating_income",
                expression="gross_profit - operating_expenses",
                scope_type="global",
                period_alignment="same_period",
                rationale="Operating income equals gross profit minus operating expenses.",
            )
        )

    if {"operating_income", "depreciation_amortization", "ebitda"}.issubset(codes):
        proposals.append(
            ProposedFormula(
                name="EBITDA Identity",
                target_metric_code="ebitda",
                expression="operating_income + depreciation_amortization",
                scope_type="global",
                period_alignment="same_period",
                rationale="EBITDA equals operating income plus depreciation and amortization.",
            )
        )

    if {"operating_income", "interest_expense", "tax_expense", "net_income"}.issubset(codes):
        prev_net = existing_by_target.get("net_income")
        refines = (
            prev_net["formula_id"]
            if prev_net
            and prev_net["status"] == "active"
            and prev_net["expression"] != "operating_income - interest_expense - tax_expense"
            else None
        )
        proposals.append(
            ProposedFormula(
                name="Net Income After Interest & Tax",
                target_metric_code="net_income",
                expression="operating_income - interest_expense - tax_expense",
                scope_type="global",
                period_alignment="same_period",
                refines_formula_id=refines,
                rationale="Net income equals operating income less interest and tax expenses.",
            )
        )

    usage = {"model_used": "mock/formula", "prompt_tokens": 90, "completion_tokens": 60, "cost_usd": 0.0}
    return FormulaDiscoveryResponse(formulas=proposals), usage
