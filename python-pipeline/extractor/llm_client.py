from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import subprocess
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import instructor
import litellm

from extractor.formula_engine.discovery import FormulaDiscoveryResponse, ProposedFormula
from extractor.llm_replay import (
    create_replay_store,
    normalize_formula_context,
    normalize_prompt_context,
)
from extractor.retrieval import ExtractionBundle
from extractor.schemas import (
    ExtractedEntity,
    ExtractedLineItemTable,
    ExtractedObservation,
    ExtractedTableRow,
    ExtractionBundleResult,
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
    proc = subprocess.run(
        [
            "pdftoppm",
            "-jpeg",
            "-r",
            str(dpi),
            "-f",
            str(page_num),
            "-l",
            str(page_num),
            "-singlefile",
            pdf_path,
            str(out_prefix),
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode == 0 and jpg_path.exists():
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
        if not mock_mode:
            litellm.drop_params = True
        self._client = None if mock_mode else instructor.from_litellm(litellm.acompletion)
        self._replay = create_replay_store(cfg.replay_mode, cfg.replay_dir)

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
    ) -> tuple[ExtractionBundleResult, dict[str, Any]]:
        if self.mock_mode and self._replay is None:
            return _mock_extract_bundle(bundle, model_tier, error_feedback)
        mock_key = (
            {
                "kind": "extract",
                "model": f"mock/{model_tier}",
                "tier": model_tier,
                "prompt_context": normalize_prompt_context(bundle.render_prompt_context()),
                "error_feedback": [normalize_prompt_context(e) for e in error_feedback or []],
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
            "You are a precision financial data extractor. Extract ONLY verbatim numeric figures, "
            "entities, unit scales (units, thousands, millions, billions, lakhs, crores), currencies, and time periods "
            "from the provided financial document excerpts and any attached page images.\n"
            "Rules:\n"
            "1. Use one clean canonical entity name consistently per reporting organization "
            "(e.g. 'Infosys Limited', 'Reliance Industries Limited', 'Asian Development Bank', 'CalPERS') "
            "and accurate entity_type ('company', 'development_bank', 'pension_fund', 'fund', 'tranche', 'project', 'recipient').\n"
            "2. Use consistent snake_case suggested_canonical_code for standard metrics "
            "(revenue, cost_of_revenue, gross_profit, operating_expenses, operating_income, ebitda, "
            "profit_before_tax, tax_expense, net_income, total_assets, total_liabilities, total_equity, "
            "cash_and_equivalents, operating_cash_flow, investing_cash_flow, financing_cash_flow, "
            "fiduciary_net_position, total_additions, total_deductions, disbursement_amount, committed_amount, etc.).\n"
            "3. Always populate ISO period_start, period_end, and period_granularity "
            "(year, quarter, half_year, month, point_in_time). Indian FY 2025-26 = 2025-04-01..2026-03-31; "
            "CalPERS FY 2024 = 2023-07-01..2024-06-30; ADB CY 2025 = 2025-01-01..2025-12-31; "
            "balance sheet dates use point_in_time with period_start == period_end.\n"
            "4. Specify exact ISO currency (USD, INR, EUR, etc.; use null for ratios/percentages/counts) "
            "and unit_scale ('units', 'thousands', 'millions', 'billions', 'lakhs', 'crores').\n"
            "5. Convert parenthetical negatives like (2.5) to -2.5 with is_negative_parenthetical=true. Never fabricate numbers.\n"
            "6. For tables: ONLY populate reported_totals for columns where non-total rows genuinely sum vertically "
            "to that total; mark every subtotal/total/derived line with is_total_row=true; NEVER set row_total "
            "across multi-year comparison columns (only when columns horizontally sum to row_total).\n"
            "7. When page images are attached, inspect tables, charts, infographics, and headers directly in the images "
            "alongside the parsed text to recover missing column headers, currency/unit scales, and chart data accurately. Never fabricate numbers.\n"
            "8. If an excerpt contains no concrete financial figures (TOC, boilerplate), return empty lists.\n"
            "Always return your answer strictly by calling the provided ExtractionBundleResult tool; never reply in plain text."
        )
        prompt_context = bundle.render_prompt_context(max_chars=bundle.max_chars)
        user_text = prompt_context
        if error_feedback:
            user_text += (
                "\n\nPREVIOUS EXTRACTION FAILED VALIDATION WITH THESE ERRORS — FIX ACCURATELY:\n"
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
            return result, _extract_usage(raw_completion, model_name)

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
                "error_feedback": [normalize_prompt_context(e) for e in error_feedback or []],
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
        norm_context, id_map = normalize_formula_context(context) if self._replay else ("", {})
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
            "If newly discovered metrics allow refining an existing active formula, set refines_formula_id to that formula_id.\n"
            "Always return your answer strictly by calling the provided FormulaDiscoveryResponse tool; never reply in plain text."
        )
        kwargs: dict[str, Any] = {
            "model": model_name,
            "response_model": FormulaDiscoveryResponse,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(context, indent=2)},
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
            return result, _extract_usage(raw_completion, model_name)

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
            {"context": context},
            id_map,
            alternatives=[mock_key] if self.mock_mode else None,
        )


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


def _extract_usage(completion: Any, model_name: str) -> dict[str, Any]:
    usage_obj = getattr(completion, "usage", None)
    prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage_obj, "completion_tokens", 0) or 0)
    cost = 0.0
    try:
        cost = float(litellm.completion_cost(completion_response=completion) or 0.0)
    except Exception:
        cost = 0.0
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


def _parse_num_token(raw: str) -> tuple[Decimal, bool]:
    s = raw.strip()
    is_paren = s.startswith("(") and s.endswith(")")
    cleaned = s.strip("()").replace("$", "").replace(",", "").strip()
    val = Decimal(cleaned)
    if is_paren and val > 0:
        val = -val
    return val, is_paren


def _mock_extract_bundle(
    bundle: ExtractionBundle,
    model_tier: str,
    error_feedback: list[str] | None,
) -> tuple[ExtractionBundleResult, dict[str, Any]]:
    text = bundle.render_prompt_context()
    lower = text.lower()

    # Detect entity name
    entity_name = "Apex Infra Fund II"
    if "apex infrastructure fd. 2" in lower:
        entity_name = "Apex Infrastructure Fd. 2"
    elif "apex infra fund i" in lower and "fund ii" not in lower:
        entity_name = "Apex Infra Fund I"

    unit_scale = "millions" if "in $ millions" in lower or "in millions" in lower else "units"

    entities = [ExtractedEntity(name=entity_name, entity_type="fund")]
    observations: list[ExtractedObservation] = []
    tables: list[ExtractedLineItemTable] = []

    disb_rows_all: list[ExtractedTableRow] = []
    disb_reported_total: Decimal | None = None
    disb_headers: list[str] = []
    disb_section: str | None = None
    disb_page: int = 1

    # Parse pipe Markdown tables for financial statement metrics & disbursement rows
    for node in sorted(bundle.nodes, key=lambda n: n.page_num):
        if node.node_type != "table":
            continue
        lines = [ln.strip() for ln in node.raw_content.splitlines() if "|" in ln]
        if len(lines) < 3:
            continue
        headers = [c.strip() for c in lines[0].strip("|").split("|")]
        period_cols = [h for h in headers[1:] if re.search(r"(?i)Q[1-4]\s*20\d{2}|FY20\d{2}", h)]

        # Case 1: Financial Statement table (Metric | Q1 2025 | Q2 2025 ...)
        if period_cols:
            t_rows: list[ExtractedTableRow] = []
            for row_ln in lines[2:]:
                cells = [c.strip() for c in row_ln.strip("|").split("|")]
                if len(cells) < 2:
                    continue
                label = cells[0]
                key = label.lower()
                display, code, cat = _METRIC_ALIASES.get(
                    key, (label, re.sub(r"[^a-z0-9]+", "_", key).strip("_"), "custom")
                )
                row_vals: dict[str, Decimal] = {}
                for col_idx, p_label in enumerate(headers[1:], start=1):
                    if col_idx >= len(cells) or not p_label:
                        continue
                    cell_txt = cells[col_idx]
                    if not re.search(r"\d", cell_txt):
                        continue
                    val, is_paren = _parse_num_token(cell_txt)
                    row_vals[p_label] = val
                    if re.search(r"(?i)Q[1-4]\s*20\d{2}|FY20\d{2}", p_label):
                        observations.append(
                            ExtractedObservation(
                                entity_name=entity_name,
                                entity_type="fund",
                                metric_name=display,
                                suggested_canonical_code=code,
                                category=cat,
                                value_raw=val,
                                raw_display=cell_txt,
                                is_negative_parenthetical=is_paren,
                                unit_scale=unit_scale,  # type: ignore[arg-type]
                                currency="USD",
                                period_label_raw=p_label,
                                period_granularity="quarter" if "Q" in p_label.upper() else "year",
                                statement_section=node.section_path or "Financial Summary",
                                source_page=node.page_num,
                            )
                        )
                t_rows.append(
                    ExtractedTableRow(
                        line_label=label,
                        metric_code=code,
                        is_total_row=("total" in key or "net income" in key or "gross profit" in key),
                        values=row_vals,
                    )
                )
            tables.append(
                ExtractedLineItemTable(
                    entity_name=entity_name,
                    table_title=node.proxy_text or "Financial Summary",
                    statement_section=node.section_path,
                    currency="USD",
                    unit_scale=unit_scale,  # type: ignore[arg-type]
                    column_headers=headers,
                    rows=t_rows,
                    source_page=node.page_num,
                )
            )

        # Case 2: Disbursement schedule (Recipient | Tranche | Period | Amount | Notes)
        elif any("recipient" in h.lower() for h in headers):
            if not disb_headers:
                disb_headers = headers
                disb_section = node.section_path
                disb_page = node.page_num
            for row_ln in lines[2:]:
                cells = [c.strip() for c in row_ln.strip("|").split("|")]
                if len(cells) < 4:
                    continue
                recipient = cells[0]
                tranche = cells[1]
                period_lbl = cells[2]
                amt_raw = cells[3]
                if not re.search(r"\d", amt_raw):
                    continue
                val, is_paren = _parse_num_token(amt_raw)
                is_tot = recipient.lower().startswith("total")
                if is_tot:
                    disb_reported_total = val
                    disb_rows_all.append(
                        ExtractedTableRow(
                            line_label=recipient,
                            is_total_row=True,
                            values={"Amount": val},
                        )
                    )
                    continue
                entities.append(
                    ExtractedEntity(name=recipient, entity_type="recipient")
                )
                footnote_refs = []
                if len(cells) > 4 and cells[4] and cells[4] != "-":
                    footnote_refs = [cells[4]]
                disb_rows_all.append(
                    ExtractedTableRow(
                        line_label=f"{recipient} ({tranche})",
                        metric_code="disbursement_amount",
                        counterparty_name=recipient,
                        is_total_row=False,
                        values={"Amount": val},
                        footnote_refs=footnote_refs,
                    )
                )
                observations.append(
                    ExtractedObservation(
                        entity_name=entity_name,
                        entity_type="fund",
                        counterparty_name=recipient,
                        counterparty_type="recipient",
                        metric_name="Disbursement Amount",
                        suggested_canonical_code="disbursement_amount",
                        category="transaction",
                        value_raw=val,
                        raw_display=amt_raw,
                        is_negative_parenthetical=is_paren,
                        unit_scale=unit_scale,  # type: ignore[arg-type]
                        currency="USD",
                        period_label_raw=period_lbl,
                        period_granularity="quarter",
                        statement_section=f"{node.section_path or 'Disbursements'} | {tranche}",
                        source_page=node.page_num,
                        footnote_refs=footnote_refs,
                    )
                )

    if disb_rows_all:
        tables.append(
            ExtractedLineItemTable(
                entity_name=entity_name,
                table_title="Schedule of Disbursements",
                statement_section=disb_section,
                currency="USD",
                unit_scale=unit_scale,  # type: ignore[arg-type]
                column_headers=disb_headers,
                rows=disb_rows_all,
                reported_totals={"Amount": disb_reported_total} if disb_reported_total is not None else {},
                source_page=disb_page,
            )
        )

    # Also capture footnote advisory fee offset if referenced in bundle
    for node in bundle.nodes:
        if node.node_type == "footnote" and "2.5" in node.raw_content and "offset" in node.raw_content.lower():
            observations.append(
                ExtractedObservation(
                    entity_name=entity_name,
                    entity_type="fund",
                    metric_name="Advisory Fee Offset",
                    suggested_canonical_code="advisory_fee_offset",
                    category="fund_metric",
                    value_raw=Decimal("-2.5"),
                    raw_display="(2.5)",
                    is_negative_parenthetical=True,
                    unit_scale="millions",
                    currency="USD",
                    period_label_raw="Q1 2025",
                    period_granularity="quarter",
                    statement_section="Explanatory Notes",
                    source_page=node.page_num,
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
