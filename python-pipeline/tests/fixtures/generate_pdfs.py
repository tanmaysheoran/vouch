from __future__ import annotations

import tempfile
from pathlib import Path
from pdf_oxide import Pdf


def _save_multipage_markdown_pdf(page_markdowns: list[str], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if len(page_markdowns) == 1:
        Pdf.from_markdown(page_markdowns[0]).save(str(out_path))
        return out_path

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_paths: list[str] = []
        for idx, md in enumerate(page_markdowns):
            p = Path(tmpdir) / f"p_{idx}.pdf"
            Pdf.from_markdown(md).save(str(p))
            tmp_paths.append(str(p))
        merged = Pdf.merge(tmp_paths)
        merged.save(str(out_path))
    return out_path


# Page markdown is module-level so eval/fixtures.py can derive ground truth from the same text.
# PDF 1: Multi-page Q1 & Q2 2025 with distant Note 14 and continued disbursement table
PDF1_PAGES = [
    """# Apex Infra Fund II - Financial & Disbursement Report (Q1-Q2 2025)

This document contains confidential information intended solely for institutional partners. All rights reserved under applicable governing law.

## Consolidated Financial Summary (in $ millions)

| Metric | Q1 2025 | Q2 2025 |
| --- | --- | --- |
| Revenue | 100.0 | 120.0 |
| Cost of Revenue | 40.0 | 48.0 |
| Gross Profit | 60.0 | 72.0 |
| Operating Expenses | 15.0 | 18.0 |
| Operating Income | 45.0 | 54.0 |
| Net Income | 30.0 | 36.0 |

## Schedule of Disbursements

During Q1 2025, Apex Infra Fund II completed initial capital deployments across core infrastructure assets. Tranche A was drawn at $14.5 million for SolarGrid Holdings.

| Recipient | Tranche | Period | Amount | Notes |
| --- | --- | --- | --- | --- |
| SolarGrid Holdings | Tranche A | Q1 2025 | $14.5 | Note 14 |
""",
    """## Schedule of Disbursements (Continued)

| Recipient | Tranche | Period | Amount | Notes |
| --- | --- | --- | --- | --- |
| MetroRail Partners | Tranche B | Q2 2025 | $8.0 | - |
| Total Disbursements | All | H1 2025 | $22.5 | - |
""",
    """## Explanatory Notes

Note 14: The $2.5 million advisory fee offset (2.5) applies to Tranche A disbursements in Q1 2025.
""",
]

# PDF 2: Alias "Apex Infrastructure Fd. 2" covering Q3 2025 (3rd sample for auto-promotion!)
PDF2_PAGES = [
    """# Apex Infrastructure Fd. 2 - Q3 2025 Quarterly Report

Standard legal disclaimer without numeric values for general distribution.

## Consolidated Financial Summary (in $ millions)

| Metric | Q3 2025 |
| --- | --- |
| Revenue | 140.0 |
| Cost of Revenue | 56.0 |
| Gross Profit | 84.0 |
| Operating Expenses | 20.0 |
| Operating Income | 64.0 |
| Net Income | 42.0 |
""",
    """## Schedule of Disbursements

| Recipient | Tranche | Period | Amount | Notes |
| --- | --- | --- | --- | --- |
| SolarGrid Holdings | Tranche C | Q3 2025 | $11.0 | - |
| Total Disbursements | All | Q3 2025 | $11.0 | - |
""",
]

# PDF 3: Q4 2025 introducing newly discovered metrics (EBITDA, D&A, Interest, Tax)
PDF3_PAGES = [
    """# Apex Infra Fund II - Q4 2025 Expanded Financial Statements

## Consolidated Financial Summary (in $ millions)

| Metric | Q4 2025 |
| --- | --- |
| Revenue | 160.0 |
| Cost of Revenue | 64.0 |
| Gross Profit | 96.0 |
| Operating Expenses | 22.0 |
| Operating Income | 74.0 |
| Depreciation & Amortization | 10.0 |
| EBITDA | 84.0 |
| Interest Expense | 6.0 |
| Tax Expense | 14.0 |
| Net Income | 54.0 |
""",
]

ORIGINAL_FIXTURES: dict[str, list[str]] = {
    "apex_q1_q2_2025.pdf": PDF1_PAGES,
    "apex_q3_2025.pdf": PDF2_PAGES,
    "apex_q4_2025_expanded.pdf": PDF3_PAGES,
}


def generate_synthetic_pdfs(output_dir: str | Path) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return [
        _save_multipage_markdown_pdf(pages, out / name)
        for name, pages in ORIGINAL_FIXTURES.items()
]


if __name__ == "__main__":
    paths = generate_synthetic_pdfs("/tmp/vouch_fixtures")
    print("Generated:", [str(p) for p in paths])
