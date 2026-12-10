#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-./sample_pdfs}"
mkdir -p "$OUT_DIR"

# "filename|url"
FILES=(
  "adb_mff_progress_2025.pdf|https://www.adb.org/sites/default/files/linked-documents/mff-ar-2025-progress-report.pdf"
  "adb_financial_report_2025.pdf|https://www.adb.org/sites/default/files/institutional-document/1136771/adb-financial-report-2025.pdf"
  "calpers_acfr_2024.pdf|https://www.calpers.ca.gov/sites/default/files/documents/2025/01/acfr-2024.pdf"
  "ril_integrated_ar_2025_26.pdf|https://www.ril.com/reports/RIL-Integrated-Annual-Report-2025-26.pdf"
  "infosys_integrated_ar_2025_26.pdf|https://www.infosys.com/investors/reports-filings/annual-report/annual/documents/infosys-ar-26.pdf"
)

UA="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"

echo "Downloading sample financial PDFs into: $OUT_DIR"
echo "------------------------------------------------"

for entry in "${FILES[@]}"; do
  name="${entry%%|*}"
  url="${entry#*|}"
  dest="$OUT_DIR/$name"

  if [[ -f "$dest" ]]; then
    echo "[SKIP] $name already exists"
    continue
  fi

  echo "[GET]  $name ..."
  if curl -fL --retry 3 --retry-delay 2 -A "$UA" -o "$dest.tmp" "$url"; then
    # Verify PDF magic bytes (%PDF-) so we don't save a 403/HTML page
    if head -c 5 "$dest.tmp" | grep -q "%PDF-"; then
      mv "$dest.tmp" "$dest"
      size=$(du -h "$dest" | cut -f1)
      echo "       OK ($size)"
    else
      echo "[WARN] $name did not return a valid PDF (likely blocked by WAF). Removing."
      rm -f "$dest.tmp"
    fi
  else
    echo "[FAIL] Could not download $name"
    rm -f "$dest.tmp"
  fi
done

echo "------------------------------------------------"
echo "Ready in $OUT_DIR:"
ls -lh "$OUT_DIR"
