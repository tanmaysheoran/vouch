use anyhow::{Context, Result};
use pdf_oxide::PdfDocument;
use regex::Regex;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use uuid::Uuid;

use crate::filter::{build_table_proxy, has_digits, has_financial_signal, window_prose_snippets};

#[path = "table_layout.rs"]
mod table_layout;

static HEADER_LINE_RE: OnceLock<Regex> = OnceLock::new();
static FOOTNOTE_DEF_RE: OnceLock<Regex> = OnceLock::new();
static ALIGNED_ROW_RE: OnceLock<Regex> = OnceLock::new();
static CHART_KEYWORD_RE: OnceLock<Regex> = OnceLock::new();

fn header_line_re() -> &'static Regex {
    HEADER_LINE_RE.get_or_init(|| Regex::new(r"^#{1,4}\s+(.+)$").expect("valid heading regex"))
}

fn footnote_def_re() -> &'static Regex {
    FOOTNOTE_DEF_RE.get_or_init(|| {
        Regex::new(r"(?i)^(note\s+\d+|footnote\s+\d+|\[\d+\]|\*\s+|†\s+)[:.\-\s]+(.+)$")
            .expect("valid footnote regex")
    })
}

fn aligned_row_re() -> &'static Regex {
    ALIGNED_ROW_RE.get_or_init(|| Regex::new(r"\s{2,}").expect("valid aligned column regex"))
}

fn chart_keyword_re() -> &'static Regex {
    CHART_KEYWORD_RE.get_or_init(|| {
        Regex::new(r"(?i)\b(highlight|chart|figure|graph|breakdown|overview|summary|kpi|margin|growth|segment|tranche)\b")
            .expect("valid chart keyword regex")
    })
}

pub fn is_image_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| matches!(ext.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "webp"))
        .unwrap_or(false)
}

#[derive(Debug, Clone)]
pub enum ParsedElement {
    Section {
        title: String,
    },
    Table {
        caption: String,
        headers: String,
        markdown: String,
        proxy_text: String,
    },
    ProseSnippet {
        content: String,
    },
    Footnote {
        marker_key: String,
        content: String,
    },
    ScannedPage {
        image_path: String,
    },
    ImageFigure {
        caption: String,
        proxy_text: String,
    },
}

#[derive(Debug, Clone)]
pub struct ParsedPage {
    pub page_num: usize,
    pub elements: Vec<ParsedElement>,
}

#[derive(Debug, Clone)]
pub struct ParsedDocument {
    pub page_count: usize,
    pub pages: Vec<ParsedPage>,
}

fn detect_substantive_images_per_page(pdf_path: &Path) -> Option<HashMap<usize, usize>> {
    let output = Command::new("pdfimages").arg("-list").arg(pdf_path).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut map: HashMap<usize, usize> = HashMap::new();
    for line in stdout.lines().skip(2) {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 5 {
            continue;
        }
        let Ok(page_num) = cols[0].parse::<usize>() else {
            continue;
        };
        if cols[2] != "image" {
            continue;
        }
        let Ok(w) = cols[3].parse::<u64>() else {
            continue;
        };
        let Ok(h) = cols[4].parse::<u64>() else {
            continue;
        };
        if w >= 220 && h >= 140 && w * h >= 50_000 {
            *map.entry(page_num).or_insert(0) += 1;
        }
    }
    Some(map)
}

pub fn parse_pdf_document(
    doc_id: Uuid,
    pdf_path: &Path,
    rendered_pages_dir: &str,
) -> Result<ParsedDocument> {
    if is_image_file(pdf_path) {
        return Ok(ParsedDocument {
            page_count: 1,
            pages: vec![ParsedPage {
                page_num: 1,
                elements: vec![ParsedElement::ScannedPage {
                    image_path: pdf_path.to_string_lossy().to_string(),
                }],
            }],
        });
    }

    let doc = PdfDocument::open(pdf_path)
        .with_context(|| format!("pdf_oxide failed to open {}", pdf_path.display()))?;
    let page_count = doc
        .page_count()
        .with_context(|| format!("Failed to read page_count for {}", pdf_path.display()))?;

    let image_counts_opt = detect_substantive_images_per_page(pdf_path);
    // Poppler is already installed alongside pdfimages. Run it once per PDF;
    // retain the usual parser if it is unavailable or page boundaries disagree.
    let layout = table_layout::read_command_output(
        Command::new("pdftotext").args(["-layout", "-enc", "UTF-8"]).arg(pdf_path).arg("-"),
        32 * 1024 * 1024,
    );
    let layout_pages: Vec<_> = layout.as_deref().unwrap_or("").split_terminator('\x0c').collect();
    let use_layout = layout_pages.len() == page_count;
    let repairs = if use_layout {
        table_layout::rupee_repairs(pdf_path, &layout_pages)
    } else {
        HashMap::new()
    };
    let mut pages = Vec::with_capacity(page_count);
    for page_idx in 0..page_count {
        let page_num = page_idx + 1;
        let md = doc
            .to_markdown(page_idx, &Default::default())
            .unwrap_or_default()
            .replace('\0', "");

        let md_alnum = md.chars().filter(|c| c.is_alphanumeric()).count();
        let source_text = if md_alnum >= 80 {
            md
        } else {
            let plain = doc.extract_text(page_idx).unwrap_or_default().replace('\0', "");
            if md_alnum >= plain.chars().filter(|c| c.is_alphanumeric()).count() / 2 && !md.trim().is_empty() {
                md
            } else {
                plain
            }
        };

        let substantive_images = image_counts_opt
            .as_ref()
            .and_then(|m| m.get(&page_num).copied())
            .unwrap_or(0);
        let mut source_text = source_text;
        let recovered_tables = if use_layout {
            let physical = layout_pages[page_idx];
            source_text = table_layout::remove_confirmed_footer(&source_text, physical);
            if let Some(rules) = repairs.get(&page_num) {
                source_text = table_layout::repair_currency(&source_text, rules);
                table_layout::recover_tables(&table_layout::repair_currency(physical, rules))
            } else {
                table_layout::recover_tables(physical)
            }
        } else {
            Vec::new()
        };
        let alnum_count = source_text.chars().filter(|c| c.is_alphanumeric()).count();
        if alnum_count < 30 && recovered_tables.is_empty() {
            if substantive_images > 0 || image_counts_opt.is_none() {
                let image_path = render_scanned_page_png(doc_id, pdf_path, page_num, rendered_pages_dir)
                    .unwrap_or_else(|| {
                        format!("{}/{}/page_{}.png", rendered_pages_dir, doc_id, page_num)
                    });
                pages.push(ParsedPage {
                    page_num,
                    elements: vec![ParsedElement::ScannedPage { image_path }],
                });
            } else {
                pages.push(ParsedPage {
                    page_num,
                    elements: Vec::new(),
                });
            }
            continue;
        }

        let mut elements = parse_page_elements(&source_text);
        table_layout::merge_tables(&mut elements, recovered_tables);
        if substantive_images > 0
            && (has_financial_signal(&source_text) || chart_keyword_re().is_match(&source_text))
        {
            let sec_title = elements
                .iter()
                .rev()
                .find_map(|e| match e {
                    ParsedElement::Section { title } => Some(title.clone()),
                    _ => None,
                })
                .unwrap_or_default();
            let snippet: String = source_text
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty() && !l.starts_with('|') && !l.starts_with("```"))
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(400)
                .collect();
            let caption = if sec_title.is_empty() {
                format!("Embedded visual figures on page {} ({} images)", page_num, substantive_images)
            } else {
                format!("{} — visual figures on page {}", sec_title, page_num)
            };
            let proxy_text = if sec_title.is_empty() {
                snippet.clone()
            } else {
                format!("Section: {} | Visual Figure: {}", sec_title, snippet)
            };
            elements.push(ParsedElement::ImageFigure {
                caption: if snippet.is_empty() { caption } else { format!("{}\n{}", caption, snippet) },
                proxy_text,
            });
        }
        pages.push(ParsedPage { page_num, elements });
    }

    Ok(ParsedDocument { page_count, pages })
}

fn render_scanned_page_png(
    doc_id: Uuid,
    pdf_path: &Path,
    page_num: usize,
    rendered_pages_dir: &str,
) -> Option<String> {
    let out_dir = PathBuf::from(rendered_pages_dir).join(doc_id.to_string());
    if std::fs::create_dir_all(&out_dir).is_err() {
        return None;
    }
    let out_prefix = out_dir.join(format!("page_{}", page_num));
    let status = Command::new("pdftoppm")
        .args([
            "-png",
            "-f",
            &page_num.to_string(),
            "-l",
            &page_num.to_string(),
            "-r",
            "150",
            "-singlefile",
        ])
        .arg(pdf_path)
        .arg(&out_prefix)
        .status();

    let png_path = format!("{}.png", out_prefix.display());
    match status {
        Ok(s) if s.success() && Path::new(&png_path).exists() => Some(png_path),
        _ => None,
    }
}

pub fn normalize_footnote_key(raw_marker: &str) -> Option<String> {
    let lower = raw_marker.trim().to_lowercase();
    if lower.starts_with("note") || lower.starts_with("footnote") {
        let digits: String = lower.chars().filter(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() {
            return Some(format!("note:{}", digits));
        }
    }
    if lower.starts_with('[') && lower.ends_with(']') {
        let digits: String = lower.chars().filter(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() {
            return Some(format!("bracket:{}", digits));
        }
    }
    if lower.starts_with('*') {
        return Some("sym:*".to_string());
    }
    if lower.starts_with('†') {
        return Some("sym:dagger".to_string());
    }
    None
}

fn is_pipe_table_line(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with('|') && trimmed.matches('|').count() >= 2
}

fn is_empty_pipe_row(line: &str) -> bool {
    line.trim()
        .chars()
        .all(|c| c == '|' || c == '-' || c == ':' || c.is_whitespace())
        && !is_separator_pipe_row(line)
}

fn is_separator_pipe_row(line: &str) -> bool {
    let t = line.trim();
    t.starts_with('|')
        && t.contains("---")
        && t.chars()
            .all(|c| c == '|' || c == '-' || c == ':' || c.is_whitespace())
}

fn is_aligned_table_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('|') {
        return false;
    }
    let cols: Vec<&str> = aligned_row_re().split(trimmed).collect();
    cols.len() >= 3
}

fn extract_table_headers(table_lines: &[String]) -> String {
    let mut parts = Vec::new();
    for line in table_lines {
        let trimmed = line.trim();
        if is_separator_pipe_row(trimmed) || is_empty_pipe_row(trimmed) {
            continue;
        }
        let cleaned = trimmed
            .trim_matches('|')
            .split('|')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" | ");
        if !cleaned.is_empty() {
            parts.push(cleaned);
            if parts.len() >= 3 {
                break;
            }
        }
    }
    parts.join(" / ").chars().take(260).collect()
}

fn format_aligned_as_markdown(lines: &[String]) -> String {
    let mut out = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        let cells: Vec<&str> = aligned_row_re()
            .split(line.trim())
            .map(str::trim)
            .filter(|c| !c.is_empty())
            .collect();
        out.push(format!("| {} |", cells.join(" | ")));
        if idx == 0 {
            let sep = vec!["---"; cells.len()].join(" | ");
            out.push(format!("| {} |", sep));
        }
    }
    out.join("\n")
}

fn is_valid_allcaps_heading(line: &str) -> bool {
    let alpha_count = line.chars().filter(|c| c.is_alphabetic()).count();
    let words = line.split_whitespace().count();
    line.len() >= 4
        && line.len() <= 80
        && alpha_count >= 5
        && words <= 10
        && !line.contains('%')
        && !line.starts_with("DIN:")
        && !has_financial_signal(line)
        && line
            .chars()
            .filter(|c| c.is_alphabetic())
            .all(|c| c.is_uppercase())
}

fn clean_pipe_table(raw_lines: Vec<String>) -> Option<(String, String)> {
    let mut cleaned: Vec<String> = Vec::new();
    let mut saw_sep = false;
    let mut data_row_count = 0usize;

    for raw in raw_lines {
        let t = raw.trim();
        if t.is_empty() {
            continue;
        }
        if is_separator_pipe_row(t) {
            if !saw_sep && !cleaned.is_empty() {
                cleaned.push(t.to_string());
                saw_sep = true;
            }
            continue;
        }
        if is_empty_pipe_row(t) {
            continue;
        }
        cleaned.push(t.to_string());
        data_row_count += 1;
    }

    if data_row_count == 0 {
        return None;
    }
    let markdown = cleaned.join("\n");
    if !has_digits(&markdown) && data_row_count < 2 {
        return None;
    }
    let headers = extract_table_headers(&cleaned);
    Some((headers, markdown))
}

pub fn parse_page_elements(page_text: &str) -> Vec<ParsedElement> {
    // Drop converter fences; keep empty cells between adjacent pipes.
    let mut normalized_lines: Vec<String> = Vec::new();
    for raw_line in page_text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") {
            continue;
        }
        normalized_lines.push(raw_line.to_string());
    }

    let lines: Vec<&str> = normalized_lines.iter().map(String::as_str).collect();
    let mut elements = Vec::new();
    let mut current_section = String::new();
    let mut last_non_empty_line = String::new();
    let mut prose_buf: Vec<String> = Vec::new();
    let mut idx = 0;

    let flush_prose = |buf: &mut Vec<String>, elems: &mut Vec<ParsedElement>| {
        if buf.is_empty() {
            return;
        }
        let para = buf.join(" ");
        buf.clear();
        for snippet in window_prose_snippets(&para) {
            elems.push(ParsedElement::ProseSnippet { content: snippet });
        }
    };

    while idx < lines.len() {
        let line = lines[idx].trim();
        if line.is_empty() {
            flush_prose(&mut prose_buf, &mut elements);
            idx += 1;
            continue;
        }

        // Heading detection
        if let Some(caps) = header_line_re().captures(line) {
            flush_prose(&mut prose_buf, &mut elements);
            let title = caps[1].trim().to_string();
            current_section = title.clone();
            last_non_empty_line = title.clone();
            elements.push(ParsedElement::Section { title });
            idx += 1;
            continue;
        }

        // Footnote definition detection
        if let Some(caps) = footnote_def_re().captures(line) {
            flush_prose(&mut prose_buf, &mut elements);
            let marker = caps[1].trim();
            if let Some(marker_key) = normalize_footnote_key(marker) {
                elements.push(ParsedElement::Footnote {
                    marker_key,
                    content: line.to_string(),
                });
                last_non_empty_line = line.to_string();
                idx += 1;
                continue;
            }
        }

        // Pipe Markdown table detection — merge across up to 2 blank lines or short sub-label lines
        if is_pipe_table_line(line) {
            flush_prose(&mut prose_buf, &mut elements);
            let mut tbl_lines = Vec::new();
            while idx < lines.len() {
                let cur = lines[idx].trim();
                if is_pipe_table_line(cur) {
                    tbl_lines.push(cur.to_string());
                    idx += 1;
                    continue;
                }
                // Look ahead up to 2 blank lines (+ optional 1 short non-heading label line)
                let mut look = idx;
                let mut blanks = 0;
                while look < lines.len() && lines[look].trim().is_empty() && blanks < 2 {
                    blanks += 1;
                    look += 1;
                }
                if look < lines.len() && is_pipe_table_line(lines[look].trim()) {
                    idx = look;
                    continue;
                }
                if look < lines.len() {
                    let mid = lines[look].trim();
                    if !mid.is_empty()
                        && mid.len() <= 80
                        && !mid.starts_with('#')
                        && mid.chars().any(char::is_alphabetic)
                        && look + 1 < lines.len()
                    {
                        let mut after_mid = look + 1;
                        while after_mid < lines.len()
                            && lines[after_mid].trim().is_empty()
                            && after_mid - (look + 1) < 2
                        {
                            after_mid += 1;
                        }
                        if after_mid < lines.len() && is_pipe_table_line(lines[after_mid].trim()) {
                            tbl_lines.push(format!("| {} |", mid));
                            idx = after_mid;
                            continue;
                        }
                    }
                }
                break;
            }
            if let Some((headers, markdown)) = clean_pipe_table(tbl_lines) {
                let caption = last_non_empty_line.clone();
                let proxy_text = build_table_proxy(&current_section, &caption, &headers, "");
                elements.push(ParsedElement::Table {
                    caption,
                    headers,
                    markdown,
                    proxy_text,
                });
            }
            continue;
        }

        // Multi-space aligned table detection (merge across 1 blank line; require >= 2 rows and digits)
        if is_aligned_table_line(line)
            && idx + 1 < lines.len()
            && is_aligned_table_line(lines[idx + 1])
        {
            flush_prose(&mut prose_buf, &mut elements);
            let mut raw_rows = Vec::new();
            while idx < lines.len() {
                let cur = lines[idx].trim();
                if is_aligned_table_line(cur) {
                    raw_rows.push(cur.to_string());
                    idx += 1;
                    continue;
                }
                if cur.is_empty()
                    && idx + 1 < lines.len()
                    && is_aligned_table_line(lines[idx + 1].trim())
                {
                    idx += 1;
                    continue;
                }
                break;
            }
            let markdown = format_aligned_as_markdown(&raw_rows);
            if has_digits(&markdown) {
                let md_lines: Vec<String> = markdown.lines().map(ToString::to_string).collect();
                let headers = extract_table_headers(&md_lines);
                let caption = last_non_empty_line.clone();
                let proxy_text = build_table_proxy(&current_section, &caption, &headers, "");
                elements.push(ParsedElement::Table {
                    caption,
                    headers,
                    markdown,
                    proxy_text,
                });
            }
            continue;
        }

        // Tightened all-caps standalone heading heuristic
        if is_valid_allcaps_heading(line) {
            flush_prose(&mut prose_buf, &mut elements);
            let title = line.to_string();
            current_section = title.clone();
            last_non_empty_line = title.clone();
            elements.push(ParsedElement::Section { title });
            idx += 1;
            continue;
        }

        last_non_empty_line = line.to_string();
        prose_buf.push(line.to_string());
        idx += 1;
    }

    flush_prose(&mut prose_buf, &mut elements);
    elements
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_fragmented_pipe_tables_and_drops_empty_spacers() {
        let md = r#"
# STATEMENT OF CHANGES IN FIDUCIARY NET POSITION
| Line Item | PERF A | PERF B | Totals |
|---|---|---|---|
|  |  |  |  |

| Additions: Contributions | 10,500 | 2,300 | 12,800 |

Investment Income
| Net Investment Income | 32,418 | 8,022 | 40,440 |

|  |
|---|
"#;
        let elems = parse_page_elements(md);
        let tables: Vec<_> = elems
            .iter()
            .filter_map(|e| match e {
                ParsedElement::Table {
                    headers, markdown, ..
                } => Some((headers, markdown)),
                _ => None,
            })
            .collect();
        assert_eq!(tables.len(), 1, "Expected 1 merged table, got {:?}", tables);
        assert!(tables[0].0.contains("PERF A"));
        assert!(tables[0].1.contains("Additions: Contributions"));
        assert!(tables[0].1.contains("Net Investment Income"));
        assert!(!tables[0].1.contains("|  |"));
    }

    #[test]
    fn rejects_short_percentage_and_din_as_headings() {
        let md = "CA %\nDIN: 00041245\nINCOME STATEMENT SUMMARY\nRevenue was $125 million.";
        let elems = parse_page_elements(md);
        let sections: Vec<String> = elems
            .iter()
            .filter_map(|e| match e {
                ParsedElement::Section { title } => Some(title.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(sections, vec!["INCOME STATEMENT SUMMARY".to_string()]);
    }
}
