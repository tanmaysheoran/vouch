//! Recover comparative tables from Poppler's physical text layout. Keep header
//! tiers and empty column positions rather than guessing which year or currency
//! applies to an amount.
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use regex::Regex;

use super::ParsedElement;
use crate::filter::{build_table_proxy, has_financial_signal};

fn regex(slot: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    slot.get_or_init(|| Regex::new(pattern).expect("valid table layout regex"))
}

fn gap() -> &'static Regex {
    static GAP: OnceLock<Regex> = OnceLock::new();
    regex(&GAP, r" {2,}")
}

fn amounts() -> &'static Regex {
    static AMOUNTS: OnceLock<Regex> = OnceLock::new();
    // Some tightly set columns have only one space; spaced thousands also
    // occur here. Neither case requires splitting or changing the printed row.
    regex(&AMOUNTS, r"^[\d ,.'’()$€£₹¥%+−–—^*\-]+$")
}

fn evidence() -> &'static Regex {
    static EVIDENCE: OnceLock<Regex> = OnceLock::new();
    regex(&EVIDENCE, r"(?i)\b(?:19\d{2}|20\d{2}|FY\d{2}/\d{2}|notes?|particulars|description|total|period|year|quarter|months?|days?|amounts?|dollars?|rupees?|yen|millions?|thousands?|billions?|crores?|lakhs?|translation|percentage|USD|EUR|GBP|INR|JPY)\b|[$€£₹¥%]")
}

pub(super) fn statement_heading(text: &str) -> bool {
    static STATEMENT: OnceLock<Regex> = OnceLock::new();
    regex(&STATEMENT, concat!(
        r"(?i)^(?:(?:statement\s+[ivx]+|[ivx]+|\d+(?:\.\d+)*)(?:\([a-z]\))?[.)]?\s+)?",
        r"(?:(?:condensed|interim|consolidated|combined|group|company|\pL+\s+department|unaudited)\s+)*",
        r"(?:balance sheets?|(?:income|cash flows?|profit or loss|comprehensive income) statements?",
        r"|statements?\s+of\s+(?:financial position|financial performance|income|profit (?:or|and) loss|",
        r"operations|activities|(?:comprehensive )?income|cash[ -]flows?|changes in (?:equity|net assets|net position)|",
        r"net (?:assets|position)|(?:net )?cost|budgetary resources))\b"
    ))
        .is_match(text.trim().trim_start_matches('#').trim())
}

fn amount_cell(text: &str) -> bool {
    amounts().is_match(text) && text.bytes().any(|b| b.is_ascii_digit())
}

fn data_row(line: &str, min_gaps: usize) -> bool {
    let cells: Vec<_> = gap().split(line.trim()).collect();
    let Some((label, values)) = cells.split_first() else { return false };
    label.chars().any(char::is_alphabetic)
        && label.len() <= 155
        && values.iter().enumerate().all(|(i, v)| amounts().is_match(v) || (i == 0 && note_ref(v)))
        && values.iter().filter(|v| amount_cell(v)).count() >= min_gaps
}

fn note_ref(text: &str) -> bool {
    static NOTE_REF: OnceLock<Regex> = OnceLock::new();
    regex(&NOTE_REF, r"(?i)^\d{1,3}(?:[a-z]|\.\d{1,3}|[a-z]?\(\d+\))$").is_match(text)
}

// Require the same physical gutter between two independent label/value runs
// on several rows before splitting the page into left and right streams.
fn side_by_side(lines: &[&str]) -> Option<usize> {
    let mut votes = HashMap::new();
    for line in lines {
        for gap in gap().find_iter(line) {
            if data_row(&line[..gap.start()], 1) && data_row(&line[gap.end()..], 1) {
                let pos = line[..gap.end()].chars().count();
                *votes.entry(pos).or_insert(0) += 1;
            }
        }
    }
    votes.into_iter()
        .filter(|&(_, count)| count >= 4)
        .max_by_key(|&(pos, count)| (count, pos))
        .map(|(pos, _)| pos)
}

fn split_lane(line: &str, right_start: usize) -> (&str, &str) {
    let cut = line.char_indices().nth(right_start).map_or(line.len(), |(i, _)| i);
    // A full-page heading or paragraph crossing the gutter belongs to
    // neither lane; splitting it would fabricate two fragments.
    if cut < line.len() && !line[..cut].ends_with("  ") {
        return ("", "");
    }
    (&line[..cut], &line[cut..])
}

fn recover_lane(lines: &[&str], min_gaps: usize) -> Vec<ParsedElement> {
    let rows: Vec<_> = lines.iter().enumerate()
        .filter_map(|(i, line)| data_row(line, min_gaps).then_some(i))
        .collect();
    let mut tables = Vec::new();
    let mut prev_end = 0;
    // A long gap in data rows means we cannot assume they share a header.
    for run in rows.chunk_by(|a, b| b - a <= 8 && !lines[a + 1..*b].iter().any(|l| statement_heading(l))) {
        if run.len() < 4 {
            continue;
        }
        let first = run[0];
        let last = run[run.len() - 1];
        let start = first.saturating_sub(15).max(prev_end);
        let context = &lines[start..first];
        let heading = context.iter().rposition(|l| statement_heading(l));
        let caption = heading.map_or("", |i| context[i].trim());
        if !has_financial_signal(&lines[first..=last].join(" ")) && caption.is_empty() {
            continue;
        }
        let header_start = heading.map_or(0, |i| i.saturating_sub(3));
        let head = &context[header_start..];
        if !head.iter().any(|l| evidence().is_match(l)) {
            continue;
        }
        let headers = head.iter().map(|l| l.trim())
            .filter(|l| !l.is_empty() && *l != caption && evidence().is_match(l))
            .collect::<Vec<_>>().join(" / ");
        let labels = run.iter().filter_map(|&i| gap().split(lines[i].trim()).next())
            .map(|l| l.trim_end_matches([' ', '.'])).collect::<Vec<_>>().join(" | ");
        let markdown = compact_layout(head.iter().chain(&lines[first..=last]).copied());
        tables.push(ParsedElement::Table {
            caption: caption.to_string(),
            headers: headers.chars().take(300).collect(),
            proxy_text: build_table_proxy("", caption, &headers, &labels.chars().take(450).collect::<String>()),
            markdown,
        });
        prev_end = last + 1;
    }
    tables
}

/// Only retry the occasional page with a suspicious currency token, and
/// require a dedicated Rupee font at the actual amount before correcting it.
pub(super) fn rupee_repairs(path: &Path, pages: &[&str]) -> HashMap<usize, Vec<(String, String)>> {
    let candidates: Vec<_> = pages.iter().enumerate().filter_map(|(i, page)| {
        static SUSPICIOUS: OnceLock<Regex> = OnceLock::new();
        regex(&SUSPICIOUS, r"(?i)(?:\b[HI]\s+\d[\d,.]*\s+(?:crores?|lakhs?)\b|`\s+(?:crores?|lakhs?)\b)")
            .is_match(page).then_some(i + 1)
    }).collect();
    let mut repairs = HashMap::new();
    let mut remaining = candidates.as_slice();
    while let Some(&first) = remaining.first() {
        // One small Poppler batch for nearby candidates; never span
        // a sparse gap or buffer an unbounded conversion result.
        let end = remaining.iter().enumerate().take_while(|&(i, p)| {
            *p - first < 16 && (i == 0 || *p - remaining[i - 1] <= 4)
        }).count();
        let (batch, tail) = remaining.split_at(end);
        remaining = tail;
        let last = batch[batch.len() - 1];
        let mut command = Command::new("pdftohtml");
        command.args(["-f", &first.to_string(), "-l", &last.to_string(), "-xml", "-stdout", "-i"])
            .arg(path);
        if let Some(output) = read_command_output(&mut command, 8 * 1024 * 1024) {
            repairs.extend(rupee_repairs_from_xml(&output, batch));
        }
    }
    repairs
}

pub(super) fn read_command_output(command: &mut Command, max_bytes: usize) -> Option<String> {
    let mut child = command.stdout(Stdio::piped()).stderr(Stdio::null()).spawn().ok()?;
    let mut output = Vec::new();
    let result = child.stdout.take()?.take(max_bytes as u64 + 1).read_to_end(&mut output);
    if result.is_err() || output.len() > max_bytes {
        let _ = child.kill();
        let _ = child.wait();
        return None;
    }
    child.wait().ok()?.success().then_some(())?;
    String::from_utf8(output).ok()
}

fn rupee_repairs_from_xml(xml: &str, candidates: &[usize]) -> HashMap<usize, Vec<(String, String)>> {
    static PAGE: OnceLock<Regex> = OnceLock::new();
    static FONT: OnceLock<Regex> = OnceLock::new();
    static TEXT: OnceLock<Regex> = OnceLock::new();
    static NEXT: OnceLock<Regex> = OnceLock::new();
    let page_re = regex(&PAGE, r#"(?s)<page number="(\d+)"[^>]*>(.*?)</page>"#);
    let font_re = regex(&FONT, r#"(?i)<fontspec id="(\d+)"[^>]*family="[^"]*rupee[^"]*""#);
    let text_re = regex(&TEXT, r#"(?s)<text top="(\d+)" left="(\d+)" width="(\d+)" height="\d+" font="(\d+)">([^<]+)</text>"#);
    let next_re = regex(&NEXT, r"(?i)^(?:\d[\d,.]*\s+(?:crores?|lakhs?)|crores?|lakhs?)\b");
    let mut fonts = HashSet::new();
    let mut repairs = HashMap::new();
    for page in page_re.captures_iter(xml) {
        fonts.extend(font_re.captures_iter(&page[2]).map(|font| font[1].to_string()));
        let Ok(number) = page[1].parse::<usize>() else { continue };
        if candidates.binary_search(&number).is_err() || fonts.is_empty() {
            continue;
        }
        let spans: Vec<_> = text_re.captures_iter(&page[2]).collect();
        for pair in spans.windows(2) {
            let (glyph, amount) = (&pair[0], &pair[1]);
            let marker = glyph[5].trim();
            if !matches!(marker, "H" | "I" | "`") || !fonts.contains(&glyph[4]) {
                continue;
            }
            let coord = |c: &regex::Captures<'_>, i| c.get(i).and_then(|m| m.as_str().parse::<i32>().ok()).unwrap_or(-1000);
            if (coord(glyph, 1) - coord(amount, 1)).abs() > 6
                || (coord(glyph, 2) + coord(glyph, 3) - coord(amount, 2)).abs() > 8
            {
                continue;
            }
            if let Some(matched) = next_re.find(amount[5].trim()) {
                let suffix = matched.as_str();
                let rules: &mut Vec<_> = repairs.entry(number).or_default();
                // Matching the literal amount and scale prevents this evidence
                // from applying to the same letter in ordinary text.
                for raw in [format!("{marker} {suffix}"), format!("{marker}{suffix}")] {
                    rules.push((raw, format!("₹ {suffix}")));
                }
            }
        }
    }
    repairs
}

pub(super) fn repair_currency(text: &str, repairs: &[(String, String)]) -> String {
    let mut result = text.to_string();
    for (raw, replacement) in repairs {
        if !result.contains(raw) {
            continue;
        }
        let pattern = format!(r"(?m)(^|[^\pL\pN]){}(\b)", regex::escape(raw));
        let rx = Regex::new(&pattern).expect("escaped glyph evidence");
        if rx.find_iter(&result).take(2).count() != 1 {
            continue;
        }
        result = rx.replace_all(&result, |caps: &regex::Captures| {
            format!("{}{replacement}", &caps[1])
        }).into_owned();
    }
    result
}

pub(super) fn remove_confirmed_footer(source: &str, layout: &str) -> String {
    static FOOTER: OnceLock<Regex> = OnceLock::new();
    let footer = regex(&FOOTER, r"(?i)^(?:(\d{1,4}) {3,}(.*\b(?:annual|financial|integrated)\s+report\b.*)|(.*\b(?:annual|financial|integrated)\s+report\b.*?) {3,}(\d{1,4}))$");
    let layout = layout.trim_end();
    let (body, bottom) = layout.rsplit_once('\n').unwrap_or(("", layout));
    let Some(caps) = footer.captures(bottom.trim()) else { return source.to_string() };
    if !body.ends_with("\n\n") {
        return source.to_string();
    }
    let number = caps.get(1).or_else(|| caps.get(4)).unwrap().as_str();
    let caption = caps.get(2).or_else(|| caps.get(3)).unwrap().as_str();
    let normalized = |s: &str| s.trim().trim_matches(['#', '*']).split_whitespace().collect::<Vec<_>>().join(" ");
    let full_footer = normalized(bottom);
    let caption = normalized(caption);
    let lines: Vec<_> = source.lines().map(normalized).collect();
    let positions: Vec<_> = lines.iter().enumerate().filter_map(|(i, line)| {
        let neighboring_caption = i.checked_sub(1).and_then(|j| lines.get(j)) == Some(&caption)
            || lines.get(i + 1) == Some(&caption);
        (line == &full_footer || (line == number && neighboring_caption)).then_some(i)
    }).collect();
    let [footer_idx] = positions.as_slice() else {
        return source.to_string();
    };
    source.lines().enumerate().map(|(i, line)| {
        if i != *footer_idx { line } else if lines[i] == full_footer { caption.as_str() } else { "" }
    }).collect::<Vec<_>>().join("\n")
}

fn compact_layout<'a>(lines: impl Iterator<Item = &'a str>) -> String {
    let rows: Vec<Vec<char>> = lines.map(|l| l.trim_end().chars().collect()).collect();
    let width = rows.iter().map(Vec::len).max().unwrap_or(0);
    // Remove only page-wide blank columns. Leave intra-row offsets, blank
    // cells, and centered group headings visible in the prompt.
    let mut blank_run = 0;
    let keep: Vec<_> = (0..width).map(|x| {
        if rows.iter().any(|row| row.get(x).is_some_and(|c| *c != ' ')) {
            blank_run = 0;
            true
        } else {
            blank_run += 1;
            blank_run <= 3
        }
    }).collect();
    let mut result = Vec::new();
    for row in rows {
        let line: String = row.into_iter().zip(&keep).filter_map(|(c, keep)| keep.then_some(c)).collect();
        if line.is_empty() && result.last().is_none_or(String::is_empty) {
            continue;
        }
        result.push(line);
    }
    format!("```text\n{}\n```", result.join("\n"))
}

pub(super) fn recover_tables(layout: &str) -> Vec<ParsedElement> {
    let lines: Vec<_> = layout.lines().collect();
    if let Some(pos) = side_by_side(&lines) {
        let (left, right): (Vec<_>, Vec<_>) = lines.iter().map(|l| split_lane(l, pos)).unzip();
        return [recover_lane(&left, 1), recover_lane(&right, 1)].concat();
    }
    let tables = recover_lane(&lines, 2);
    if tables.is_empty() {
        return recover_short_schedule(&lines).into_iter().collect();
    }
    tables
}

fn recover_short_schedule(lines: &[&str]) -> Option<ParsedElement> {
    static AMOUNT_HEADER: OnceLock<Regex> = OnceLock::new();
    static DATE_HEADER: OnceLock<Regex> = OnceLock::new();
    let amount = regex(&AMOUNT_HEADER, r"(?i)\bamounts?\s*(?:\([^)]{1,40}\)|\bin\b)");
    let date = regex(&DATE_HEADER, r"(?i)\bdates?\b");
    let near_top = &lines[..lines.len().min(15)];
    let title_idx = near_top.iter().position(|l| amount.is_match(l) && gap().is_match(l.trim()))?;
    let headings_end = near_top.iter().rposition(|l| date.is_match(l) && gap().is_match(l.trim()))?;
    if headings_end <= title_idx || headings_end - title_idx > 6 {
        return None;
    }
    let start = title_idx.saturating_sub(1);
    let end = lines[headings_end + 1..].iter()
        .position(|l| l.trim().is_empty() || l.len() > 240)
        .map_or(lines.len(), |i| headings_end + 1 + i);
    let body = &lines[headings_end + 1..end];
    if !body.iter().any(|row| gap().split(row.trim()).filter(|c| amount_cell(c)).count() >= 3) {
        return None;
    }
    let headers = lines[start..=headings_end].iter().map(|l| l.trim()).collect::<Vec<_>>().join(" / ");
    Some(ParsedElement::Table {
        caption: String::new(),
        headers: headers.chars().take(300).collect(),
        proxy_text: build_table_proxy("", "", &headers, body.first().copied().unwrap_or("")),
        markdown: compact_layout(lines[start..end].iter().copied()),
    })
}

pub(super) fn merge_tables(elements: &mut Vec<ParsedElement>, recovered: Vec<ParsedElement>) {
    // Suppress only an unambiguous match of caption and the entire ordered
    // grid. An empty cell or changed header/caption may change attribution.
    let replace: Vec<_> = elements.iter().map(|legacy| {
        let mut matching = recovered.iter().filter(|r| same_grid(legacy, r));
        matching.next().is_some_and(|layout| {
            matching.next().is_none()
                && elements.iter().filter(|e| same_grid(e, layout)).take(2).count() == 1
        })
    }).collect();
    let mut replace = replace.into_iter();
    elements.retain(|_| !replace.next().unwrap_or(false));
    elements.extend(recovered);
}

fn same_grid(legacy: &ParsedElement, layout: &ParsedElement) -> bool {
    let (
        ParsedElement::Table { caption, markdown, .. },
        ParsedElement::Table { caption: physical_caption, markdown: physical, .. },
    ) = (legacy, layout) else { return false };
    if caption.is_empty() || caption != physical_caption {
        return false;
    }
    let Some(cells): Option<Vec<Vec<&str>>> = markdown.lines().filter(|line| !super::is_separator_pipe_row(line))
        .map(|line| Some(line.trim().strip_prefix('|')?.strip_suffix('|')?.split('|').map(str::trim).collect()))
        .collect() else { return false };
    if cells.len() < 2 || cells.iter().any(|row| row.len() < 2 || row.iter().any(|c| c.is_empty())) {
        return false;
    }
    let mut physical_lines = physical.lines().map(str::trim).filter(|line| !matches!(*line, "" | "```text" | "```"));
    if physical_lines.next() != Some(caption.as_str()) {
        return false;
    }
    let physical_cells: Vec<Vec<_>> = physical_lines.map(|line| gap().split(line).collect()).collect();
    cells == physical_cells
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retains_earlier_first_and_translation_header() {
        let input = concat!(
            "Statement of Income\n",
            "(₹ in millions)\n",
            "                              Year ended March 31\n",
            "                              2023          2024          2024\n",
            "                                                     Translation into\n",
            "                                                       U.S. Dollars\n",
            "Revenue                      1,200         1,600            18\n",
            "Finance expenses             (100)         (254)            (3)\n",
            "Net income                   1,100         1,346            15\n",
            "Cost                           100           254             3\n",
        );
        let tables = recover_tables(input);
        let [ParsedElement::Table { markdown, .. }] = tables.as_slice() else {
            panic!("expected one comparative table: {tables:?}");
        };
        assert!(markdown.find("2023") < markdown.find("2024"));
        assert!(markdown.contains("Translation into"));
        assert!(markdown.contains("₹ in millions"));
        assert!(markdown.contains("(254)"));
    }

    #[test]
    fn separates_tables_in_parallel_lanes() {
        let input = [
            ("Balance Sheet", "Statement of Income"),
            ("                   2025      2024", "                   2025     2024"),
            ("Cash assets         100        98", "Revenue             400      360"),
            ("Other assets        200       195", "Expenses            300      270"),
            ("Liabilities         150       140", "Profit              100       90"),
            ("Equity              150       153", "Tax expense          20       18"),
        ].map(|(left, right)| format!("{left:44}{right}")).join("\n");
        let tables = recover_tables(&input);
        assert_eq!(tables.len(), 2, "{tables:?}");
        for (table, keep, reject) in [(&tables[0], "Cash assets", "Revenue"), (&tables[1], "Revenue", "Cash assets")] {
            let ParsedElement::Table { markdown, .. } = table else { panic!("not a table") };
            assert!(markdown.contains(keep));
            assert!(!markdown.contains(reject));
        }
    }

    #[test]
    fn removes_only_corroborated_report_footer() {
        let physical = "Adjustment           42  28\n\n\n254        Annual Report 2025\n";
        // The converter may contain a genuine amount missing in Poppler.
        let source = "Adjustment 254\n\n254   Annual Report 2025";
        assert_eq!(remove_confirmed_footer(source, physical), "Adjustment 254\n\nAnnual Report 2025");
        assert_eq!(remove_confirmed_footer("Adjustment 254", physical), "Adjustment 254");
        assert_eq!(remove_confirmed_footer("Adjustment 254\n254\nAnnual Report 2025", physical),
                   "Adjustment 254\n\nAnnual Report 2025");
        assert_eq!(remove_confirmed_footer("Adjustment 254\n254", physical), "Adjustment 254\n254");
    }

    #[test]
    fn merge_requires_same_caption_and_ordered_headers_and_cells() {
        let table = |caption: &str, markdown: &str| ParsedElement::Table {
            caption: caption.to_string(),
            headers: String::new(),
            markdown: markdown.to_string(),
            proxy_text: String::new(),
        };
        let physical = table("Statement", "```text\nStatement\nLabel  2025 (€m)\nRevenue  100\n```");
        let matching = table("Statement", "| Label | 2025 (€m) |\n|----|----|\n| Revenue | 100 |");
        let different_label = table("Statement", "| Label | 2025 (€m) |\n| Expenses | 100 |");
        let different_unit = table("Statement", "| Label | 2025 (USD) |\n| Revenue | 100 |");
        let different_caption = table("Other statement", "| Label | 2025 (€m) |\n| Revenue | 100 |");
        assert!(same_grid(&matching, &physical));
        for distinct in [different_label, different_unit, different_caption] {
            assert!(!same_grid(&distinct, &physical));
        }
        let mut ambiguous = vec![matching.clone(), matching];
        merge_tables(&mut ambiguous, vec![physical]);
        assert_eq!(ambiguous.len(), 3);
    }

    #[test]
    fn preserves_multiline_headers_of_a_short_schedule() {
        let tables = recover_tables(concat!(
            "       Planned approval                           Amount ($millions)\n",
            "       Expected      Actual        Effective      Own funds   Loans   Total\n",
            "       Date          Date          Date\n",
            "Work   20-Apr-2025   20-May-2025   1-Jun-2025      143.2       0.0     143.2\n",
            "\nReported to the committee.\n",
        ));
        let [ParsedElement::Table { markdown, .. }] = tables.as_slice() else {
            panic!("expected a schedule: {tables:?}");
        };
        assert!(markdown.contains("Amount ($millions)"));
        assert!(markdown.contains("Effective"));
        assert!(markdown.contains("143.2"));
        assert!(!markdown.contains("committee"));
    }

    #[test]
    fn requires_rupee_font_at_the_amount() {
        let xml = r##"<page number="96">
<fontspec id="1" size="14" family="Subset+Rupee" color="#000000"/>
<text top="570" left="540" width="11" height="11" font="1"> H </text>
<text top="566" left="551" width="158" height="18" font="4">70 crore for the year</text>
<text top="600" left="540" width="11" height="11" font="4"> H </text>
<text top="600" left="551" width="158" height="18" font="4">3 crore</text>
</page>"##;
        let repairs = rupee_repairs_from_xml(xml, &[96]);
        assert_eq!(repair_currency("H 70 crore; H 3 crore", &repairs[&96]), "₹ 70 crore; H 3 crore");
        assert_eq!(repair_currency("H70 crore", &repairs[&96]), "₹ 70 crore");
        assert_eq!(repair_currency("H 70 crore; H 70 crore", &repairs[&96]), "H 70 crore; H 70 crore");
    }
}
