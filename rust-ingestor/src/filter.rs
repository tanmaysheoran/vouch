use regex::Regex;
use std::sync::OnceLock;

static DIGIT_RE: OnceLock<Regex> = OnceLock::new();
static FINANCIAL_SIGNAL_RE: OnceLock<Regex> = OnceLock::new();
static NUMBER_RE: OnceLock<Regex> = OnceLock::new();

fn digit_re() -> &'static Regex {
    DIGIT_RE.get_or_init(|| Regex::new(r"\d").expect("valid digit regex"))
}

fn financial_signal_re() -> &'static Regex {
    FINANCIAL_SIGNAL_RE.get_or_init(|| {
        Regex::new(
            r"(?i)(\$|€|£|₹|¥|\bUSD\b|\bEUR\b|\bGBP\b|\bINR\b|%|\bbps\b|\bmillion\b|\bbillion\b|\bthousand\b|\bcrore\b|\blakh\b|\bmn\b|\bbn\b|\bmm\b|\(\s*\d[\d,]*(\.\d+)?\s*\)|\b(revenue|disbursed|disbursement|committed|commitment|drawn|drawdown|income|assets|liabilities|equity|ebitda|tranche|capital|total|net|margin|balance|cash|expense|profit|loss|distribution|nav|interest|tax|fee|fees)\b)"
        )
        .expect("valid financial signal regex")
    })
}

fn number_re() -> &'static Regex {
    NUMBER_RE.get_or_init(|| {
        Regex::new(r"\(\s*\d[\d,]*(?:\.\d+)?\s*\)|[-+]?\d[\d,]*(?:\.\d+)?")
            .expect("valid number regex")
    })
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0;
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i];
        if (ch == b'.' || ch == b'!' || ch == b'?')
            && i + 1 < bytes.len()
            && bytes[i + 1].is_ascii_whitespace()
        {
            let slice = text[start..=i].trim();
            if !slice.is_empty() {
                out.push(slice.to_string());
            }
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            start = j;
            i = j;
            continue;
        }
        i += 1;
    }
    if start < text.len() {
        let tail = text[start..].trim();
        if !tail.is_empty() {
            out.push(tail.to_string());
        }
    }
    out
}

/// Returns true if the text contains at least one ASCII digit.
pub fn has_digits(text: &str) -> bool {
    digit_re().is_match(text)
}

/// Returns true if the text contains digits AND at least one financial signal.
pub fn has_financial_signal(text: &str) -> bool {
    has_digits(text) && financial_signal_re().is_match(text)
}

/// Extracts numeric values from text, converting parenthetical negatives like `(2.5)` to `-2.5`.
pub fn extract_numbers(text: &str) -> Vec<f64> {
    let mut results = Vec::new();
    for m in number_re().find_iter(text) {
        let raw = m.as_str().trim();
        let is_paren_neg = raw.starts_with('(') && raw.ends_with(')');
        let cleaned = raw
            .trim_start_matches('(')
            .trim_end_matches(')')
            .replace(',', "")
            .trim()
            .to_string();
        if let Ok(mut val) = cleaned.parse::<f64>() {
            if is_paren_neg && val > 0.0 {
                val = -val;
            }
            results.push(val);
        }
    }
    results
}

/// Filters prose paragraphs: drops zero-digit boilerplate and keeps +-2 sentence context windows
/// around sentences with financial signals.
pub fn window_prose_snippets(paragraph: &str) -> Vec<String> {
    let trimmed = paragraph.trim();
    if trimmed.is_empty() || !has_digits(trimmed) {
        return Vec::new();
    }

    let sentences = split_sentences(trimmed);

    if sentences.is_empty() {
        return Vec::new();
    }

    let mut signal_indices = Vec::new();
    for (idx, sent) in sentences.iter().enumerate() {
        if has_financial_signal(sent) {
            signal_indices.push(idx);
        }
    }

    if signal_indices.is_empty() {
        return Vec::new();
    }

    // Merge overlapping [idx-2, idx+2] windows
    let mut windows: Vec<(usize, usize)> = Vec::new();
    for idx in signal_indices {
        let start = idx.saturating_sub(2);
        let end = (idx + 2).min(sentences.len() - 1);
        if let Some(last) = windows.last_mut() {
            if start <= last.1 + 1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        windows.push((start, end));
    }

    windows
        .into_iter()
        .map(|(s, e)| sentences[s..=e].join(" "))
        .collect()
}

/// Builds clean semantic proxy text for tables without noisy raw number grids.
pub fn build_table_proxy(section: &str, caption: &str, headers: &str, intro: &str) -> String {
    let mut parts = Vec::new();
    if !section.trim().is_empty() {
        parts.push(format!("Section: {}", section.trim()));
    }
    if !caption.trim().is_empty() {
        parts.push(format!("Table: {}", caption.trim()));
    }
    if !headers.trim().is_empty() {
        parts.push(format!("Columns: {}", headers.trim()));
    }
    if !intro.trim().is_empty() {
        parts.push(format!("Context: {}", intro.trim()));
    }
    parts.join(" | ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drops_zero_digit_boilerplate() {
        let boilerplate = "This document contains confidential information intended solely for institutional partners. All rights reserved under applicable law.";
        assert!(!has_digits(boilerplate));
        assert!(window_prose_snippets(boilerplate).is_empty());
    }

    #[test]
    fn keeps_plus_minus_two_sentence_window_around_financial_signal() {
        let prose = "Intro sentence one. Background context two. Apex Infra Fund II disbursed $14.5 million to SolarGrid Holdings in Q1 2025. Tranche B was drawn on March 15. Trailing note five. Unrelated trailing six. Unrelated trailing seven.";
        let snippets = window_prose_snippets(prose);
        assert_eq!(snippets.len(), 1);
        assert!(snippets[0].contains("Intro sentence one."));
        assert!(snippets[0].contains("$14.5 million"));
        assert!(snippets[0].contains("Trailing note five."));
        assert!(!snippets[0].contains("Unrelated trailing seven."));
    }

    #[test]
    fn extracts_parenthetical_negatives_and_commas() {
        let nums = extract_numbers("Revenue $1,250.50 million, fee offset (2.5), net 1,248.00.");
        assert_eq!(nums, vec![1250.5, -2.5, 1248.0]);
    }

    #[test]
    fn builds_table_proxy_text() {
        let proxy = build_table_proxy(
            "Schedule of Disbursements",
            "Q1-Q2 2025 Fund Activity (in $ millions)",
            "Recipient | Tranche | Amount | Period",
            "The following table summarizes capital calls.",
        );
        assert!(proxy.contains("Section: Schedule of Disbursements"));
        assert!(proxy.contains("Table: Q1-Q2 2025 Fund Activity"));
        assert!(proxy.contains("Columns: Recipient | Tranche | Amount | Period"));
    }
}
