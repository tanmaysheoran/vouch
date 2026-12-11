use regex::Regex;
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use uuid::Uuid;

use crate::filter::extract_numbers;
use crate::parser::{normalize_footnote_key, ParsedElement, ParsedPage};

static FOOTNOTE_REF_RE: OnceLock<Regex> = OnceLock::new();

fn footnote_ref_re() -> &'static Regex {
    FOOTNOTE_REF_RE.get_or_init(|| {
        Regex::new(r"(?i)(note\s+\d+|footnote\s+\d+|\[\d+\])").expect("valid footnote ref regex")
    })
}

#[derive(Debug, Clone)]
pub struct DocumentNode {
    pub node_id: Uuid,
    pub page_num: usize,
    pub node_type: &'static str,
    pub parent_node_id: Option<Uuid>,
    pub section_path: Option<String>,
    pub raw_content: String,
    pub proxy_text: String,
    pub extracted_numbers: Vec<f64>,
    pub image_path: Option<String>,
}

#[derive(Debug, Clone)]
pub struct DocumentEdge {
    pub source_node_id: Uuid,
    pub target_node_id: Uuid,
    pub edge_type: &'static str,
    pub metadata: serde_json::Value,
}

pub fn build_document_graph(pages: Vec<ParsedPage>) -> (Vec<DocumentNode>, Vec<DocumentEdge>) {
    let mut nodes: Vec<DocumentNode> = Vec::new();
    let mut edges: Vec<DocumentEdge> = Vec::new();

    let mut current_section_id: Option<Uuid> = None;
    let mut current_section_path: Option<String> = None;

    // Footnote lookup: normalized marker key -> node_id
    let mut footnote_map: HashMap<String, Uuid> = HashMap::new();
    // Candidate nodes to scan for footnote references after all pages are loaded
    let mut ref_candidates: Vec<(Uuid, String)> = Vec::new();

    // Track last table across pages for CONTINUES_TABLE detection
    let mut prev_page_last_table: Option<(Uuid, usize, String)> = None;

    for page in pages {
        let mut first_table_on_page = true;
        let mut last_table_on_this_page: Option<(Uuid, usize, String)> = None;

        for elem in page.elements {
            match elem {
                ParsedElement::Section { title } => {
                    let node_id = Uuid::new_v4();
                    current_section_id = Some(node_id);
                    current_section_path = Some(title.clone());
                    nodes.push(DocumentNode {
                        node_id,
                        page_num: page.page_num,
                        node_type: "section",
                        parent_node_id: None,
                        section_path: current_section_path.clone(),
                        raw_content: title,
                        proxy_text: String::new(),
                        extracted_numbers: Vec::new(),
                        image_path: None,
                    });
                }
                ParsedElement::Table {
                    caption,
                    headers,
                    markdown,
                    proxy_text,
                } => {
                    let node_id = Uuid::new_v4();
                    let numbers = extract_numbers(&markdown);
                    let section_path = if markdown.starts_with("```text\n") && !caption.is_empty() {
                        Some(caption.clone())
                    } else {
                        current_section_path.clone()
                    };
                    if let Some(sec_id) = current_section_id {
                        edges.push(DocumentEdge {
                            source_node_id: sec_id,
                            target_node_id: node_id,
                            edge_type: "CONTAINS",
                            metadata: json!({"page_num": page.page_num}),
                        });
                    }

                    // Multi-page CONTINUES_TABLE check
                    if first_table_on_page {
                        if let Some((prev_id, prev_page, ref prev_headers)) = prev_page_last_table {
                            if page.page_num == prev_page + 1
                                && is_table_continuation(&caption, &markdown, prev_headers, &headers)
                            {
                                edges.push(DocumentEdge {
                                    source_node_id: prev_id,
                                    target_node_id: node_id,
                                    edge_type: "CONTINUES_TABLE",
                                    metadata: json!({"from_page": prev_page, "to_page": page.page_num}),
                                });
                            }
                        }
                        first_table_on_page = false;
                    }

                    last_table_on_this_page = Some((node_id, page.page_num, headers));
                    ref_candidates.push((node_id, format!("{}\n{}", caption, markdown)));

                    nodes.push(DocumentNode {
                        node_id,
                        page_num: page.page_num,
                        node_type: "table",
                        parent_node_id: current_section_id,
                        section_path,
                        raw_content: markdown,
                        proxy_text,
                        extracted_numbers: numbers,
                        image_path: None,
                    });
                }
                ParsedElement::ProseSnippet { content } => {
                    let node_id = Uuid::new_v4();
                    let numbers = extract_numbers(&content);
                    if let Some(sec_id) = current_section_id {
                        edges.push(DocumentEdge {
                            source_node_id: sec_id,
                            target_node_id: node_id,
                            edge_type: "CONTAINS",
                            metadata: json!({"page_num": page.page_num}),
                        });
                    }
                    ref_candidates.push((node_id, content.clone()));
                    nodes.push(DocumentNode {
                        node_id,
                        page_num: page.page_num,
                        node_type: "prose_snippet",
                        parent_node_id: current_section_id,
                        section_path: current_section_path.clone(),
                        raw_content: content.clone(),
                        proxy_text: content,
                        extracted_numbers: numbers,
                        image_path: None,
                    });
                }
                ParsedElement::Footnote {
                    marker_key,
                    content,
                } => {
                    let node_id = Uuid::new_v4();
                    let numbers = extract_numbers(&content);
                    if let Some(sec_id) = current_section_id {
                        edges.push(DocumentEdge {
                            source_node_id: sec_id,
                            target_node_id: node_id,
                            edge_type: "CONTAINS",
                            metadata: json!({"page_num": page.page_num}),
                        });
                    }
                    footnote_map.entry(marker_key).or_insert(node_id);
                    nodes.push(DocumentNode {
                        node_id,
                        page_num: page.page_num,
                        node_type: "footnote",
                        parent_node_id: current_section_id,
                        section_path: current_section_path.clone(),
                        raw_content: content.clone(),
                        proxy_text: content,
                        extracted_numbers: numbers,
                        image_path: None,
                    });
                }
                ParsedElement::ScannedPage { image_path } => {
                    let node_id = Uuid::new_v4();
                    if let Some(sec_id) = current_section_id {
                        edges.push(DocumentEdge {
                            source_node_id: sec_id,
                            target_node_id: node_id,
                            edge_type: "CONTAINS",
                            metadata: json!({"page_num": page.page_num}),
                        });
                    }
                    nodes.push(DocumentNode {
                        node_id,
                        page_num: page.page_num,
                        node_type: "scanned_page",
                        parent_node_id: current_section_id,
                        section_path: current_section_path.clone(),
                        raw_content: format!("Scanned page {}", page.page_num),
                        proxy_text: format!("Scanned financial document page {}", page.page_num),
                        extracted_numbers: Vec::new(),
                        image_path: Some(image_path),
                    });
                }
                ParsedElement::ImageFigure { caption, proxy_text } => {
                    let node_id = Uuid::new_v4();
                    let numbers = extract_numbers(&caption);
                    if let Some(sec_id) = current_section_id {
                        edges.push(DocumentEdge {
                            source_node_id: sec_id,
                            target_node_id: node_id,
                            edge_type: "CONTAINS",
                            metadata: json!({"page_num": page.page_num}),
                        });
                    }
                    nodes.push(DocumentNode {
                        node_id,
                        page_num: page.page_num,
                        node_type: "image_figure",
                        parent_node_id: current_section_id,
                        section_path: current_section_path.clone(),
                        raw_content: caption,
                        proxy_text,
                        extracted_numbers: numbers,
                        image_path: None,
                    });
                }
            }
        }

        if last_table_on_this_page.is_some() {
            prev_page_last_table = last_table_on_this_page;
        }
    }

    // Link footnote references (including across distant pages)
    let mut seen_edges: HashSet<(Uuid, Uuid)> = HashSet::new();
    for (src_id, text) in ref_candidates {
        for cap in footnote_ref_re().captures_iter(&text) {
            if let Some(key) = normalize_footnote_key(&cap[1]) {
                if let Some(&target_id) = footnote_map.get(&key) {
                    if src_id != target_id && seen_edges.insert((src_id, target_id)) {
                        edges.push(DocumentEdge {
                            source_node_id: src_id,
                            target_node_id: target_id,
                            edge_type: "REFERENCES_FOOTNOTE",
                            metadata: json!({"marker": key}),
                        });
                    }
                }
            }
        }
        // Also check symbol markers (* or †) if defined
        if text.contains('*') {
            if let Some(&target_id) = footnote_map.get("sym:*") {
                if src_id != target_id && seen_edges.insert((src_id, target_id)) {
                    edges.push(DocumentEdge {
                        source_node_id: src_id,
                        target_node_id: target_id,
                        edge_type: "REFERENCES_FOOTNOTE",
                        metadata: json!({"marker": "sym:*"}),
                    });
                }
            }
        }
        if text.contains('†') {
            if let Some(&target_id) = footnote_map.get("sym:dagger") {
                if src_id != target_id && seen_edges.insert((src_id, target_id)) {
                    edges.push(DocumentEdge {
                        source_node_id: src_id,
                        target_node_id: target_id,
                        edge_type: "REFERENCES_FOOTNOTE",
                        metadata: json!({"marker": "sym:dagger"}),
                    });
                }
            }
        }
    }

    (nodes, edges)
}

fn is_table_continuation(
    caption: &str,
    markdown: &str,
    prev_headers: &str,
    curr_headers: &str,
) -> bool {
    let combined = format!("{} {}", caption, markdown).to_lowercase();
    if combined.contains("continued") || combined.contains("(cont") {
        return true;
    }
    let prev_cols: HashSet<&str> = prev_headers
        .split('|')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let curr_cols: HashSet<&str> = curr_headers
        .split('|')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if prev_cols.len() >= 2 && prev_cols.intersection(&curr_cols).count() >= 2 {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_page_elements;

    #[test]
    fn detects_distant_footnote_and_table_continuation_edges() {
        let p1 = r#"
# Schedule of Disbursements

Q1 Activity (in $ millions)
| Recipient | Tranche | Amount | Notes |
| --- | --- | --- | --- |
| SolarGrid Holdings | Tranche A | $14.5 | Note 14 |
"#;
        let p2 = r#"
Q1 Activity (Continued)
| Recipient | Tranche | Amount | Notes |
| --- | --- | --- | --- |
| MetroRail Partners | Tranche B | $8.0 | |
"#;
        let p3 = r#"
# Explanatory Notes
Note 14: The $2.5 million advisory fee offset (2.5) applies to Tranche A disbursements.
"#;

        let pages = vec![
            ParsedPage {
                page_num: 1,
                elements: parse_page_elements(p1),
            },
            ParsedPage {
                page_num: 2,
                elements: parse_page_elements(p2),
            },
            ParsedPage {
                page_num: 3,
                elements: parse_page_elements(p3),
            },
        ];

        let (nodes, edges) = build_document_graph(pages);
        assert!(nodes.iter().any(|n| n.node_type == "table" && n.page_num == 1));
        assert!(nodes.iter().any(|n| n.node_type == "table" && n.page_num == 2));
        assert!(nodes.iter().any(|n| n.node_type == "footnote" && n.page_num == 3));

        assert!(edges.iter().any(|e| e.edge_type == "CONTINUES_TABLE"));
        assert!(edges.iter().any(|e| e.edge_type == "REFERENCES_FOOTNOTE"));
    }
}
