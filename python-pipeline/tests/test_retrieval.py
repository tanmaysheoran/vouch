from uuid import uuid4

from extractor.retrieval import ContextNode, ExtractionBundle, _statement_kind


def _node(kind: str, raw: str, order: int = 0) -> ContextNode:
    return ContextNode(uuid4(), 8, kind, None, raw, "", None, order)


def test_statement_reservation_requires_a_local_title_and_comparative_amounts() -> None:
    title = "Consolidated Statement of Financial Position"
    table = _node("table", "\n".join([
        title,
        "                               2025      2024",
        "Cash and cash equivalents      900       800",
        "Total assets                  1800      1700",
        "Total liabilities              400       450",
        "Total equity                  1400      1250",
    ]))
    toc = _node("table", "\n".join([
        f"{title}  . . . . .     2025    2024",
        "Statement of Income             11      15",
        "Statement of Cash Flows          12      16",
        "Statement of Changes in Equity  13      18",
    ]))
    cross_ref = _node("section", f"See the {title} for more information")
    body_only = _node("table", table.raw_content.split("\n", 1)[1])
    body_only.section_path = title  # this may have been inherited from another page
    assert _statement_kind([table]) == "position"
    assert _statement_kind([toc]) is None
    assert _statement_kind([cross_ref, body_only]) is None


def test_overfull_bundle_can_keep_a_statement_before_long_prose() -> None:
    table = _node("table", "Cash and cash equivalents    845    822", order=1)
    first = _node("prose_snippet", "Narrative. " * 200, order=0)
    bundle = ExtractionBundle(uuid4(), "excerpt.pdf", 0, nodes=[first, table], favored_pages=(8,))
    assert bundle.render_prompt_context().index("Narrative.") < bundle.render_prompt_context().index(table.raw_content)
    assert table.raw_content in bundle.render_prompt_context(max_chars=800)
