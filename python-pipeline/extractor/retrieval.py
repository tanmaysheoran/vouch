from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any
from uuid import UUID

import asyncpg

from shared.config import RetrievalConfig
from shared.db import vector_to_pg_literal
from shared.embeddings import BaseEmbedder


_STATEMENT_TITLE = re.compile(
    r"^(?:(?:statement\s+[ivx]+|[ivx]+|\d+(?:\.\d+)*)(?:\([a-z]\))?[.)]?\s+)?"
    r"(?:(?:condensed|interim|consolidated|combined|group|company|[a-z]+\s+department|unaudited)\s+)*"
    r"(?P<kind>balance sheets?|profit (?:and|or) loss accounts?"
    r"|(?:income|cash flows?|profit or loss|comprehensive income) statements?"
    r"|statements?\s+of\s+(?:financial position|financial performance|income|profit (?:or|and) loss|"
    r"operations|activities|(?:comprehensive )?income|cash[ -]flows?|"
    r"changes in (?:equity|net assets|net position)|net (?:assets|position)|(?:net )?cost|budgetary resources))"
    r"(?=\s*(?:$|\(|and\b|as (?:at|of)\b|for the\b))",
    re.I,
)
_ROW_AMOUNT = re.compile(r"^[$€£₹¥(+-]?\s*\d[\d, .]*\)?%?$")
_CELL_SPLIT = re.compile(r" {2,}|\|")
_CONTENTS_LINE = re.compile(r"(?:\.\s*){3,}|(?:\s{2,}|\|)\s*(?:[A-Z]-)?\d{1,4}\s*\|?$")
_SUPPLEMENT_ONLY = re.compile(r"\b(?:provided )?for (?:illustrative|information) purposes only\b", re.I)


def _statement_kind(page_nodes: list[ContextNode]) -> str | None:
    """Require a local statement title AND a multi-row amount grid."""
    if any(_SUPPLEMENT_ONLY.search(n.raw_content) for n in page_nodes if n.node_type == "prose_snippet"):
        return None
    headings = [n.raw_content for n in page_nodes if n.node_type == "section"]
    for n in page_nodes:
        if n.node_type != "table":
            continue
        lines = n.raw_content.splitlines()
        comparative_rows = sum(
            sum(bool(_ROW_AMOUNT.fullmatch(c.strip())) for c in _CELL_SPLIT.split(line.strip(" |"))) >= 2
            for line in lines
        )
        if comparative_rows < 4:
            continue
        caption = n.proxy_text.partition("Table: ")[2].split(" | ", 1)[0]
        title_lines = lines[:12]
        wrapped_titles = [
            f"{a.strip()} {b.strip()}" for a, b in zip(title_lines, title_lines[1:]) if a.strip() and b.strip()
        ]
        for line in [*title_lines, *wrapped_titles, caption, *headings]:
            title = line.strip(" #|")
            if not _CONTENTS_LINE.search(line) and (match := _STATEMENT_TITLE.match(title)):
                kind = match["kind"].lower().removesuffix("s")
                if "balance sheet" in kind or "financial position" in kind:
                    return "position"
                if "cash flow" in kind or "cash-flow" in kind:
                    return "cash_flow"
                if "changes in" in kind:
                    return "changes"
                return "operations"
    return None


@dataclass
class ContextNode:
    node_id: UUID
    page_num: int
    node_type: str
    section_path: str | None
    raw_content: str
    proxy_text: str
    image_path: str | None
    reading_order: int = 0  # position the parser emitted the node in (page, then this)

    @property
    def sort_key(self) -> tuple[int, int, str]:
        return (self.page_num, self.reading_order, str(self.node_id))


@dataclass
class ExtractionBundle:
    doc_id: UUID
    filename: str
    bundle_index: int
    file_path: str = ""
    page_nums: list[int] = field(default_factory=list)
    primary_node_ids: list[UUID] = field(default_factory=list)
    nodes: list[ContextNode] = field(default_factory=list)
    image_paths: list[str] = field(default_factory=list)
    has_visual_content: bool = False
    has_table: bool = False
    max_chars: int = 24000
    # page -> earlier pages of the bundle whose table the parser says continues on that page
    continued_from: dict[int, list[int]] = field(default_factory=dict)
    # the currency the document says it reports in, and the page that says so
    doc_currency: tuple[str, int] | None = None
    favored_pages: tuple[int, ...] = ()

    def render_prompt_context(self, max_chars: int | None = None) -> str:
        limit = max_chars if max_chars is not None else self.max_chars
        parts: list[str] = [f"Document: {self.filename}"]
        total_len = len(parts[0])
        seen: set[UUID] = set()
        nodes = sorted(self.nodes, key=lambda n: n.sort_key)
        if self.favored_pages and sum(len(n.raw_content) + len(n.section_path or "") + 85 for n in nodes) + total_len > limit:
            # Keep the printed order under budget. In an overfull bundle, a
            # distant footnote or narrative block must not hide the statement.
            nodes.sort(key=lambda n: (n.page_num not in self.favored_pages, n.node_type != "table"))
        for n in nodes:
            if n.node_id in seen:
                continue
            seen.add(n.node_id)
            sec = f" | Section: {n.section_path}" if n.section_path else ""
            block = (
                f"--- [Node {n.node_id} | Page {n.page_num} | Type: {n.node_type}{sec}] ---\n{n.raw_content}"
            )
            if total_len + 2 + len(block) > limit:
                if len(parts) == 1:
                    avail = max(500, limit - total_len - 40)
                    parts.append(block[:avail] + f"\n...[truncated to {limit} chars]")
                else:
                    parts.append(f"...[truncated to {limit} chars]")
                break
            parts.append(block)
            total_len += 2 + len(block)
        return "\n\n".join(parts)


async def assemble_document_bundles(
    conn: asyncpg.Connection,
    doc_id: UUID,
    filename: str,
    embedder: BaseEmbedder,
    retrieval_cfg: RetrievalConfig,
) -> list[ExtractionBundle]:
    # 1. Semantic retrieval using probe queries over embedded nodes
    candidate_ids: set[UUID] = set()
    node_scores: dict[UUID, float] = {}
    if retrieval_cfg.probe_queries:
        probe_vecs = await embedder.embed(retrieval_cfg.probe_queries)
        for vec in probe_vecs:
            vec_lit = vector_to_pg_literal(vec)
            rows = await conn.fetch(
                """
                SELECT node_id, 1 - (embedding <=> $2::vector) AS similarity
                FROM staging.nodes
                WHERE doc_id = $1
                  AND embedding IS NOT NULL
                  AND embedding_model = $3
                ORDER BY embedding <=> $2::vector ASC
                LIMIT $4
                """,
                doc_id,
                vec_lit,
                embedder.model_name,
                retrieval_cfg.top_k_nodes_per_probe,
            )
            for r in rows:
                sim = float(r["similarity"])
                if sim >= retrieval_cfg.min_similarity:
                    nid = r["node_id"]
                    candidate_ids.add(nid)
                    node_scores[nid] = max(node_scores.get(nid, 0.0), sim)

    doc_meta = await conn.fetchrow(
        "SELECT page_count, file_path FROM staging.documents WHERE doc_id = $1",
        doc_id,
    )
    page_count = int(doc_meta["page_count"] or 0) if doc_meta else 0
    file_path = str(doc_meta["file_path"] or "") if doc_meta else ""

    # 2. Full coverage for small docs; controlled semantic + visual selection for large reports
    is_small_doc = page_count <= retrieval_cfg.small_doc_page_threshold
    if is_small_doc:
        mandatory_rows = await conn.fetch(
            """
            SELECT node_id
            FROM staging.nodes
            WHERE doc_id = $1
              AND node_type IN ('table', 'scanned_page', 'prose_snippet', 'image_figure')
            ORDER BY page_num ASC, reading_order ASC NULLS LAST, node_id
            """,
            doc_id,
        )
        for r in mandatory_rows:
            candidate_ids.add(r["node_id"])
    else:
        scanned_rows = await conn.fetch(
            """
            SELECT node_id
            FROM staging.nodes
            WHERE doc_id = $1
              AND node_type = 'scanned_page'
            ORDER BY page_num ASC, reading_order ASC NULLS LAST, node_id
            LIMIT 2
            """,
            doc_id,
        )
        for r in scanned_rows:
            candidate_ids.add(r["node_id"])

        if not candidate_ids:
            fallback_rows = await conn.fetch(
                """
                SELECT node_id
                FROM staging.nodes
                WHERE doc_id = $1
                  AND node_type = 'table'
                ORDER BY page_num ASC, reading_order ASC NULLS LAST, node_id
                LIMIT 10
                """,
                doc_id,
            )
            for r in fallback_rows:
                candidate_ids.add(r["node_id"])

    if not candidate_ids and is_small_doc:
        return []

    all_nodes_rows = await conn.fetch(
        """
        SELECT node_id, page_num, node_type, parent_node_id, section_path,
               raw_content, proxy_text, image_path, COALESCE(reading_order, 2147483647) AS reading_order
        FROM staging.nodes
        WHERE doc_id = $1
        ORDER BY page_num ASC, reading_order ASC, node_id
        """,
        doc_id,
    )
    node_map: dict[UUID, ContextNode] = {}
    nodes_by_page: dict[int, list[UUID]] = {}
    for r in all_nodes_rows:
        nid = r["node_id"]
        node_map[nid] = ContextNode(
            node_id=nid,
            page_num=r["page_num"],
            node_type=r["node_type"],
            section_path=r["section_path"],
            raw_content=r["raw_content"],
            proxy_text=r["proxy_text"],
            image_path=r["image_path"],
            reading_order=r["reading_order"],
        )
        nodes_by_page.setdefault(int(r["page_num"]), []).append(nid)

    edge_rows = await conn.fetch(
        """
        SELECT source_node_id, target_node_id, edge_type
        FROM staging.edges
        WHERE doc_id = $1
        ORDER BY source_node_id, target_node_id, edge_type
        """,
        doc_id,
    )

    adj: dict[UUID, set[UUID]] = {}
    footnote_adj: dict[UUID, set[UUID]] = {}
    table_cont_adj: dict[UUID, set[UUID]] = {}
    for e in edge_rows:
        s, t, etype = e["source_node_id"], e["target_node_id"], e["edge_type"]
        adj.setdefault(s, set()).add(t)
        adj.setdefault(t, set()).add(s)
        if etype == "CONTINUES_TABLE":
            table_cont_adj.setdefault(s, set()).add(t)
            table_cont_adj.setdefault(t, set()).add(s)
        elif etype == "REFERENCES_FOOTNOTE":
            footnote_adj.setdefault(s, set()).add(t)

    def _continued_from(node_ids: Any) -> dict[int, list[int]]:
        ids = {nid for nid in node_ids if nid in node_map}
        out: dict[int, set[int]] = {}
        for nid in ids:
            for other in table_cont_adj.get(nid, ()):
                if other in ids and node_map[other].page_num < node_map[nid].page_num:
                    out.setdefault(node_map[nid].page_num, set()).add(node_map[other].page_num)
        return {p: sorted(v) for p, v in out.items()}

    if is_small_doc:
        # Preserve exact intact table-chain + prose grouping on small docs & synthetic fixtures
        visited_primary: set[UUID] = set()
        bundles: list[ExtractionBundle] = []

        def _collect_table_chain(start_id: UUID, max_chain: int = 4) -> list[UUID]:
            chain: list[UUID] = []
            queue = [start_id]
            seen_chain = {start_id}
            while queue and len(chain) < max_chain:
                cur = queue.pop(0)
                if cur in visited_primary:
                    continue
                chain.append(cur)
                nxt_nodes = sorted(
                    (n for n in table_cont_adj.get(cur, ()) if n not in seen_chain and n in node_map),
                    key=lambda nid: node_map[nid].sort_key,
                )
                for nxt in nxt_nodes:
                    seen_chain.add(nxt)
                    queue.append(nxt)
            return chain

        ordered_candidates = sorted(
            [nid for nid in candidate_ids if nid in node_map],
            key=lambda nid: (node_map[nid].page_num, node_map[nid].node_type != "table", node_map[nid].sort_key),
        )

        for nid in ordered_candidates:
            if nid in visited_primary:
                continue
            node = node_map[nid]
            if node.node_type == "table":
                chain_ids = _collect_table_chain(nid, max_chain=4)
                if not chain_ids:
                    continue
                for cid in chain_ids:
                    visited_primary.add(cid)

                bundle_node_ids: set[UUID] = set(chain_ids)
                for cid in chain_ids:
                    for neighbor in adj.get(cid, ()):
                        if neighbor in node_map:
                            bundle_node_ids.add(neighbor)

                chain_pages = {node_map[cid].page_num for cid in chain_ids if cid in node_map}
                for cand_id in ordered_candidates:
                    if cand_id not in visited_primary and cand_id in node_map:
                        cn = node_map[cand_id]
                        if cn.node_type in ("prose_snippet", "image_figure") and cn.page_num in chain_pages:
                            bundle_node_ids.add(cand_id)
                            visited_primary.add(cand_id)
                            for neighbor in adj.get(cand_id, ()):
                                if neighbor in node_map:
                                    bundle_node_ids.add(neighbor)

                b_nodes = sorted((node_map[bid] for bid in bundle_node_ids if bid in node_map), key=lambda n: n.sort_key)
                b_pages = sorted({n.page_num for n in b_nodes})
                bundles.append(
                    ExtractionBundle(
                        doc_id=doc_id,
                        filename=filename,
                        bundle_index=len(bundles),
                        file_path=file_path,
                        page_nums=b_pages,
                        primary_node_ids=chain_ids,
                        nodes=b_nodes,
                        image_paths=[n.image_path for n in b_nodes if n.image_path],
                        has_visual_content=any(
                            n.node_type in ("scanned_page", "image_figure") for n in b_nodes
                        ),
                        has_table=True,
                        max_chars=retrieval_cfg.max_chars_per_bundle,
                        continued_from=_continued_from(bundle_node_ids),
                    )
                )

        remaining_ids = [
            nid
            for nid in ordered_candidates
            if nid not in visited_primary
            and node_map[nid].node_type in ("prose_snippet", "scanned_page", "image_figure")
        ]
        chunk_size = 6
        for i in range(0, len(remaining_ids), chunk_size):
            chunk = remaining_ids[i : i + chunk_size]
            bundle_node_ids = set(chunk)
            for nid in chunk:
                visited_primary.add(nid)
                for neighbor in adj.get(nid, ()):
                    if neighbor in node_map:
                        bundle_node_ids.add(neighbor)
            b_nodes = sorted((node_map[bid] for bid in bundle_node_ids if bid in node_map), key=lambda n: n.sort_key)
            b_pages = sorted({n.page_num for n in b_nodes})
            bundles.append(
                ExtractionBundle(
                    doc_id=doc_id,
                    filename=filename,
                    bundle_index=len(bundles),
                    file_path=file_path,
                    page_nums=b_pages,
                    primary_node_ids=chunk,
                    nodes=b_nodes,
                    image_paths=[n.image_path for n in b_nodes if n.image_path],
                    has_visual_content=any(
                        n.node_type in ("scanned_page", "image_figure") for n in b_nodes
                    ),
                    has_table=any(n.node_type == "table" for n in b_nodes),
                    max_chars=retrieval_cfg.max_chars_per_bundle,
                )
            )
        return bundles

    # 3. Large documents: controlled page-centric bundles preserving full page headers/tables + 1-hop footnotes
    statement_pages = {
        p: kind
        for p, ids in nodes_by_page.items()
        if (kind := _statement_kind([node_map[nid] for nid in ids]))
    }
    cand_pages = sorted({node_map[nid].page_num for nid in candidate_ids if nid in node_map})
    page_scores: dict[int, float] = {}
    for p in cand_pages:
        p_nids = nodes_by_page.get(p, [])
        best = max((node_scores.get(nid, 0.30) for nid in p_nids), default=0.30)
        has_tbl = any(node_map[nid].node_type == "table" for nid in p_nids)
        has_vis = any(node_map[nid].node_type in ("image_figure", "scanned_page") for nid in p_nids)
        page_scores[p] = best + (0.08 if has_tbl else 0.0) + (0.05 if has_vis else 0.0)

    max_p = max(1, retrieval_cfg.max_pages_per_bundle)
    windows: list[list[int]] = []
    cur_win: list[int] = []
    for p in cand_pages:
        if not cur_win:
            cur_win = [p]
            continue
        prev_p = cur_win[-1]
        contiguous = p == prev_p + 1
        linked = any(
            node_map[nxt].page_num == p
            for nid in nodes_by_page.get(prev_p, [])
            for nxt in table_cont_adj.get(nid, ())
            if nxt in node_map
        )
        if len(cur_win) < max_p and (contiguous or linked):
            cur_win.append(p)
        else:
            windows.append(cur_win)
            cur_win = [p]
    if cur_win:
        windows.append(cur_win)

    scored_windows = sorted(
        windows,
        key=lambda win: max((page_scores.get(p, 0.0) for p in win), default=0.0),
        reverse=True,
    )[: retrieval_cfg.max_bundles_per_doc]
    # Reserve a bounded share of the existing budget for statement families
    # that did not make semantic selection. Leave room for notes and narrative.
    reserve = retrieval_cfg.max_bundles_per_doc // 3
    for p, kind in sorted(statement_pages.items(), key=lambda item: (-page_scores.get(item[0], 0.0), item[0])):
        if not reserve:
            break
        if any(statement_pages.get(q) == kind for win in scored_windows for q in win):
            continue
        if len(scored_windows) >= retrieval_cfg.max_bundles_per_doc:
            replace = next(
                (i for i in range(len(scored_windows) - 1, -1, -1)
                 if not any(q in statement_pages for q in scored_windows[i])),
                None,
            )
            if replace is None:
                break
            scored_windows.pop(replace)
        scored_windows.append([p])
        reserve -= 1
    scored_windows.sort(key=lambda win: win[0])

    bundles = []
    for b_idx, win_pages in enumerate(scored_windows):
        primary_ids: list[UUID] = []
        bundle_node_ids: set[UUID] = set()
        for p in win_pages:
            for nid in nodes_by_page.get(p, []):
                bundle_node_ids.add(nid)
                if node_map[nid].node_type != "section":
                    primary_ids.append(nid)
                for fn_id in footnote_adj.get(nid, ()):
                    if fn_id in node_map:
                        bundle_node_ids.add(fn_id)

        ordered_ids = [
            nid
            for p in win_pages
            for nid in nodes_by_page.get(p, [])
            if nid in bundle_node_ids
        ] + sorted(
            [nid for nid in bundle_node_ids if node_map[nid].page_num not in win_pages],
            key=lambda nid: node_map[nid].sort_key,
        )
        b_nodes = [node_map[nid] for nid in ordered_ids if nid in node_map]
        bundles.append(
            ExtractionBundle(
                doc_id=doc_id,
                filename=filename,
                bundle_index=b_idx,
                file_path=file_path,
                page_nums=win_pages,
                primary_node_ids=primary_ids,
                nodes=b_nodes,
                image_paths=[n.image_path for n in b_nodes if n.image_path],
                has_visual_content=any(
                    n.node_type in ("scanned_page", "image_figure") for n in b_nodes
                ),
                has_table=any(n.node_type == "table" for n in b_nodes),
                max_chars=retrieval_cfg.max_chars_per_bundle,
                continued_from=_continued_from(bundle_node_ids),
                favored_pages=tuple(p for p in win_pages if p in statement_pages),
            )
        )

    return bundles
