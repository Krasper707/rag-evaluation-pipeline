# src/ingestion.py
import argparse
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import pymupdf

ALLOWED_NON_ASCII = {"₹", "§"}


def normalize_unicode(text: str) -> str:
    """Fold Latin-1 accents (crèche -> creche), normalize quotes/dashes, keep ₹/§, drop mojibake."""
    replacements = {
        "\xa0": " ",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2022": "-",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)

    out_chars: List[str] = []
    for ch in text:
        code = ord(ch)
        if code < 128 or ch in ALLOWED_NON_ASCII:
            out_chars.append(ch)
        elif 0x00C0 <= code <= 0x00FF:
            folded = unicodedata.normalize("NFKD", ch)
            out_chars.extend(c for c in folded if ord(c) < 128)
    return "".join(out_chars)


def strip_toc_lines(text: str) -> Tuple[str, int]:
    """Remove individual Table-of-Contents / Index lines ('1. Preamble .... 3')."""
    kept_lines: List[str] = []
    removed = 0
    toc_line_re = re.compile(r"^.+\.{4,}\s*\d+\s*$")

    for line in text.splitlines():
        if toc_line_re.match(line.strip()):
            removed += 1
            continue
        kept_lines.append(line)
    return "\n".join(kept_lines), removed


def clean_pdf_text(text: str) -> str:
    """Clean extracted PDF text while preserving paragraph breaks and legal tokens."""
    text = normalize_unicode(text)
    text = re.sub(r"\.{4,}", " ", text)
    text = re.sub(r"_{4,}", " ", text)  # clean ASCII underline bars like ______
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = re.sub(r"(?m)^(\d+\.|\([a-zA-Z0-9]+\))\s*\n\s*", r"\1 ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def get_horizontal_spans(page: pymupdf.Page) -> Tuple[List[Tuple[float, float, float, float, str]], int]:
    """
    Extract all non-rotated/horizontal text spans from page.get_text('dict'),
    dropping diagonal watermark spans without erasing underlying horizontal text.
    Returns ([(x0, y0, x1, y1, text), ...], dropped_diagonal_count).
    """
    spans: List[Tuple[float, float, float, float, str]] = []
    dropped = 0
    text_dict = page.get_text("dict")

    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            dx, dy = line.get("dir", (1.0, 0.0))
            is_diagonal = 0.05 < abs(dx) < 0.95 and 0.05 < abs(dy) < 0.95
            for span in line.get("spans", []):
                txt = span.get("text", "")
                if not txt.strip():
                    continue
                if is_diagonal:
                    dropped += 1
                    continue
                x0, y0, x1, y1 = span["bbox"]
                spans.append((x0, y0, x1, y1, txt))

    return spans, dropped


def _spans_to_text(spans: List[Tuple[float, float, float, float, str]], join_lines_with: str = "\n") -> str:
    """Group spans into visual lines (3pt y-tolerance) and join left-to-right."""
    if not spans:
        return ""
    sorted_spans = sorted(spans, key=lambda s: (round(s[1] / 3.0), s[0]))

    lines: List[List[Tuple[float, float, float, float, str]]] = []
    current_line: List[Tuple[float, float, float, float, str]] = [sorted_spans[0]]
    current_y = sorted_spans[0][1]

    for sp in sorted_spans[1:]:
        if abs(sp[1] - current_y) <= 4.0:
            current_line.append(sp)
        else:
            lines.append(sorted(current_line, key=lambda s: s[0]))
            current_line = [sp]
            current_y = sp[1]
    lines.append(sorted(current_line, key=lambda s: s[0]))

    line_strings = [" ".join(s[4].strip() for s in ln if s[4].strip()) for ln in lines]
    return join_lines_with.join(ls for ls in line_strings if ls)


def _normalize_edge_line(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def strip_repeating_headers_footers(pages_text: List[str]) -> Tuple[List[str], int]:
    """Remove top/bottom lines that repeat across >= 50% of pages in a single PDF."""
    if len(pages_text) < 4:
        return pages_text, 0

    edge_counter: Counter = Counter()
    split_pages: List[List[str]] = []

    for text in pages_text:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        split_pages.append(lines)
        if not lines:
            continue
        edge_lines = {
            _normalize_edge_line(ln)
            for ln in (lines[:2] + lines[-2:])
            if _normalize_edge_line(ln)
        }
        edge_counter.update(edge_lines)

    min_freq = max(3, int(len(pages_text) * 0.35))
    boilerplate: Set[str] = {
        norm for norm, count in edge_counter.items() if count >= min_freq
    }
    if not boilerplate:
        return pages_text, 0

    cleaned_pages: List[str] = []
    removed_count = 0

    for lines in split_pages:
        if not lines:
            cleaned_pages.append("")
            continue
        keep = []
        n = len(lines)
        for idx, ln in enumerate(lines):
            in_edge = idx < 2 or idx >= n - 2
            if in_edge and _normalize_edge_line(ln) in boilerplate:
                removed_count += 1
                continue
            keep.append(ln)
        cleaned_pages.append("\n".join(keep))

    return cleaned_pages, removed_count


def format_extracted_table(raw_rows: List[List[Optional[str]]]) -> Optional[str]:
    """Convert cleaned table rows into a Markdown table, rejecting forms/marginalia/TOC tables."""
    if not raw_rows or len(raw_rows) < 2:
        return None

    cleaned_rows: List[List[str]] = []
    total_cells = 0
    non_empty_cells = 0

    for row in raw_rows:
        norm_row: List[str] = []
        prev_val = None
        for cell in row:
            val = re.sub(r"\s+", " ", (cell or "")).strip()
            val = normalize_unicode(val)
            if val and val == prev_val:
                norm_row.append("")
            else:
                norm_row.append(val)
            if val:
                prev_val = val
        if any(norm_row):
            cleaned_rows.append(norm_row)
            total_cells += len(norm_row)
            non_empty_cells += sum(1 for c in norm_row if c)

    if len(cleaned_rows) < 2 or total_cells == 0:
        return None

    if (non_empty_cells / total_cells) < 0.40:
        return None

    num_cols = max(len(r) for r in cleaned_rows)
    active_cols = [
        c for c in range(num_cols)
        if any(c < len(r) and r[c] for r in cleaned_rows)
    ]
    if len(active_cols) < 2:
        return None

    cleaned_rows = [[r[c] if c < len(r) else "" for c in active_cols] for r in cleaned_rows]

    flat_text = " ".join(" ".join(r) for r in cleaned_rows).lower()
    if "gazette of india extraordinary" in flat_text:
        return None
    if len(active_cols) == 2:
        col1_joined = " ".join(r[1] for r in cleaned_rows)
        if re.search(r"\b\d+\.\s+[A-Z].*\([a-z]\)", col1_joined):
            return None

    toc_rows = sum(
        1 for r in cleaned_rows
        if len(r) == 2 and re.match(r"^\d+\.?$", r[0]) and re.search(r"\s+\d+\s*$", r[-1])
    )
    if len(active_cols) == 2 and toc_rows >= len(cleaned_rows) * 0.6:
        return None

    index_pattern = re.compile(r"^(\d+\.?|\([a-zA-Z0-9]+\))$")
    has_numbered_rows = sum(1 for r in cleaned_rows[1:] if index_pattern.match(r[0])) >= 2

    if has_numbered_rows:
        merged_rows: List[List[str]] = [cleaned_rows[0]]
        for row in cleaned_rows[1:]:
            is_continuation = (
                row[0] == ""
                and len(merged_rows) >= 2
                and not re.match(r"^\(\d+\)$", merged_rows[-1][0])
            )
            if is_continuation:
                for c in range(len(row)):
                    if row[c]:
                        merged_rows[-1][c] = f"{merged_rows[-1][c]} {row[c]}".strip()
            else:
                merged_rows.append(row)
        cleaned_rows = merged_rows

    header = "| " + " | ".join(cleaned_rows[0]) + " |"
    sep = "| " + " | ".join(["---"] * len(active_cols)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in cleaned_rows[1:]]
    return "\n".join([header, sep] + body)


def _extract_table_rows_from_spans(
    table: pymupdf.table.Table,
    horiz_spans: List[Tuple[float, float, float, float, str]],
) -> List[List[Optional[str]]]:
    """Read each cell bbox strictly from watermark-free horizontal spans."""
    rows_out: List[List[Optional[str]]] = []
    for row in table.rows:
        row_cells: List[Optional[str]] = []
        for cell_bbox in row.cells:
            if cell_bbox is None:
                row_cells.append(None)
                continue
            cx0, cy0, cx1, cy1 = cell_bbox
            cell_spans = [
                sp for sp in horiz_spans
                if (cx0 - 1 <= (sp[0] + sp[2]) / 2 <= cx1 + 1)
                and (cy0 - 1 <= (sp[1] + sp[3]) / 2 <= cy1 + 1)
            ]
            row_cells.append(_spans_to_text(cell_spans, join_lines_with=" "))
        rows_out.append(row_cells)
    return rows_out


def extract_page_clean(page: pymupdf.Page) -> Tuple[str, List[str], int]:
    """
    Extract watermark-free text in reading order with clean Markdown tables.
    Returns (page_text, accepted_tables, dropped_watermark_spans).
    """
    horiz_spans, dropped_wtrmk = get_horizontal_spans(page)
    raw_tables = [
        t for t in page.find_tables().tables
        if t.cells and t.row_count >= 2 and t.col_count >= 2
    ]

    table_items = []
    table_bboxes = []
    accepted_tables = []

    for t in raw_tables:
        raw_rows = _extract_table_rows_from_spans(t, horiz_spans)
        md = format_extracted_table(raw_rows)
        if md is not None:
            x0, y0, x1, y1 = t.bbox
            table_items.append((y0, x0, md))
            table_bboxes.append((x0, y0, x1, y1))
            accepted_tables.append(md)

    if not table_items:
        # Preserve paragraph breaks from blocks while excluding watermark spans
        if dropped_wtrmk == 0:
            return page.get_text("text"), [], 0
        return _spans_to_text(horiz_spans, join_lines_with="\n"), [], dropped_wtrmk

    # Keep non-table text blocks using only watermark-free horizontal spans
    text_items = []
    for block in page.get_text("blocks"):
        if block[6] != 0:
            continue
        bx0, by0, bx1, by1 = block[:4]
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2

        inside_table = any(
            tx0 <= cx <= tx1 and ty0 <= cy <= ty1
            for (tx0, ty0, tx1, ty1) in table_bboxes
        )
        if inside_table:
            continue

        block_spans = [
            sp for sp in horiz_spans
            if (bx0 - 1 <= (sp[0] + sp[2]) / 2 <= bx1 + 1)
            and (by0 - 1 <= (sp[1] + sp[3]) / 2 <= by1 + 1)
        ]
        btext = _spans_to_text(block_spans, join_lines_with="\n")
        if btext.strip():
            text_items.append((by0, bx0, btext.strip()))

    combined = sorted(text_items + table_items, key=lambda item: (item[0], item[1]))
    return "\n\n".join(item[2] for item in combined), accepted_tables, dropped_wtrmk


def load_pdfs(
    data_dir: str = "data/sample_documents",
    min_page_chars: int = 120,
    audit: bool = False,
) -> List[Dict]:
    """Recursively load PDFs (case-insensitive) and return cleaned page records."""
    pdf_paths = sorted(
        p for p in Path(data_dir).rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"
    )
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found under {data_dir}")

    pages: List[Dict] = []
    skipped_pages: List[Tuple[str, int, str, str]] = []
    all_tables: List[Tuple[str, int, str]] = []

    header = (
        f"{'Document':<42} | {'Kept':<8} | {'Skip':<4} | {'TOC Ln':<6} | "
        f"{'Tables':<6} | {'Wtrmk':<5} | {'Hdr/Ftr':<7} | {'Chars':<9}"
    )
    print(header)
    print("-" * len(header))

    for pdf_path in pdf_paths:
        try:
            doc = pymupdf.open(pdf_path)
        except Exception as exc:
            print(f"[WARN] Failed to open {pdf_path.name}: {exc}")
            continue

        raw_pages_meta: List[Tuple[int, str, int, List[str]]] = []
        total_pages = len(doc)
        doc_watermarks = 0
        doc_toc_lines = 0

        with doc:
            for page_idx in range(total_pages):
                extracted_text, md_tables, wtrmk = extract_page_clean(doc[page_idx])
                doc_watermarks += wtrmk
                no_toc_text, toc_removed = strip_toc_lines(extracted_text)
                doc_toc_lines += toc_removed
                raw_pages_meta.append((page_idx + 1, no_toc_text, toc_removed, md_tables))

        stripped_texts, hdr_removed = strip_repeating_headers_footers(
            [m[1] for m in raw_pages_meta]
        )

        kept_pages = 0
        skip_count = 0
        table_count = 0
        doc_chars = 0

        for (page_num, _, toc_removed, md_tables), body_text in zip(raw_pages_meta, stripped_texts):
            cleaned = clean_pdf_text(body_text)

            if len(cleaned) < min_page_chars:
                skip_count += 1
                skipped_pages.append((pdf_path.name, page_num, "short", cleaned))
                continue

            # Drop leftover letterhead stubs when page was mostly TOC entries
            if toc_removed >= 3 and len(cleaned) < 400:
                skip_count += 1
                skipped_pages.append((pdf_path.name, page_num, "toc_stub", cleaned))
                continue

            table_count += len(md_tables)
            for tb in md_tables:
                all_tables.append((pdf_path.name, page_num, tb))

            pages.append({
                "doc_name": pdf_path.name,
                "doc_stem": pdf_path.stem,
                "source_path": str(pdf_path),
                "page": page_num,
                "char_count": len(cleaned),
                "has_table": len(md_tables) > 0,
                "text": cleaned,
            })
            kept_pages += 1
            doc_chars += len(cleaned)

        print(
            f"{pdf_path.name:<42} | {kept_pages:>3}/{total_pages:<4} | "
            f"{skip_count:<4} | {doc_toc_lines:<6} | {table_count:<6} | "
            f"{doc_watermarks:<5} | {hdr_removed:<7} | {doc_chars:<9,}"
        )

    print(f"\nTotal pages kept: {len(pages)}")

    if audit:
        print("\n=== AUDIT: SKIPPED PAGES ===")
        for d, p, reason, snippet in skipped_pages:
            print(f"  [{d} p.{p} | {reason}] {repr(snippet[:180])}")

        print(f"\n=== AUDIT: DLG TABLE CHECK (RBI Digital Lending p.23) ===")
        for d, p, tb in all_tables:
            if "Digital_Lending" in d and p == 23:
                print(tb)

        non_ascii = Counter(
            ch for rec in pages for ch in rec["text"] if ord(ch) >= 128
        )
        print("\n=== AUDIT: REMAINING NON-ASCII CHARS ===")
        print(f"  {dict(non_ascii)}")

    return pages


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest and audit PDF documents.")
    parser.add_argument("--audit", action="store_true", help="Print audit checks.")
    args = parser.parse_args()

    extracted = load_pdfs(audit=args.audit)
    if extracted and not args.audit:
        print("\n--- Sample Page Preview ---")
        sample = extracted[0]
        print(f"[{sample['doc_name']} | Page {sample['page']}]")
        print(repr(sample["text"][:400]))