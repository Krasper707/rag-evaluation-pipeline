# src/chunking.py
import json
from pathlib import Path
from typing import Dict, List
from src.ingestion import load_pdfs


def is_markdown_table(block: str) -> bool:
    """Return True if a standalone block is a Markdown table."""
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    return len(lines) >= 2 and lines[0].startswith("|") and "| --- |" in lines[1]


def contains_markdown_table(text: str) -> bool:
    """Return True if a chunk contains a Markdown table anywhere inside it."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return any(
        lines[i].startswith("|") and "| --- |" in lines[i + 1]
        for i in range(len(lines) - 1)
    )


def _split_recursive(text: str, max_chars: int, separators: List[str]) -> List[str]:
    """
    Split text into pieces <= max_chars using coarse-to-fine separators.
    Keeps Markdown tables intact up to 1800 chars so rows stay attached to headers.
    """
    if len(text) <= max_chars:
        return [text]

    if is_markdown_table(text) and len(text) <= 1800:
        return [text]

    if not separators:
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]

    sep = separators[0]
    parts = text.split(sep)

    if len(parts) == 1:
        return _split_recursive(text, max_chars, separators[1:])

    segments: List[str] = []
    for idx, part in enumerate(parts):
        piece = part if idx == len(parts) - 1 else part + sep
        if not piece.strip():
            continue
        if len(piece) <= max_chars or (is_markdown_table(piece) and len(piece) <= 1800):
            segments.append(piece)
        else:
            segments.extend(_split_recursive(piece, max_chars, separators[1:]))

    return segments


def chunk_text(
    text: str,
    chunk_size: int = 1100,
    chunk_overlap: int = 180,
    min_chunk_chars: int = 120,
) -> List[str]:
    """Merge recursive segments into overlapping chunks without breaking tables."""
    separators = ["\n\n", "\n", ". ", " "]
    segments = _split_recursive(text, chunk_size, separators)

    chunks: List[str] = []
    current_parts: List[str] = []
    current_len = 0

    for seg in segments:
        seg_len = len(seg)

        if current_parts and current_len + seg_len > chunk_size:
            chunk_str = "".join(current_parts).strip()

            if len(chunk_str) >= min_chunk_chars:
                chunks.append(chunk_str)

                # Build overlap from tail, skipping huge/table segments to avoid duplication
                overlap_parts: List[str] = []
                overlap_len = 0
                if not is_markdown_table(current_parts[-1]):
                    for prev in reversed(current_parts):
                        if is_markdown_table(prev) or overlap_len + len(prev) > chunk_overlap:
                            break
                        overlap_parts.insert(0, prev)
                        overlap_len += len(prev)

                current_parts = overlap_parts
                current_len = overlap_len
            elif chunks:
                # Tiny fragment already preceded by a chunk: merge backward instead of dropping
                chunks[-1] = f"{chunks[-1]}\n{chunk_str}".strip()
                current_parts = []
                current_len = 0
            # Else: tiny opener at start of page (e.g., heading before a table) -> keep it attached

        current_parts.append(seg)
        current_len += seg_len

    if current_parts:
        chunk_str = "".join(current_parts).strip()
        if len(chunk_str) >= min_chunk_chars:
            chunks.append(chunk_str)
        elif chunks and chunk_str:
            chunks[-1] = f"{chunks[-1]}\n\n{chunk_str}".strip()
        elif chunk_str:
            chunks.append(chunk_str)

    return chunks


def build_chunks(
    data_dir: str = "data/sample_documents",
    output_path: str = "data/processed_chunks.json",
    chunk_size: int = 1100,
    chunk_overlap: int = 180,
) -> List[Dict]:
    pages = load_pdfs(data_dir=data_dir)
    all_chunks: List[Dict] = []

    for page in pages:
        page_chunks = chunk_text(
            page["text"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for idx, text in enumerate(page_chunks):
            all_chunks.append({
                "chunk_id": f"{page['doc_stem']}__p{page['page']}__c{idx}",
                "doc_name": page["doc_name"],
                "doc_stem": page["doc_stem"],
                "page": page["page"],
                "chunk_index": idx,
                "has_table": contains_markdown_table(text),
                "char_count": len(text),
                "text": text,
            })

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(all_chunks)} chunks to {output_path}")
    return all_chunks


if __name__ == "__main__":
    chunks = build_chunks()
    if chunks:
        lengths = [c["char_count"] for c in chunks]
        table_chunks = [c for c in chunks if c["has_table"]]
        print(f"Min/Avg/Max chunk chars: {min(lengths)} / {sum(lengths)/len(lengths):.0f} / {max(lengths)}")
        print(f"Table chunks: {len(table_chunks)}")

        print("\n--- Sample Normal Chunk ---")
        sample_idx = min(5, len(chunks) - 1)
        print(f"[{chunks[sample_idx]['chunk_id']}]\n{chunks[sample_idx]['text'][:450]}")

        dpdp_sched = [c for c in chunks if "DPDP_Act" in c["doc_stem"] and c["page"] == 21]
        if dpdp_sched:
            print("\n--- Sample Table Chunk (DPDP Act p.21) ---")
            print(f"[{dpdp_sched[0]['chunk_id']}]\n{dpdp_sched[0]['text'][:600]}")