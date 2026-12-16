"""Giai doan 2: PDF -> pages.json + chunks.json (khong dung OCR)."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import pymupdf

# Duong dan tu dong duoc tinh theo vi tri file script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed"

# A numbered heading is much more reliable than trying to infer a heading from
# an arbitrary short sentence.  This fallback is used only when a PDF has no
# embedded table of contents/bookmarks.
HEADING_PATTERN = re.compile(
    r"^(?:(?P<kind>chapter|chương|phan|phần|section|mục)\s*)?"
    r"(?P<number>(?:\d+|[IVXLC]+)(?:\.\d+){0,5})[.)]?\s+(?P<title>.{2,150})$",
    re.IGNORECASE,
)


def _outline_title(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip(" -–—\t")[:180]


def extract_document_outline(pdf_path: Path) -> dict:
    """Extract a PDF outline without an LLM.

    Embedded PDF bookmarks are authoritative and preserve all chapters. If a
    file has none, return conservative numbered-heading candidates and mark
    them as heuristic so callers never present them as a guaranteed TOC.
    """
    with pymupdf.open(pdf_path) as document:
        if document.needs_pass:
            raise ValueError("PDF co mat khau. Hay mo khoa truoc khi xu ly.")
        page_count = len(document)
        entries = []
        for row in document.get_toc(simple=False):
            if len(row) < 3:
                continue
            try:
                level, page = int(row[0]), int(row[2])
            except (TypeError, ValueError):
                continue
            title = _outline_title(row[1])
            if title and 1 <= page <= page_count:
                entries.append({"level": max(level, 1), "title": title, "page": page})
        if entries:
            return {"method": "pdf_toc", "entries": entries}

        # Fallback: inspect uncollapsed text lines, not clean_text(), so a
        # heading remains separate from the paragraph that follows it.
        seen: set[tuple[str, int]] = set()
        for page_number, page in enumerate(document, start=1):
            for raw_line in page.get_text("text", sort=True).splitlines():
                line = _outline_title(raw_line)
                if len(line) < 4 or line.isdigit():
                    continue
                match = HEADING_PATTERN.match(line)
                if not match:
                    continue
                title = _outline_title(match.group("title"))
                number = (match.group("number") or "").strip()
                key = (f"{number} {title}".casefold(), page_number)
                if not title or key in seen:
                    continue
                seen.add(key)
                level = min(number.count(".") + 1, 6)
                entries.append({"level": level, "title": f"{number} {title}".strip(),
                                "page": page_number})
        return {"method": "heading_heuristic", "entries": entries}


def clean_text(raw: str) -> str:
    """Gom cac dong PDF va giu lai ranh gioi doan van (dong trong)."""
    raw = raw.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.split("\n")]

    paragraphs = []
    current_lines = []
    for line in lines:
        if line:
            current_lines.append(line)
        elif current_lines:
            paragraphs.append(" ".join(current_lines))
            current_lines = []

    if current_lines:
        paragraphs.append(" ".join(current_lines))

    return "\n\n".join(paragraphs)


def get_document_id(pdf_path: Path) -> str:
    """Hash theo noi dung file de phan biet cac phien ban PDF."""
    digest = hashlib.sha256()
    with pdf_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:12]


def extract_pages(pdf_path: Path) -> list[dict]:
    """Page number bat dau tu 1 (vi tri trang trong file PDF)."""
    pages = []
    with pymupdf.open(pdf_path) as document:
        if document.needs_pass:
            raise ValueError("PDF co mat khau. Hay mo khoa truoc khi xu ly.")

        for index, page in enumerate(document):
            raw_text = page.get_text("text", sort=True)
            pages.append({
                "page_number": index + 1,
                "text": clean_text(raw_text),
            })
    return pages


def split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Cua so truot theo TU; do dai duoc tinh xap xi theo ky tu.

    Dam bao khong cat ngang tu va luon di toi, ke ca khi co mot tu qua dai.
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start
        length = 0

        while end < len(words):
            added = len(words[end]) + (1 if end > start else 0)
            if end > start and length + added > chunk_size:
                break
            length += added
            end += 1
            if length >= chunk_size:
                break

        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break

        # Lay lai khoang 'overlap' ky tu, nhung phai tien toi it nhat 1 tu.
        next_start = end
        overlap_length = 0
        while next_start > start + 1 and overlap_length < overlap:
            next_start -= 1
            overlap_length += len(words[next_start]) + 1
        start = next_start

    return chunks


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Trich xuat PDF va chia chunk cho RAG")
    parser.add_argument("--pdf", type=Path, required=True, help="Duong dan toi PDF")
    parser.add_argument("--chunk-size", type=int, default=900, help="Do dai chunk (ky tu)")
    parser.add_argument("--overlap", type=int, default=150, help="Do lap giua cac chunk")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Thu muc JSON dau ra")
    args = parser.parse_args()

    if args.chunk_size <= 0 or not 0 <= args.overlap < args.chunk_size:
        parser.error("Can chunk-size > 0 va 0 <= overlap < chunk-size")

    pdf_path = args.pdf.expanduser().resolve()
    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        parser.error(f"Khong tim thay file PDF: {pdf_path}")

    doc_id = get_document_id(pdf_path)
    pages = extract_pages(pdf_path)
    chunks = []
    low_text_pages = []

    for page in pages:
        page_number = page["page_number"]
        text = page["text"]
        if len(text) < 30:
            low_text_pages.append(page_number)

        page_chunks = split_into_chunks(text, args.chunk_size, args.overlap)
        for index, chunk_text in enumerate(page_chunks):
            chunks.append({
                "id": f"{doc_id}_p{page_number:04d}_c{index:03d}",
                "document_id": doc_id,
                "source": pdf_path.name,
                "page_number": page_number,
                "chunk_index": index,
                "char_count": len(chunk_text),
                "text": chunk_text,
            })

    name = f"{pdf_path.stem}_{doc_id[:8]}"
    pages_path = args.output / f"{name}_pages.json"
    chunks_path = args.output / f"{name}_chunks_c{args.chunk_size}_o{args.overlap}.json"
    save_json(pages_path, {
        "document_id": doc_id,
        "source": pdf_path.name,
        "page_count": len(pages),
        "pages": pages,
    })
    save_json(chunks_path, {
        "document_id": doc_id,
        "source": pdf_path.name,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "total_chunks": len(chunks),
        "chunks": chunks,
    })

    print(f"PDF: {pdf_path.name}")
    print(f"So trang: {len(pages)}")
    print(f"Tong chunks: {len(chunks)}")
    print(f"Pages JSON: {pages_path}")
    print(f"Chunks JSON: {chunks_path}")
    if low_text_pages:
        print(f"Can xem lai trang it/noi dung van ban: {low_text_pages}")
        print("(Co the la trang anh, bang bieu, hoac PDF scan; chua OCR.)")
    if chunks:
        print("\n--- Vi du chunk dau tien ---")
        print(f"Trang: {chunks[0]['page_number']}")
        print(chunks[0]["text"][:400])
    else:
        print("KHONG CO CHUNK: hay kiem tra PDF co lop van ban hay khong.")


if __name__ == "__main__":
    main()
