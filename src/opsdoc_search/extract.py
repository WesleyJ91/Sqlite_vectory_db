from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf", ".docx"}
SECTION_HEADING_RE = re.compile(r"^(§\s*\d+(?:\.\d+)*\s+.+|(?:SECTION|Section)\s+\d+(?:\.\d+)*\s+.+)$")


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int | None
    text: str
    heading: str | None = None
    section_path: str | None = None


def clean_extracted_text(text: str) -> str:
    """Normalize common text-PDF artifacts without changing document meaning."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Join words split across PDF line breaks or extraction spaces: sec-\ntion / sec- tion.
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    text = re.sub(r"(?<=\w)-\s+(?=\w)", "", text)
    # Preserve paragraph breaks, but collapse noisy intra-line whitespace.
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    blocks: list[str] = []
    current: list[str] = []
    for line in lines:
        if not line:
            if current:
                blocks.append(" ".join(current))
                current = []
            continue
        current.append(line)
    if current:
        blocks.append(" ".join(current))
    return "\n\n".join(blocks).strip()


def detect_heading(text: str) -> str | None:
    for raw_line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", raw_line.strip())
        if not line:
            continue
        if SECTION_HEADING_RE.match(line):
            return line
        cfr_match = re.search(r"(§\s*\d+(?:\.\d+)*\s+.+?)(?=\s{2,}|\s+[A-Z][a-z]+\s|$)", line)
        if cfr_match:
            return cfr_match.group(1).strip()
        section_match = re.search(r"((?:SECTION|Section)\s+\d+(?:\.\d+)*\s+.+?)(?=\s{2,}|\s+[A-Z][a-z]+\s|$)", line)
        if section_match:
            return section_match.group(1).strip()
    return None


def extract_pages(path: str | Path) -> list[ExtractedPage]:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix in {".txt", ".md", ".docx"}:
        text = extract_text(file_path)
        heading = detect_heading(text)
        return [ExtractedPage(page_number=None, text=text, heading=heading, section_path=heading)] if text else []
    if suffix == ".pdf":
        return extract_pdf_pages(file_path)
    raise ValueError(f"Unsupported document type: {file_path.suffix}")


def read_plain_text(path: Path) -> str:
    """Read .txt/.md files with common portable text encodings.

    Most procedure files should be UTF-8, but Windows-authored .txt files often
    arrive as UTF-8 with BOM, UTF-16, or cp1252. Try those explicitly so plain
    text ingestion works without manual conversion.
    """
    data = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "utf-16", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def extract_text(path: str | Path) -> str:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return read_plain_text(file_path)
    if suffix == ".pdf":
        return extract_pdf_text(file_path)
    if suffix == ".docx":
        return extract_docx_text(file_path)
    raise ValueError(f"Unsupported document type: {file_path.suffix}")


def extract_pdf_pages(path: Path) -> list[ExtractedPage]:
    try:
        import fitz
    except ImportError as exc:  # pragma: no cover - exercised by users without extra deps
        raise RuntimeError("PDF support requires pymupdf. Install with: pip install pymupdf") from exc

    pages: list[ExtractedPage] = []
    current_heading: str | None = None
    with fitz.open(path) as doc:
        for page_number, page in enumerate(doc, start=1):
            raw_text = page.get_text("text")
            heading = detect_heading(raw_text) or current_heading
            text = clean_extracted_text(raw_text)
            if not text:
                continue
            if heading:
                current_heading = heading
            pages.append(ExtractedPage(page_number=page_number, text=text, heading=heading, section_path=heading))
    return pages


def extract_pdf_text(path: Path) -> str:
    parts: list[str] = []
    for page in extract_pdf_pages(path):
        if page.text:
            parts.append(f"[Page {page.page_number}]\n{page.text}")
    return "\n\n".join(parts)


def extract_docx_text(path: Path) -> str:
    try:
        from docx import Document
    except ImportError as exc:  # pragma: no cover - exercised by users without extra deps
        raise RuntimeError("DOCX support requires python-docx. Install with: pip install python-docx") from exc

    document = Document(path)
    parts: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    return "\n\n".join(parts)
