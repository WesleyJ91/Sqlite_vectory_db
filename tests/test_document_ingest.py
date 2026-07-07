from pathlib import Path

import fitz
from docx import Document

from opsdoc_search.db import connect, init_db
from opsdoc_search.embed import HashingEmbeddingProvider
from opsdoc_search.extract import extract_pages, extract_text
from opsdoc_search.ingest import ingest_path
from opsdoc_search.search import keyword_search


def make_pdf(path: Path, text: str) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


def make_multipage_pdf(path: Path, pages: list[str]) -> None:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


def make_docx(path: Path, paragraphs: list[str]) -> None:
    doc = Document()
    for paragraph in paragraphs:
        doc.add_paragraph(paragraph)
    doc.save(path)


def test_extract_text_reads_text_based_pdf(tmp_path: Path):
    pdf_path = tmp_path / "procedure.pdf"
    make_pdf(pdf_path, "PDF procedure requires monthly calibration evidence.")

    extracted = extract_text(pdf_path)

    assert "monthly calibration evidence" in extracted


def test_extract_pages_reads_pdf_pages_with_cleaned_text(tmp_path: Path):
    pdf_path = tmp_path / "cfr.pdf"
    make_multipage_pdf(
        pdf_path,
        [
            "NMMSS Users Guide 2.1\n1-1\nDecember 2022\n§ 74.43 Internal controls, inventory, and records\nThe material control sys-\ntem must include records.",
            "§ 74.51 Nuclear material accounting\nThe accounting section references sec- tion details.",
        ],
    )

    pages = extract_pages(pdf_path)

    assert [page.page_number for page in pages] == [1, 2]
    assert pages[0].heading == "§ 74.43 Internal controls, inventory, and records"
    assert "system must include records" in pages[0].text
    assert "sec- tion" not in pages[1].text
    assert "section details" in pages[1].text


def test_extract_text_reads_docx_paragraphs(tmp_path: Path):
    docx_path = tmp_path / "requirement.docx"
    make_docx(docx_path, ["DOCX requirement", "Operators shall verify containment daily."])

    extracted = extract_text(docx_path)

    assert "DOCX requirement" in extracted
    assert "Operators shall verify containment daily." in extracted


def test_extract_text_reads_txt_files_with_common_windows_encodings(tmp_path: Path):
    txt_path = tmp_path / "procedure.txt"
    txt_path.write_bytes("SECTION 1 Startup\r\nOperators shall record valve position before startup.".encode("utf-16"))

    extracted = extract_text(txt_path)
    pages = extract_pages(txt_path)

    assert "Operators shall record valve position" in extracted
    assert len(pages) == 1
    assert pages[0].page_number is None
    assert pages[0].heading == "SECTION 1 Startup"
    assert "valve position" in pages[0].text


def test_ingest_path_indexes_txt_files_case_insensitively(tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    txt_path = docs / "startup.TXT"
    txt_path.write_text("SECTION 2 Startup\nValve alignment shall be independently verified.", encoding="utf-8")

    db_path = tmp_path / "knowledge.db"
    embedder = HashingEmbeddingProvider(dim=64)

    with connect(db_path) as conn:
        init_db(conn)
        ids = ingest_path(conn, docs, embedder)
        hits = keyword_search(conn, "valve alignment verified", limit=5)
        doc_type = conn.execute("SELECT doc_type FROM documents").fetchone()["doc_type"]

    assert len(ids) == 1
    assert doc_type == "txt"
    assert hits[0].title == "startup"
    assert hits[0].heading == "startup"


def test_ingest_path_indexes_pdf_and_docx_files(tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    make_pdf(docs / "calibration.pdf", "Pressure gauges shall be calibrated quarterly.")
    make_docx(docs / "containment.docx", ["Containment checks must be documented weekly."])

    db_path = tmp_path / "knowledge.db"
    embedder = HashingEmbeddingProvider(dim=64)

    with connect(db_path) as conn:
        init_db(conn)
        ids = ingest_path(conn, docs, embedder)
        pdf_hits = keyword_search(conn, "calibrated quarterly", limit=5)
        docx_hits = keyword_search(conn, "documented weekly", limit=5)

    assert len(ids) == 2
    assert pdf_hits[0].title == "calibration"
    assert docx_hits[0].title == "containment"


def test_ingest_pdf_preserves_page_numbers_and_cfr_section_paths(tmp_path: Path):
    pdf_path = tmp_path / "part74.pdf"
    make_multipage_pdf(
        pdf_path,
        [
            "§ 74.43 Internal controls, inventory, and records\nMaterial control records must be retained.",
            "§ 74.51 Nuclear material accounting\nAccounting reports must identify inventory changes.",
        ],
    )

    db_path = tmp_path / "knowledge.db"
    embedder = HashingEmbeddingProvider(dim=64)

    with connect(db_path) as conn:
        init_db(conn)
        ingest_path(conn, pdf_path, embedder)
        records_hits = keyword_search(conn, "material control records", limit=5)
        accounting_hits = keyword_search(conn, "accounting reports inventory", limit=5)

    assert records_hits[0].page_number == 1
    assert records_hits[0].heading == "§ 74.43 Internal controls, inventory, and records"
    assert records_hits[0].section_path == "part74 > § 74.43 Internal controls, inventory, and records"
    assert accounting_hits[0].page_number == 2
    assert accounting_hits[0].heading == "§ 74.51 Nuclear material accounting"
