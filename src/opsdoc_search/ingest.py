from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

from .chunk import Chunk, chunk_text
from .embed import EmbeddingProvider, vector_to_blob
from .extract import SUPPORTED_SUFFIXES, ExtractedPage, extract_pages, extract_text


def checksum_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _upsert_document(
    conn: sqlite3.Connection,
    *,
    source_path: str,
    title: str,
    doc_type: str | None,
    version: str | None,
    checksum: str,
) -> int:
    existing = conn.execute(
        "SELECT id, checksum FROM documents WHERE source_path = ?", (source_path,)
    ).fetchone()
    if existing:
        document_id = int(existing["id"])
        conn.execute(
            """
            UPDATE documents
            SET title = ?, doc_type = ?, version = ?, checksum = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (title, doc_type, version, checksum, document_id),
        )
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
        return document_id

    cursor = conn.execute(
        """
        INSERT INTO documents(source_path, title, doc_type, version, checksum)
        VALUES (?, ?, ?, ?, ?)
        """,
        (source_path, title, doc_type, version, checksum),
    )
    return int(cursor.lastrowid)


def _insert_chunks(conn: sqlite3.Connection, *, document_id: int, chunks: list[Chunk], embedder: EmbeddingProvider) -> None:
    for chunk in chunks:
        embedding = embedder.embed(chunk.text)
        conn.execute(
            """
            INSERT INTO chunks(
                document_id, chunk_index, heading, section_path, page_number,
                text, embedding, embedding_model, embedding_dim, token_count
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                chunk.index,
                chunk.heading,
                chunk.section_path,
                chunk.page_number,
                chunk.text,
                vector_to_blob(embedding),
                embedder.name,
                embedder.dim,
                chunk.token_count,
            ),
        )


def ingest_text(
    conn: sqlite3.Connection,
    *,
    source_path: str,
    title: str | None,
    text: str,
    embedder: EmbeddingProvider,
    doc_type: str | None = None,
    version: str | None = None,
    chunk_words: int = 180,
    overlap_words: int = 30,
) -> int:
    checksum = checksum_text(text)
    title = title or Path(source_path).stem
    document_id = _upsert_document(
        conn,
        source_path=source_path,
        title=title,
        doc_type=doc_type,
        version=version,
        checksum=checksum,
    )

    chunks = chunk_text(
        text,
        chunk_words=chunk_words,
        overlap_words=overlap_words,
        heading=title,
        section_path=title,
    )
    _insert_chunks(conn, document_id=document_id, chunks=chunks, embedder=embedder)

    conn.commit()
    return document_id


def ingest_pages(
    conn: sqlite3.Connection,
    *,
    source_path: str,
    title: str | None,
    pages: list[ExtractedPage],
    embedder: EmbeddingProvider,
    doc_type: str | None = None,
    version: str | None = None,
    chunk_words: int = 180,
    overlap_words: int = 30,
) -> int:
    title = title or Path(source_path).stem
    full_text = "\n\n".join(page.text for page in pages)
    checksum = checksum_text(full_text)
    document_id = _upsert_document(
        conn,
        source_path=source_path,
        title=title,
        doc_type=doc_type,
        version=version,
        checksum=checksum,
    )

    chunks: list[Chunk] = []
    for page in pages:
        section_path = f"{title} > {page.section_path}" if page.section_path else title
        heading = page.heading or title
        chunks.extend(
            chunk_text(
                page.text,
                chunk_words=chunk_words,
                overlap_words=overlap_words,
                page_number=page.page_number,
                heading=heading,
                section_path=section_path,
                start_index=len(chunks),
            )
        )
    _insert_chunks(conn, document_id=document_id, chunks=chunks, embedder=embedder)

    conn.commit()
    return document_id


def read_text_file(path: Path) -> str:
    return extract_text(path)


def ingest_path(conn: sqlite3.Connection, path: Path, embedder: EmbeddingProvider) -> list[int]:
    paths = [path]
    if path.is_dir():
        paths = sorted(
            p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES and p.is_file()
        )

    ids = []
    for file_path in paths:
        if file_path.suffix.lower() == ".pdf":
            ids.append(
                ingest_pages(
                    conn,
                    source_path=str(file_path),
                    title=file_path.stem,
                    pages=extract_pages(file_path),
                    embedder=embedder,
                    doc_type=file_path.suffix.lower().lstrip("."),
                )
            )
        else:
            text = read_text_file(file_path)
            ids.append(
                ingest_text(
                    conn,
                    source_path=str(file_path),
                    title=file_path.stem,
                    text=text,
                    embedder=embedder,
                    doc_type=file_path.suffix.lower().lstrip("."),
                )
            )
    return ids
