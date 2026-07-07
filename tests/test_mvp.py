from pathlib import Path

import numpy as np

from opsdoc_search.db import connect, init_db
from opsdoc_search.embed import HashingEmbeddingProvider, blob_to_vector, vector_to_blob
from opsdoc_search.ingest import ingest_text
from opsdoc_search.search import keyword_search, vector_search, hybrid_search


def test_vector_blob_roundtrip_preserves_float32_values():
    vector = np.array([0.25, -0.5, 1.0], dtype=np.float32)

    restored = blob_to_vector(vector_to_blob(vector))

    assert restored.dtype == np.float32
    assert np.allclose(restored, vector)


def test_init_db_creates_fts5_backed_searchable_store(tmp_path: Path):
    db_path = tmp_path / "knowledge.db"

    with connect(db_path) as conn:
        init_db(conn)
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'virtual table')"
            )
        }

    assert "documents" in tables
    assert "chunks" in tables
    assert "chunks_fts" in tables


def test_ingest_text_adds_document_chunks_embeddings_and_keyword_index(tmp_path: Path):
    db_path = tmp_path / "knowledge.db"
    embedder = HashingEmbeddingProvider(dim=32)

    with connect(db_path) as conn:
        init_db(conn)
        ingest_text(
            conn,
            source_path="procedures/backup.md",
            title="Backup Procedure",
            text="Backups shall be tested every month. Restore evidence must be recorded.",
            embedder=embedder,
            chunk_words=6,
            overlap_words=1,
        )

        doc_count = conn.execute("SELECT COUNT(*) AS count FROM documents").fetchone()["count"]
        chunk_rows = conn.execute("SELECT text, embedding FROM chunks ORDER BY chunk_index").fetchall()
        hits = keyword_search(conn, "restore evidence", limit=5)

    assert doc_count == 1
    assert len(chunk_rows) >= 2
    assert all(row["embedding"] for row in chunk_rows)
    assert hits
    assert "Restore evidence" in hits[0].text or "restore evidence" in hits[0].text.lower()


def test_vector_search_finds_semantically_matching_chunk_by_token_overlap(tmp_path: Path):
    db_path = tmp_path / "knowledge.db"
    embedder = HashingEmbeddingProvider(dim=64)

    with connect(db_path) as conn:
        init_db(conn)
        ingest_text(
            conn,
            source_path="requirements/backup.txt",
            title="Backup Requirement",
            text="The system shall test backup restore procedures monthly.",
            embedder=embedder,
        )
        ingest_text(
            conn,
            source_path="requirements/badges.txt",
            title="Badge Requirement",
            text="Visitors shall wear temporary identification badges in secure areas.",
            embedder=embedder,
        )

        results = vector_search(conn, "monthly backup restore test", embedder=embedder, limit=2)

    assert results[0].title == "Backup Requirement"
    assert results[0].score > results[1].score


def test_hybrid_search_combines_keyword_and_vector_results(tmp_path: Path):
    db_path = tmp_path / "knowledge.db"
    embedder = HashingEmbeddingProvider(dim=64)

    with connect(db_path) as conn:
        init_db(conn)
        ingest_text(
            conn,
            source_path="sop/emergency.txt",
            title="Emergency Shutdown SOP",
            text="Operators must initiate emergency shutdown when pressure exceeds the safe limit.",
            embedder=embedder,
        )
        ingest_text(
            conn,
            source_path="sop/cleaning.txt",
            title="Cleaning SOP",
            text="Operators must sanitize tools after routine cleaning activities.",
            embedder=embedder,
        )

        results = hybrid_search(conn, "emergency pressure shutdown", embedder=embedder, limit=2)

    assert results[0].title == "Emergency Shutdown SOP"
    assert results[0].keyword_score > 0
    assert results[0].vector_score > 0
