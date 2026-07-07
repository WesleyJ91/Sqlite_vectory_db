from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

import opsdoc_search.cli as cli
from opsdoc_search.cli import app
from opsdoc_search.db import connect, init_db
from opsdoc_search.embed import HashingEmbeddingProvider
from opsdoc_search.ingest import ingest_text


def build_test_db(db_path: Path, *, dim: int = 32) -> None:
    embedder = HashingEmbeddingProvider(dim=dim)
    with connect(db_path) as conn:
        init_db(conn)
        ingest_text(
            conn,
            source_path="procedures/backup.md",
            title="Backup Procedure",
            text="Backups shall be tested monthly. Restore evidence must be recorded.",
            embedder=embedder,
            chunk_words=20,
            overlap_words=0,
        )


def test_search_can_emit_machine_readable_json(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "knowledge.db"
    build_test_db(db_path, dim=32)
    monkeypatch.setattr(cli, "build_embedding_provider", lambda: HashingEmbeddingProvider(dim=32))

    result = CliRunner().invoke(
        app,
        [
            "search",
            str(db_path),
            "restore evidence",
            "--mode",
            "hybrid",
            "--format",
            "json",
            "--limit",
            "1",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["query"] == "restore evidence"
    assert payload["mode"] == "hybrid"
    assert payload["embedding_model"] == "hashing-32"
    assert len(payload["results"]) == 1
    first = payload["results"][0]
    assert first["rank"] == 1
    assert first["title"] == "Backup Procedure"
    assert first["source_path"] == "procedures/backup.md"
    assert "Restore evidence" in first["text"] or "restore evidence" in first["text"].lower()
    assert isinstance(first["score"], float)
    assert isinstance(first["keyword_score"], float)
    assert isinstance(first["vector_score"], float)
    assert first["embedding_model"] == "hashing-32"
    assert first["embedding_dim"] == 32


def test_vector_search_fails_when_local_embedding_model_does_not_match_index(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "knowledge.db"
    build_test_db(db_path, dim=32)
    monkeypatch.setattr(cli, "build_embedding_provider", lambda: HashingEmbeddingProvider(dim=64))

    result = CliRunner().invoke(
        app,
        [
            "search",
            str(db_path),
            "restore evidence",
            "--mode",
            "vector",
            "--format",
            "json",
        ],
    )

    assert result.exit_code != 0
    assert "Embedding mismatch" in result.output
    assert "hashing-32" in result.output
    assert "hashing-64" in result.output
    assert "Rebuild the database" in result.output


def test_embedding_model_validation_treats_windows_and_posix_model_paths_as_same_index(tmp_path: Path):
    db_path = tmp_path / "knowledge.db"
    build_test_db(db_path, dim=384)
    with connect(db_path) as conn:
        conn.execute(
            "UPDATE chunks SET embedding_model = ?",
            ("sentence-transformers:models/bge-small-en-v1.5",),
        )
        conn.commit()

        cli._validate_embedding_index(
            conn,
            expected_model="sentence-transformers:models\\bge-small-en-v1.5",
            expected_dim=384,
        )


def test_keyword_search_does_not_load_embedding_model(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "knowledge.db"
    build_test_db(db_path, dim=32)

    def fail_if_loaded():
        raise AssertionError("keyword search should not load an embedder")

    monkeypatch.setattr(cli, "build_embedding_provider", fail_if_loaded)

    result = CliRunner().invoke(
        app,
        [
            "search",
            str(db_path),
            "restore evidence",
            "--mode",
            "keyword",
            "--format",
            "json",
            "--limit",
            "1",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["mode"] == "keyword"
    assert payload["embedding_model"] is None
    assert payload["embedding_dim"] is None
    assert payload["results"][0]["title"] == "Backup Procedure"


def test_stats_reports_database_quality_as_json(tmp_path: Path):
    db_path = tmp_path / "knowledge.db"
    build_test_db(db_path, dim=32)

    result = CliRunner().invoke(app, ["stats", str(db_path), "--format", "json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["document_count"] == 1
    assert payload["chunk_count"] == 1
    assert payload["file_types"] == {"unknown": 1}
    assert payload["embedding_models"] == [
        {"embedding_model": "hashing-32", "embedding_dim": 32, "chunks": 1}
    ]
    assert payload["chunks_missing_page_numbers"] == 1
    assert payload["pdf_chunks_missing_page_numbers"] == 0
    assert payload["chunks_missing_embeddings"] == 0


def test_stats_table_includes_key_sections(tmp_path: Path):
    db_path = tmp_path / "knowledge.db"
    build_test_db(db_path, dim=32)

    result = CliRunner().invoke(app, ["stats", str(db_path)])

    assert result.exit_code == 0, result.output
    assert "Database stats" in result.output
    assert "File types" in result.output
    assert "Embedding models" in result.output
    assert "Chunks missing embeddings" in result.output
