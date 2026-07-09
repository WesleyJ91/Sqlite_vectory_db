from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import opsdoc_search.gui as gui
from opsdoc_search.cli import SearchMode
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


def test_gui_search_service_reuses_existing_keyword_search_without_pyqt(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "knowledge.db"
    build_test_db(db_path, dim=32)

    def fail_if_loaded():
        raise AssertionError("keyword search should not load an embedder")

    monkeypatch.setattr(gui, "build_embedding_provider", fail_if_loaded)

    payload = gui.run_search(db_path, "restore evidence", mode=SearchMode.keyword, limit=1)

    assert payload.query == "restore evidence"
    assert payload.mode == "keyword"
    assert payload.embedding_model is None
    assert payload.embedding_dim is None
    assert len(payload.results) == 1
    assert payload.results[0]["title"] == "Backup Procedure"


def test_gui_stats_service_returns_database_quality(tmp_path: Path):
    db_path = tmp_path / "knowledge.db"
    build_test_db(db_path, dim=32)

    stats = gui.collect_database_stats(db_path)

    assert stats["document_count"] == 1
    assert stats["chunk_count"] == 1
    assert stats["embedding_models"] == [
        {"embedding_model": "hashing-32", "embedding_dim": 32, "chunks": 1}
    ]


def test_gui_search_service_validates_vector_index_model(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "knowledge.db"
    build_test_db(db_path, dim=32)
    monkeypatch.setattr(gui, "build_embedding_provider", lambda: HashingEmbeddingProvider(dim=64))

    try:
        gui.run_search(db_path, "restore evidence", mode=SearchMode.vector, limit=1)
    except Exception as exc:  # noqa: BLE001 - Typer wraps validation errors for CLI compatibility
        message = str(exc)
    else:  # pragma: no cover - explicit assertion path
        raise AssertionError("expected embedding mismatch")

    assert "Embedding mismatch" in message
    assert "hashing-32" in message
    assert "hashing-64" in message


def test_gui_entrypoint_is_windows_gui_script() -> None:
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

    assert pyproject["project"]["gui-scripts"]["opsdoc-search"] == "opsdoc_search.gui:main"
    assert pyproject["project"]["scripts"]["opsdoc-search-cli"] == "opsdoc_search.cli:app"
    assert "opsdoc-search" not in pyproject["project"]["scripts"]


def test_gui_detects_project_root_from_venv_script_path(tmp_path: Path, monkeypatch):
    project_root = tmp_path / "portable-project"
    scripts_dir = project_root / ".venv-win" / "Scripts"
    scripts_dir.mkdir(parents=True)
    (project_root / "pyproject.toml").write_text("[project]\nname = 'portable-project'\n", encoding="utf-8")
    launcher = scripts_dir / "opsdoc-search.exe"
    launcher.touch()
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()

    monkeypatch.chdir(other_cwd)
    monkeypatch.setattr(sys, "argv", [str(launcher)])

    assert gui._detect_project_root() == project_root
