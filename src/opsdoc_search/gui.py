from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, cast

from .cli import SearchMode, _database_stats, _result_to_dict, _validate_embedding_index
from .db import connect, init_db
from .embed import DEFAULT_LOCAL_MODEL_PATH, build_embedding_provider
from .ingest import ingest_path
from .search import hybrid_search, keyword_search, vector_search


@dataclass(frozen=True)
class SearchPayload:
    query: str
    mode: str
    embedding_model: str | None
    embedding_dim: int | None
    limit: int
    results: list[dict[str, object]]


def _candidate_roots_from(path: Path) -> list[Path]:
    resolved = path.resolve()
    if resolved.is_file():
        resolved = resolved.parent
    return [resolved, *resolved.parents]


def _detect_project_root() -> Path:
    candidates: list[Path] = []
    if sys.argv and sys.argv[0]:
        candidates.extend(_candidate_roots_from(Path(sys.argv[0])))
    candidates.extend(_candidate_roots_from(Path.cwd()))
    candidates.extend(_candidate_roots_from(Path(__file__)))

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / DEFAULT_LOCAL_MODEL_PATH).exists() or (candidate / "pyproject.toml").exists():
            return candidate
    return Path.cwd()


def _ensure_project_cwd() -> Path:
    project_root = _detect_project_root()
    os.chdir(project_root)
    return project_root


def initialize_database(db_path: Path) -> str:
    with connect(db_path) as conn:
        init_db(conn)
    return f"Initialized {db_path}"


def ingest_documents(db_path: Path, documents_path: Path) -> str:
    embedder = build_embedding_provider()
    with connect(db_path) as conn:
        init_db(conn)
        ids = ingest_path(conn, documents_path, embedder)
    return f"Ingested {len(ids)} document(s) into {db_path} using {embedder.name}"


def collect_database_stats(db_path: Path) -> dict[str, object]:
    with connect(db_path) as conn:
        return _database_stats(conn)


def run_search(db_path: Path, query: str, *, mode: SearchMode = SearchMode.hybrid, limit: int = 5) -> SearchPayload:
    embedder = None
    with connect(db_path) as conn:
        if mode == SearchMode.keyword:
            results = keyword_search(conn, query, limit=limit)
        else:
            embedder = build_embedding_provider()
            _validate_embedding_index(conn, expected_model=embedder.name, expected_dim=embedder.dim)
            if mode == SearchMode.vector:
                results = vector_search(conn, query, embedder=embedder, limit=limit)
            else:
                results = hybrid_search(conn, query, embedder=embedder, limit=limit)

    return SearchPayload(
        query=query,
        mode=mode.value,
        embedding_model=embedder.name if embedder is not None else None,
        embedding_dim=embedder.dim if embedder is not None else None,
        limit=limit,
        results=[_result_to_dict(result, rank=index) for index, result in enumerate(results, start=1)],
    )


def _load_qt():
    try:
        from PyQt5 import QtCore, QtWidgets  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - depends on user environment
        raise RuntimeError(
            "PyQt5 is not installed. Install GUI dependencies with "
            "`uv pip install -e .[docs,test]` or `python -m pip install -e .[docs,test]`."
        ) from exc
    return QtCore, QtWidgets


class _WorkerSignals:  # pragma: no cover - constructed only when PyQt5 is installed
    def __init__(self, QtCore):
        class Signals(QtCore.QObject):
            finished = QtCore.pyqtSignal(object)
            failed = QtCore.pyqtSignal(str)

        self.type = Signals


class _Worker:  # pragma: no cover - exercised manually through the GUI
    def __init__(self, QtCore, fn: Callable[[], object]):
        signals_type = _WorkerSignals(QtCore).type

        class Worker(QtCore.QRunnable):
            def __init__(self) -> None:
                super().__init__()
                self.signals = signals_type()

            @QtCore.pyqtSlot()
            def run(self) -> None:
                try:
                    self.signals.finished.emit(fn())
                except Exception as exc:  # noqa: BLE001 - GUI must show user-facing failures
                    self.signals.failed.emit(str(exc))

        self.instance = Worker()


def create_main_window():  # pragma: no cover - requires a running Qt event loop
    QtCore, QtWidgets = _load_qt()
    _ensure_project_cwd()

    class MainWindow(QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("SQLite Procedure Search")
            self.resize(1100, 760)
            self.thread_pool = QtCore.QThreadPool.globalInstance()

            self.db_path = QtWidgets.QLineEdit("data/knowledge-bge.db")
            self.document_path = QtWidgets.QLineEdit("documents/raw")
            self.query = QtWidgets.QLineEdit()
            self.mode = QtWidgets.QComboBox()
            self.mode.addItems([mode.value for mode in SearchMode])
            self.mode.setCurrentText(SearchMode.hybrid.value)
            self.limit = QtWidgets.QSpinBox()
            self.limit.setRange(1, 50)
            self.limit.setValue(5)
            self.status = QtWidgets.QLabel("Ready")
            self.results = QtWidgets.QTableWidget(0, 6)
            self.results.setHorizontalHeaderLabels(["Rank", "Score", "Title", "Source", "Page", "Excerpt"])
            self.results.horizontalHeader().setStretchLastSection(True)
            self.details = QtWidgets.QPlainTextEdit()
            self.details.setReadOnly(True)

            init_button = QtWidgets.QPushButton("Init DB")
            ingest_button = QtWidgets.QPushButton("Ingest Documents")
            stats_button = QtWidgets.QPushButton("Stats")
            search_button = QtWidgets.QPushButton("Search")
            browse_db_button = QtWidgets.QPushButton("Browse DB...")
            browse_docs_button = QtWidgets.QPushButton("Browse Documents...")

            init_button.clicked.connect(self.init_db)
            ingest_button.clicked.connect(self.ingest_docs)
            stats_button.clicked.connect(self.show_stats)
            search_button.clicked.connect(self.search)
            self.query.returnPressed.connect(self.search)
            browse_db_button.clicked.connect(self.browse_db)
            browse_docs_button.clicked.connect(self.browse_docs)
            self.results.itemSelectionChanged.connect(self.show_selected_result)

            form = QtWidgets.QGridLayout()
            form.addWidget(QtWidgets.QLabel("Database"), 0, 0)
            form.addWidget(self.db_path, 0, 1)
            form.addWidget(browse_db_button, 0, 2)
            form.addWidget(QtWidgets.QLabel("Documents"), 1, 0)
            form.addWidget(self.document_path, 1, 1)
            form.addWidget(browse_docs_button, 1, 2)
            form.addWidget(init_button, 2, 0)
            form.addWidget(ingest_button, 2, 1)
            form.addWidget(stats_button, 2, 2)
            form.addWidget(QtWidgets.QLabel("Query"), 3, 0)
            form.addWidget(self.query, 3, 1)
            search_options = QtWidgets.QHBoxLayout()
            search_options.addWidget(QtWidgets.QLabel("Mode"))
            search_options.addWidget(self.mode)
            search_options.addWidget(QtWidgets.QLabel("Limit"))
            search_options.addWidget(self.limit)
            search_options.addWidget(search_button)
            form.addLayout(search_options, 3, 2)

            splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
            splitter.addWidget(self.results)
            splitter.addWidget(self.details)
            splitter.setSizes([430, 240])

            layout = QtWidgets.QVBoxLayout()
            layout.addLayout(form)
            layout.addWidget(self.status)
            layout.addWidget(splitter)
            container = QtWidgets.QWidget()
            container.setLayout(layout)
            self.setCentralWidget(container)

        def browse_db(self) -> None:
            filename, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Select SQLite database", self.db_path.text(), "SQLite DB (*.db);;All files (*)")
            if filename:
                self.db_path.setText(filename)

        def browse_docs(self) -> None:
            dirname = QtWidgets.QFileDialog.getExistingDirectory(self, "Select document directory", self.document_path.text())
            if dirname:
                self.document_path.setText(dirname)

        def run_background(self, label: str, fn: Callable[[], object], on_success: Callable[[object], None]) -> None:
            self.status.setText(label)
            worker = _Worker(QtCore, fn).instance
            worker.signals.finished.connect(on_success)
            worker.signals.failed.connect(self.show_error)
            self.thread_pool.start(worker)

        def init_db(self) -> None:
            db_path = Path(self.db_path.text())
            self.run_background("Initializing database...", lambda: initialize_database(db_path), self.show_message)

        def ingest_docs(self) -> None:
            db_path = Path(self.db_path.text())
            docs_path = Path(self.document_path.text())
            self.run_background("Ingesting documents and building embeddings...", lambda: ingest_documents(db_path, docs_path), self.show_message)

        def show_stats(self) -> None:
            db_path = Path(self.db_path.text())
            self.run_background("Loading database stats...", lambda: collect_database_stats(db_path), self.render_stats)

        def search(self) -> None:
            query = self.query.text().strip()
            if not query:
                self.show_error("Enter a search query.")
                return
            db_path = Path(self.db_path.text())
            mode = SearchMode(self.mode.currentText())
            limit = int(self.limit.value())
            self.run_background("Searching...", lambda: run_search(db_path, query, mode=mode, limit=limit), self.render_results)

        def show_message(self, message: object) -> None:
            self.status.setText(str(message))

        def show_error(self, message: str) -> None:
            self.status.setText(f"Error: {message}")
            QtWidgets.QMessageBox.critical(self, "SQLite Procedure Search", message)

        def render_stats(self, payload: object) -> None:
            stats = payload if isinstance(payload, dict) else {}
            lines = [
                f"Documents: {stats.get('document_count', 0)}",
                f"Chunks: {stats.get('chunk_count', 0)}",
                f"Chunks missing page numbers: {stats.get('chunks_missing_page_numbers', 0)}",
                f"PDF chunks missing page numbers: {stats.get('pdf_chunks_missing_page_numbers', 0)}",
                f"Chunks missing embeddings: {stats.get('chunks_missing_embeddings', 0)}",
                "",
                "File types:",
            ]
            for doc_type, count in dict(stats.get("file_types", {})).items():
                lines.append(f"  {doc_type}: {count}")
            lines.extend(["", "Embedding models:"])
            for row in list(stats.get("embedding_models", [])):
                lines.append(f"  {row['embedding_model']} ({row['embedding_dim']} dim): {row['chunks']} chunks")
            self.details.setPlainText("\n".join(lines))
            self.status.setText("Stats loaded")

        def render_results(self, payload: object) -> None:
            search_payload = cast(SearchPayload, payload)
            rows = search_payload.results
            self.results.setRowCount(len(rows))
            for row_index, row in enumerate(rows):
                excerpt = str(row["text"]).replace("\n", " ")
                if len(excerpt) > 240:
                    excerpt = excerpt[:237] + "..."
                values = [
                    str(row["rank"]),
                    f"{cast(float, row['score']):.3f}",
                    str(row["title"] or ""),
                    str(row["source_path"]),
                    "" if row["page_number"] is None else str(row["page_number"]),
                    excerpt,
                ]
                for col_index, value in enumerate(values):
                    item = QtWidgets.QTableWidgetItem(value)
                    item.setData(QtCore.Qt.UserRole, row)
                    self.results.setItem(row_index, col_index, item)
            self.results.resizeColumnsToContents()
            self.status.setText(f"Found {len(rows)} result(s) for {search_payload.query!r}")
            if rows:
                self.results.selectRow(0)
            else:
                self.details.clear()

        def show_selected_result(self) -> None:
            selected = self.results.selectedItems()
            if not selected:
                return
            row = selected[0].data(QtCore.Qt.UserRole)
            details = [
                f"Rank: {row['rank']}",
                f"Score: {float(row['score']):.3f}",
                f"Keyword score: {float(row['keyword_score']):.3f}",
                f"Vector score: {float(row['vector_score']):.3f}",
                f"Title: {row['title'] or ''}",
                f"Source: {row['source_path']}",
                f"Heading: {row['heading'] or ''}",
                f"Section: {row['section_path'] or ''}",
                f"Page: {row['page_number'] or ''}",
                f"Embedding: {row['embedding_model'] or 'none'} ({row['embedding_dim'] or 'n/a'} dim)",
                "",
                str(row["text"]),
            ]
            self.details.setPlainText("\n".join(details))

    return MainWindow()


def main() -> int:
    _ensure_project_cwd()
    _, QtWidgets = _load_qt()
    app = QtWidgets.QApplication(sys.argv)
    window = create_main_window()
    window.show()
    return app.exec_()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
