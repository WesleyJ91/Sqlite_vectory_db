from __future__ import annotations

import json
from enum import Enum
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .db import connect, init_db
from .embed import build_embedding_provider
from .evaluate import evaluate_retrieval
from .finetune import DEFAULT_BATCH_SIZE, DEFAULT_EPOCHS, fine_tune_sentence_transformer, load_training_pairs
from .ingest import ingest_path
from .search import hybrid_search, keyword_search, vector_search

app = typer.Typer(help="Search requirements/procedure documents with plain sqlite3.")
console = Console()


class SearchMode(str, Enum):
    keyword = "keyword"
    vector = "vector"
    hybrid = "hybrid"


class OutputFormat(str, Enum):
    table = "table"
    json = "json"


@app.command()
def init(db_path: Path) -> None:
    """Create or update the SQLite schema."""
    with connect(db_path) as conn:
        init_db(conn)
    console.print(f"Initialized {db_path}")


@app.command()
def ingest(
    db_path: Path,
    path: Path,
) -> None:
    """Ingest .txt, .md, .pdf, and .docx files using the local BGE model."""
    embedder = build_embedding_provider()
    with connect(db_path) as conn:
        init_db(conn)
        ids = ingest_path(conn, path, embedder)
    console.print(f"Ingested {len(ids)} document(s) into {db_path} using {embedder.name}")


def _normalize_embedding_model_name(model_name: str | None) -> str | None:
    if model_name is None:
        return None
    return model_name.replace("\\", "/")


def _validate_embedding_index(conn, *, expected_model: str, expected_dim: int) -> None:
    rows = conn.execute(
        """
        SELECT embedding_model, embedding_dim, COUNT(*) AS count
        FROM chunks
        WHERE embedding IS NOT NULL
        GROUP BY embedding_model, embedding_dim
        ORDER BY count DESC
        """
    ).fetchall()
    normalized_expected_model = _normalize_embedding_model_name(expected_model)
    mismatches = [
        row
        for row in rows
        if _normalize_embedding_model_name(row["embedding_model"]) != normalized_expected_model
        or int(row["embedding_dim"] or 0) != expected_dim
    ]
    if mismatches:
        indexed = ", ".join(
            f"{row['embedding_model']} ({row['embedding_dim']} dim, {row['count']} chunks)" for row in rows
        )
        raise typer.BadParameter(
            f"Embedding mismatch: local search uses {expected_model} ({expected_dim} dim), "
            f"but the index contains {indexed}. Rebuild the database with `opsdoc-search-cli ingest` "
            "so indexed chunks use the bundled local model."
        )


def _result_to_dict(result, *, rank: int) -> dict[str, object]:
    return {
        "rank": rank,
        "chunk_id": result.chunk_id,
        "document_id": result.document_id,
        "title": result.title,
        "source_path": result.source_path,
        "heading": result.heading,
        "section_path": result.section_path,
        "page_number": result.page_number,
        "score": result.score,
        "keyword_score": result.keyword_score,
        "vector_score": result.vector_score,
        "embedding_model": result.embedding_model,
        "embedding_dim": result.embedding_dim,
        "text": result.text,
    }


def _database_stats(conn) -> dict[str, object]:
    file_types = {
        row["doc_type"] or "unknown": int(row["count"])
        for row in conn.execute(
            """
            SELECT doc_type, COUNT(*) AS count
            FROM documents
            GROUP BY doc_type
            ORDER BY count DESC, doc_type
            """
        )
    }
    embedding_models = [
        {
            "embedding_model": row["embedding_model"],
            "embedding_dim": row["embedding_dim"],
            "chunks": int(row["count"]),
        }
        for row in conn.execute(
            """
            SELECT embedding_model, embedding_dim, COUNT(*) AS count
            FROM chunks
            GROUP BY embedding_model, embedding_dim
            ORDER BY count DESC, embedding_model, embedding_dim
            """
        )
    ]
    one_row = conn.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM documents) AS document_count,
            (SELECT COUNT(*) FROM chunks) AS chunk_count,
            (SELECT COUNT(*) FROM chunks WHERE page_number IS NULL) AS chunks_missing_page_numbers,
            (SELECT COUNT(*) FROM chunks WHERE embedding IS NULL) AS chunks_missing_embeddings,
            (
                SELECT COUNT(*)
                FROM chunks
                JOIN documents ON documents.id = chunks.document_id
                WHERE documents.doc_type = 'pdf' AND chunks.page_number IS NULL
            ) AS pdf_chunks_missing_page_numbers
        """
    ).fetchone()
    return {
        "document_count": int(one_row["document_count"]),
        "chunk_count": int(one_row["chunk_count"]),
        "file_types": file_types,
        "embedding_models": embedding_models,
        "chunks_missing_page_numbers": int(one_row["chunks_missing_page_numbers"]),
        "pdf_chunks_missing_page_numbers": int(one_row["pdf_chunks_missing_page_numbers"]),
        "chunks_missing_embeddings": int(one_row["chunks_missing_embeddings"]),
    }


@app.command()
def stats(
    db_path: Path,
    output_format: OutputFormat = typer.Option(
        OutputFormat.table,
        "--format",
        help="Output format.",
    ),
) -> None:
    """Report document, chunk, file-type, and embedding quality statistics."""
    with connect(db_path) as conn:
        payload = _database_stats(conn)

    if output_format == OutputFormat.json:
        typer.echo(json.dumps(payload, indent=2))
        return

    table = Table(title=f"Database stats: {db_path}")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Documents", str(payload["document_count"]))
    table.add_row("Chunks", str(payload["chunk_count"]))
    table.add_row("Chunks missing page numbers", str(payload["chunks_missing_page_numbers"]))
    table.add_row("PDF chunks missing page numbers", str(payload["pdf_chunks_missing_page_numbers"]))
    table.add_row("Chunks missing embeddings", str(payload["chunks_missing_embeddings"]))
    console.print(table)

    file_table = Table(title="File types")
    file_table.add_column("Type")
    file_table.add_column("Documents", justify="right")
    for doc_type, count in payload["file_types"].items():
        file_table.add_row(doc_type, str(count))
    console.print(file_table)

    model_table = Table(title="Embedding models")
    model_table.add_column("Model")
    model_table.add_column("Dim", justify="right")
    model_table.add_column("Chunks", justify="right")
    for row in payload["embedding_models"]:
        model_table.add_row(
            str(row["embedding_model"]),
            str(row["embedding_dim"]),
            str(row["chunks"]),
        )
    console.print(model_table)


@app.command()
def finetune(
    training_jsonl: Path,
    output_model: Path,
    base_model: Path = typer.Option(
        Path("models/bge-small-en-v1.5"),
        "--base-model",
        help="Local sentence-transformers model directory to fine-tune.",
    ),
    epochs: int = typer.Option(DEFAULT_EPOCHS, min=1, help="Fine-tuning epochs."),
    batch_size: int = typer.Option(DEFAULT_BATCH_SIZE, min=1, help="Training batch size."),
    output_format: OutputFormat = typer.Option(
        OutputFormat.table,
        "--format",
        help="Output format.",
    ),
) -> None:
    """Fine-tune the local embedding model from query/positive JSONL pairs."""
    pairs = load_training_pairs(training_jsonl)
    summary = fine_tune_sentence_transformer(
        base_model=base_model,
        output_model=output_model,
        pairs=pairs,
        epochs=epochs,
        batch_size=batch_size,
    )

    if output_format == OutputFormat.json:
        typer.echo(json.dumps(summary, indent=2))
        return

    table = Table(title="Fine-tuning complete")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Base model", str(summary["base_model"]))
    table.add_row("Output model", str(summary["output_model"]))
    table.add_row("Training pairs", str(summary["training_pairs"]))
    table.add_row("Epochs", str(summary["epochs"]))
    table.add_row("Batch size", str(summary["batch_size"]))
    console.print(table)


@app.command()
def evaluate(
    db_path: Path,
    evaluation_jsonl: Path,
    model: Path = typer.Option(
        Path("models/bge-small-en-v1.5"),
        "--model",
        help="Local sentence-transformers model directory to evaluate against the corpus.",
    ),
    k_values: list[int] = typer.Option(
        [1, 5, 10],
        "--k",
        min=1,
        help="Top-k cutoff to report. Repeat for multiple cutoffs.",
    ),
    output_format: OutputFormat = typer.Option(
        OutputFormat.table,
        "--format",
        help="Output format.",
    ),
) -> None:
    """Evaluate top-k retrieval for a model without replacing the indexed model."""
    pairs = load_training_pairs(evaluation_jsonl)
    embedder = build_embedding_provider(model=model)
    with connect(db_path) as conn:
        summary = evaluate_retrieval(conn, pairs, embedder=embedder, k_values=k_values)

    if output_format == OutputFormat.json:
        typer.echo(json.dumps(summary, indent=2))
        return

    table = Table(title=f"Retrieval evaluation: {model}")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Model", str(summary["model"]))
    table.add_row("Embedding dim", str(summary["embedding_dim"]))
    table.add_row("Evaluation queries", str(summary["evaluated_queries"]))
    table.add_row("Corpus chunks", str(summary["chunk_count"]))
    for metric, value in summary["metrics"].items():
        table.add_row(metric, f"{float(value):.3f}")
    console.print(table)


@app.command()
def search(
    db_path: Path,
    query: str,
    mode: SearchMode = typer.Option(SearchMode.hybrid, help="Search mode."),
    limit: int = typer.Option(5, min=1, max=50),
    output_format: OutputFormat = typer.Option(
        OutputFormat.table,
        "--format",
        help="Output format.",
    ),
) -> None:
    """Search ingested chunks."""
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

    if output_format == OutputFormat.json:
        payload = {
            "query": query,
            "mode": mode.value,
            "embedding_model": embedder.name if embedder is not None else None,
            "embedding_dim": embedder.dim if embedder is not None else None,
            "limit": limit,
            "results": [_result_to_dict(result, rank=index) for index, result in enumerate(results, start=1)],
        }
        typer.echo(json.dumps(payload, indent=2))
        return

    table = Table(title=f"Results for: {query}")
    table.add_column("Rank", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Title")
    table.add_column("Source")
    table.add_column("Excerpt")

    for index, result in enumerate(results, start=1):
        excerpt = result.text.replace("\n", " ")
        if len(excerpt) > 180:
            excerpt = excerpt[:177] + "..."
        table.add_row(
            str(index),
            f"{result.score:.3f}",
            result.title or "",
            result.source_path,
            excerpt,
        )

    console.print(table)


if __name__ == "__main__":
    app()
