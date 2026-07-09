from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

import opsdoc_search.cli as cli
from opsdoc_search.cli import app
from opsdoc_search.db import connect, init_db
from opsdoc_search.embed import EmbeddingProvider, HashingEmbeddingProvider, normalize
from opsdoc_search.evaluate import evaluate_retrieval
from opsdoc_search.finetune import TrainingPair
from opsdoc_search.ingest import ingest_text


class StaticEmbeddingProvider(EmbeddingProvider):
    def __init__(self) -> None:
        super().__init__(name="static-eval", dim=3)
        self.vectors = {
            "backup query": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "backup relevant chunk": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "valve query": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "valve relevant chunk": np.array([0.0, 0.8, 0.0], dtype=np.float32),
            "distractor chunk": np.array([0.0, 0.9, 0.0], dtype=np.float32),
        }

    def embed(self, text: str) -> np.ndarray:
        return normalize(self.vectors.get(text, np.array([0.0, 0.0, 1.0], dtype=np.float32)))


def build_eval_db(db_path: Path) -> None:
    with connect(db_path) as conn:
        init_db(conn)
        ingest_text(
            conn,
            source_path="docs/backup.txt",
            title="Backup",
            text="backup relevant chunk",
            embedder=HashingEmbeddingProvider(dim=3),
            chunk_words=20,
            overlap_words=0,
        )
        ingest_text(
            conn,
            source_path="docs/distractor.txt",
            title="Distractor",
            text="distractor chunk",
            embedder=HashingEmbeddingProvider(dim=3),
            chunk_words=20,
            overlap_words=0,
        )
        ingest_text(
            conn,
            source_path="docs/valve.txt",
            title="Valve",
            text="valve relevant chunk",
            embedder=HashingEmbeddingProvider(dim=3),
            chunk_words=20,
            overlap_words=0,
        )


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_evaluate_retrieval_reports_recall_and_mrr_at_k(tmp_path: Path):
    db_path = tmp_path / "knowledge.db"
    build_eval_db(db_path)
    pairs = [
        TrainingPair(query="backup query", positive="backup relevant chunk"),
        TrainingPair(query="valve query", positive="valve relevant chunk"),
    ]

    with connect(db_path) as conn:
        summary = evaluate_retrieval(conn, pairs, embedder=StaticEmbeddingProvider(), k_values=[1, 2])

    assert summary["model"] == "static-eval"
    assert summary["evaluated_queries"] == 2
    assert summary["chunk_count"] == 3
    assert summary["k_values"] == [1, 2]
    assert summary["metrics"] == {
        "recall@1": 0.5,
        "recall@2": 1.0,
        "mrr@1": 0.5,
        "mrr@2": 0.75,
    }
    assert [case["found_rank"] for case in summary["queries"]] == [1, 2]
    assert summary["queries"][0]["hits"][0]["title"] == "Backup"


def test_evaluate_cli_emits_json_without_replacing_indexed_model(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "knowledge.db"
    build_eval_db(db_path)
    pairs_path = tmp_path / "eval.jsonl"
    write_jsonl(
        pairs_path,
        [
            {"query": "backup query", "positive": "backup relevant chunk"},
            {"query": "valve query", "positive": "valve relevant chunk"},
        ],
    )

    def build_static_provider(*, model):
        assert model == tmp_path / "models" / "tuned"
        return StaticEmbeddingProvider()

    monkeypatch.setattr(cli, "build_embedding_provider", build_static_provider)

    result = CliRunner().invoke(
        app,
        [
            "evaluate",
            str(db_path),
            str(pairs_path),
            "--model",
            str(tmp_path / "models" / "tuned"),
            "--k",
            "1",
            "--k",
            "2",
            "--format",
            "json",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["model"] == "static-eval"
    assert payload["metrics"]["recall@1"] == 0.5
    assert payload["metrics"]["recall@2"] == 1.0
    assert payload["metrics"]["mrr@2"] == 0.75
    assert payload["queries"][1]["found_rank"] == 2
