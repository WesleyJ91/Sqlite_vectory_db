from __future__ import annotations

import json
import sys
import types
from pathlib import Path

from typer.testing import CliRunner

from opsdoc_search.cli import app
from opsdoc_search.finetune import TrainingPair, load_training_pairs, fine_tune_sentence_transformer


class FakeSentenceTransformer:
    last_instance = None

    def __init__(self, model_name_or_path: str) -> None:
        self.model_name_or_path = model_name_or_path
        self.fit_calls = []
        self.saved_path = None
        FakeSentenceTransformer.last_instance = self

    def fit(self, *, train_objectives, epochs, warmup_steps, show_progress_bar):
        self.fit_calls.append(
            {
                "train_objectives": train_objectives,
                "epochs": epochs,
                "warmup_steps": warmup_steps,
                "show_progress_bar": show_progress_bar,
            }
        )

    def save(self, output_path: str) -> None:
        self.saved_path = output_path
        Path(output_path).mkdir(parents=True, exist_ok=True)
        Path(output_path, "config.json").write_text('{"fake": true}', encoding="utf-8")


class FakeInputExample:
    def __init__(self, *, texts: list[str]) -> None:
        self.texts = texts


class FakeMultipleNegativesRankingLoss:
    def __init__(self, model) -> None:
        self.model = model


class FakeDataLoader:
    def __init__(self, items, *, shuffle: bool, batch_size: int) -> None:
        self.items = list(items)
        self.shuffle = shuffle
        self.batch_size = batch_size

    def __len__(self) -> int:
        return len(self.items)


def install_fake_training_modules(monkeypatch):
    fake_sentence_transformers = types.ModuleType("sentence_transformers")
    fake_sentence_transformers.SentenceTransformer = FakeSentenceTransformer
    fake_sentence_transformers.InputExample = FakeInputExample

    fake_losses = types.ModuleType("sentence_transformers.losses")
    fake_losses.MultipleNegativesRankingLoss = FakeMultipleNegativesRankingLoss
    fake_sentence_transformers.losses = fake_losses

    fake_torch = types.ModuleType("torch")
    fake_torch_utils = types.ModuleType("torch.utils")
    fake_torch_utils_data = types.ModuleType("torch.utils.data")
    fake_torch_utils_data.DataLoader = FakeDataLoader
    fake_torch_utils.data = fake_torch_utils_data
    fake_torch.utils = fake_torch_utils

    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_sentence_transformers)
    monkeypatch.setitem(sys.modules, "sentence_transformers.losses", fake_losses)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.utils", fake_torch_utils)
    monkeypatch.setitem(sys.modules, "torch.utils.data", fake_torch_utils_data)


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_load_training_pairs_accepts_query_positive_jsonl(tmp_path: Path):
    path = tmp_path / "pairs.jsonl"
    write_jsonl(
        path,
        [
            {"query": "backup proof", "positive": "Restore evidence must be recorded."},
            {"query": "valve lineup", "positive": "Operators verify valve alignment."},
        ],
    )

    pairs = load_training_pairs(path)

    assert pairs == [
        TrainingPair(query="backup proof", positive="Restore evidence must be recorded."),
        TrainingPair(query="valve lineup", positive="Operators verify valve alignment."),
    ]


def test_load_training_pairs_rejects_rows_missing_required_text(tmp_path: Path):
    path = tmp_path / "bad.jsonl"
    write_jsonl(path, [{"query": "backup proof", "positive": ""}])

    try:
        load_training_pairs(path)
    except ValueError as exc:
        assert "line 1" in str(exc)
        assert "query" in str(exc)
        assert "positive" in str(exc)
    else:  # pragma: no cover - assertion helper
        raise AssertionError("expected ValueError")


def test_fine_tune_sentence_transformer_trains_and_saves_model(tmp_path: Path, monkeypatch):
    install_fake_training_modules(monkeypatch)
    base_model = tmp_path / "models" / "bge-small-en-v1.5"
    base_model.mkdir(parents=True)
    output_model = tmp_path / "models" / "bge-small-en-v1.5-finetuned"
    pairs = [
        TrainingPair(query="backup proof", positive="Restore evidence must be recorded."),
        TrainingPair(query="valve lineup", positive="Operators verify valve alignment."),
    ]

    summary = fine_tune_sentence_transformer(
        base_model=base_model,
        output_model=output_model,
        pairs=pairs,
        epochs=2,
        batch_size=8,
    )

    model = FakeSentenceTransformer.last_instance
    assert model.model_name_or_path == str(base_model)
    assert model.saved_path == str(output_model)
    assert model.fit_calls[0]["epochs"] == 2
    assert model.fit_calls[0]["show_progress_bar"] is True
    dataloader, loss = model.fit_calls[0]["train_objectives"][0]
    assert dataloader.batch_size == 8
    assert dataloader.shuffle is True
    assert [example.texts for example in dataloader.items] == [
        ["backup proof", "Restore evidence must be recorded."],
        ["valve lineup", "Operators verify valve alignment."],
    ]
    assert loss.model is model
    assert summary == {
        "base_model": str(base_model),
        "output_model": str(output_model),
        "training_pairs": 2,
        "epochs": 2,
        "batch_size": 8,
    }


def test_finetune_cli_emits_json_summary(tmp_path: Path, monkeypatch):
    install_fake_training_modules(monkeypatch)
    base_model = tmp_path / "models" / "bge-small-en-v1.5"
    base_model.mkdir(parents=True)
    output_model = tmp_path / "models" / "tuned"
    pairs_path = tmp_path / "pairs.jsonl"
    write_jsonl(pairs_path, [{"query": "backup proof", "positive": "Restore evidence must be recorded."}])

    result = CliRunner().invoke(
        app,
        [
            "finetune",
            str(pairs_path),
            str(output_model),
            "--base-model",
            str(base_model),
            "--epochs",
            "3",
            "--batch-size",
            "4",
            "--format",
            "json",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["base_model"] == str(base_model)
    assert payload["output_model"] == str(output_model)
    assert payload["training_pairs"] == 1
    assert payload["epochs"] == 3
    assert payload["batch_size"] == 4
    assert (output_model / "config.json").exists()
