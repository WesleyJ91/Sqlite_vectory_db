from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_BATCH_SIZE = 16
DEFAULT_EPOCHS = 1


@dataclass(frozen=True)
class TrainingPair:
    query: str
    positive: str


def load_training_pairs(path: str | Path) -> list[TrainingPair]:
    """Load query/positive training pairs from JSON Lines.

    Each non-empty line must be a JSON object with non-empty string fields:
    {"query": "user search text", "positive": "relevant chunk/document text"}
    """
    path = Path(path)
    pairs: list[TrainingPair] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                row: Any = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}: line {line_number} is not valid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}: line {line_number} must be a JSON object with query and positive fields")

            query = row.get("query")
            positive = row.get("positive")
            if not isinstance(query, str) or not query.strip() or not isinstance(positive, str) or not positive.strip():
                raise ValueError(
                    f"{path}: line {line_number} must include non-empty string fields query and positive"
                )
            pairs.append(TrainingPair(query=query.strip(), positive=positive.strip()))

    if not pairs:
        raise ValueError(f"{path}: no training pairs found")
    return pairs


def fine_tune_sentence_transformer(
    *,
    base_model: str | Path,
    output_model: str | Path,
    pairs: list[TrainingPair],
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, object]:
    """Fine-tune a sentence-transformers model with query/positive pairs.

    This uses MultipleNegativesRankingLoss, a practical first-pass retrieval
    fine-tuning objective where other positives in the same batch act as
    in-batch negatives.
    """
    if not pairs:
        raise ValueError("at least one training pair is required")
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    base_model = Path(base_model)
    output_model = Path(output_model)
    if not base_model.exists():
        raise FileNotFoundError(f"Base embedding model not found: {base_model}")

    try:
        from sentence_transformers import InputExample, SentenceTransformer, losses
        from torch.utils.data import DataLoader
    except ImportError as exc:  # pragma: no cover - exercised by CLI/users
        raise RuntimeError(
            "Fine-tuning requires sentence-transformers and torch. Install project dependencies with "
            "`uv pip install -e .[docs,test]` or `python -m pip install -e .[docs,test]`."
        ) from exc

    model = SentenceTransformer(str(base_model))
    train_examples = [InputExample(texts=[pair.query, pair.positive]) for pair in pairs]
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)
    train_loss = losses.MultipleNegativesRankingLoss(model)

    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=epochs,
        warmup_steps=0,
        show_progress_bar=True,
    )
    output_model.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output_model))

    return {
        "base_model": str(base_model),
        "output_model": str(output_model),
        "training_pairs": len(pairs),
        "epochs": epochs,
        "batch_size": batch_size,
    }
