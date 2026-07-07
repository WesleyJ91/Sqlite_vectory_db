from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
DEFAULT_LOCAL_MODEL_PATH = Path("models/bge-small-en-v1.5")
DEFAULT_LOCAL_MODEL = str(DEFAULT_LOCAL_MODEL_PATH)


def vector_to_blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def blob_to_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


@dataclass(frozen=True)
class EmbeddingProvider:
    name: str
    dim: int

    def embed(self, text: str) -> np.ndarray:  # pragma: no cover - protocol-like base
        raise NotImplementedError


class HashingEmbeddingProvider(EmbeddingProvider):
    """Deterministic local test embedder.

    Production CLI commands use the bundled BGE sentence-transformers model.
    This hash embedder stays available for fast unit tests and low-level search
    experiments that should not load a neural model.
    """

    def __init__(self, dim: int = 384) -> None:
        super().__init__(name=f"hashing-{dim}", dim=dim)

    def embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for token in TOKEN_RE.findall(text.lower()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[bucket] += sign
        return normalize(vector)


class SentenceTransformersEmbeddingProvider(EmbeddingProvider):
    """Embedding provider backed by the local bundled sentence-transformers model."""

    def __init__(self, model_path: str | Path = DEFAULT_LOCAL_MODEL_PATH) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Local embedding model not found: {path}. "
                "Copy the BGE model directory to models/bge-small-en-v1.5 before ingest/search."
            )

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - exercised by CLI/users
            raise RuntimeError(
                "sentence-transformers is not installed. Install project dependencies with "
                "`uv pip install -e .[docs,test]` or `python -m pip install -e .[docs,test]`."
            ) from exc

        self.model_path = str(path)
        self._model = SentenceTransformer(self.model_path)
        get_dim = getattr(self._model, "get_embedding_dimension", None)
        if get_dim is None:
            get_dim = self._model.get_sentence_embedding_dimension
        dim = int(get_dim())
        super().__init__(name=f"sentence-transformers:{self.model_path}", dim=dim)

    def embed(self, text: str) -> np.ndarray:
        vector = self._model.encode(
            [text],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return normalize(np.asarray(vector, dtype=np.float32))


def build_embedding_provider(
    *,
    provider_name: str = "sentence-transformers",
    model: str | Path = DEFAULT_LOCAL_MODEL_PATH,
    dim: int = 384,
) -> EmbeddingProvider:
    if provider_name == "sentence-transformers":
        return SentenceTransformersEmbeddingProvider(model)
    if provider_name == "hashing":
        return HashingEmbeddingProvider(dim=dim)
    raise ValueError(f"Unsupported embedding provider: {provider_name}")
