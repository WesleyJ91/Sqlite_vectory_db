from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from opsdoc_search.embed import DEFAULT_LOCAL_MODEL, SentenceTransformersEmbeddingProvider, build_embedding_provider


class FakeSentenceTransformer:
    def __init__(self, model_name_or_path: str) -> None:
        self.model_name_or_path = model_name_or_path

    def get_sentence_embedding_dimension(self) -> int:
        return 3

    def encode(self, texts, *, normalize_embeddings, convert_to_numpy, show_progress_bar):
        assert texts == ["hello world"]
        assert normalize_embeddings is True
        assert convert_to_numpy is True
        assert show_progress_bar is False
        return np.array([[3.0, 4.0, 0.0]], dtype=np.float32)


def install_fake_sentence_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)


def test_sentence_transformers_provider_loads_local_model_and_returns_normalized_vectors(monkeypatch, tmp_path):
    install_fake_sentence_transformers(monkeypatch)
    model_dir = tmp_path / "models" / "bge-small-en-v1.5"
    model_dir.mkdir(parents=True)

    provider = SentenceTransformersEmbeddingProvider(model_dir)

    assert provider.name == f"sentence-transformers:{model_dir}"
    assert provider.dim == 3
    assert provider._model.model_name_or_path == str(model_dir)
    np.testing.assert_allclose(provider.embed("hello world"), np.array([0.6, 0.8, 0.0], dtype=np.float32))


def test_build_embedding_provider_defaults_to_bundled_local_bge(monkeypatch, tmp_path):
    install_fake_sentence_transformers(monkeypatch)
    model_dir = tmp_path / DEFAULT_LOCAL_MODEL
    model_dir.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    provider = build_embedding_provider()

    assert isinstance(provider, SentenceTransformersEmbeddingProvider)
    assert provider.name == f"sentence-transformers:{DEFAULT_LOCAL_MODEL}"
    assert provider.dim == 3


def test_local_model_must_exist(tmp_path):
    missing_model = tmp_path / "models" / "bge-small-en-v1.5"

    with pytest.raises(FileNotFoundError, match="Local embedding model not found"):
        SentenceTransformersEmbeddingProvider(missing_model)
