"""
tests/unit/test_embeddings.py
Unit tests for the Embedder class.
Uses a tiny mock model to avoid loading real weights in CI.
"""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from embeddings.embedder import Embedder
from embeddings.model_registry import get_embedding_dim, MODEL_REGISTRY


class TestModelRegistry:

    def test_known_model_returns_correct_dim(self):
        assert get_embedding_dim("sentence-transformers/all-MiniLM-L6-v2") == 384
        assert get_embedding_dim("sentence-transformers/all-mpnet-base-v2") == 768

    def test_unknown_model_returns_default_with_warning(self):
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            dim = get_embedding_dim("unknown/model-xyz")
        assert dim == 768
        assert len(w) == 1
        assert "not in registry" in str(w[0].message)


class TestEmbedder:
    """Tests that mock the SentenceTransformer to avoid model downloads in CI."""

    @pytest.fixture
    def mock_embedder(self):
        """Embedder with a mocked SentenceTransformer model."""
        embedder = Embedder(model_name="sentence-transformers/all-MiniLM-L6-v2")

        mock_model = MagicMock()
        # Return deterministic fake embeddings
        def fake_encode(texts, **kwargs):
            n = len(texts)
            vecs = np.random.default_rng(42).random((n, 384)).astype(np.float32)
            # Normalise
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            return vecs / norms

        mock_model.encode.side_effect = fake_encode
        embedder._model = mock_model
        return embedder

    def test_embed_texts_returns_correct_shape(self, mock_embedder):
        texts = ["Hello world", "Another sentence", "Third one"]
        result = mock_embedder.embed_texts(texts)
        assert result.shape == (3, 384)

    def test_embed_texts_float32_dtype(self, mock_embedder):
        result = mock_embedder.embed_texts(["test"])
        assert result.dtype == np.float32

    def test_embed_query_returns_2d(self, mock_embedder):
        result = mock_embedder.embed_query("What is ML?")
        assert result.ndim == 2
        assert result.shape == (1, 384)

    def test_embed_empty_list_returns_empty_array(self, mock_embedder):
        result = mock_embedder.embed_texts([])
        assert result.shape == (0, 384)

    def test_normalised_vectors_unit_length(self, mock_embedder):
        result = mock_embedder.embed_texts(["test text"], normalize=True)
        norm = np.linalg.norm(result[0])
        assert abs(norm - 1.0) < 1e-5

    def test_filters_empty_strings(self, mock_embedder):
        texts = ["valid text", "", "  ", "another valid"]
        result = mock_embedder.embed_texts(texts)
        assert result.shape == (4, 384)
        # Empty string positions should be zero vectors
        assert np.allclose(result[1], 0.0)
        assert np.allclose(result[2], 0.0)
