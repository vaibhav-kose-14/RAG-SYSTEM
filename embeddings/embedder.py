"""
embeddings/embedder.py
Generates dense vector embeddings using SentenceTransformers.

Design decisions:
- Model is loaded once and cached on the Embedder instance.
- Batching is configurable to balance memory and throughput.
- Normalisation is applied so cosine similarity == dot product,
  which is required for correct FAISS inner-product search.
"""

from typing import Optional

import numpy as np

from config.logging_config import get_logger
from config.settings import get_settings
from embeddings.model_registry import get_embedding_dim

logger = get_logger(__name__)
settings = get_settings()


class Embedder:
    """
    Wraps a SentenceTransformer model.

    Usage:
        embedder = Embedder()
        vecs = embedder.embed_texts(["hello world", "another sentence"])
        # vecs.shape == (2, 384) for all-MiniLM-L6-v2
    """

    def __init__(self, model_name: Optional[str] = None, batch_size: Optional[int] = None):
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.batch_size = batch_size or settings.EMBEDDING_BATCH_SIZE
        self.dimension = get_embedding_dim(self.model_name)
        self._model = None  # Lazy-loaded on first use

    def _load_model(self):
        """Load the SentenceTransformer model (idempotent)."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise ImportError("Install sentence-transformers: pip install sentence-transformers")

            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
            logger.info(f"Model loaded. Dimension: {self.dimension}")

    def embed_texts(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        """
        Embed a list of strings into L2-normalised float32 vectors.

        Args:
            texts: List of input strings (empty strings are filtered).
            normalize: If True, L2-normalise the output vectors.
                       Required for cosine similarity via dot product.

        Returns:
            np.ndarray of shape (len(texts), self.dimension), dtype float32.
        """
        self._load_model()

        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        # Filter and track empty strings
        non_empty = [(i, t) for i, t in enumerate(texts) if t.strip()]
        if len(non_empty) < len(texts):
            logger.warning(f"Filtered {len(texts) - len(non_empty)} empty texts before embedding")

        indices, clean_texts = zip(*non_empty) if non_empty else ([], [])

        logger.debug(f"Embedding {len(clean_texts)} texts in batches of {self.batch_size}")
        embeddings = self._model.encode(
            list(clean_texts),
            batch_size=self.batch_size,
            show_progress_bar=len(clean_texts) > 100,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        )

        # Re-insert zero vectors for filtered empty strings
        output = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for out_idx, orig_idx in enumerate(indices):
            output[orig_idx] = embeddings[out_idx]

        return output.astype(np.float32)

    def embed_query(self, query: str, normalize: bool = True) -> np.ndarray:
        """
        Embed a single query string.
        Returns shape (1, dimension) for compatibility with FAISS search.
        """
        return self.embed_texts([query], normalize=normalize)

    @property
    def model(self):
        """Access the underlying SentenceTransformer if needed."""
        self._load_model()
        return self._model


# Module-level singleton — shared across the app to avoid reloading weights
_default_embedder: Optional[Embedder] = None


def get_embedder() -> Embedder:
    """Return the module-level default embedder (lazy-initialised)."""
    global _default_embedder
    if _default_embedder is None:
        _default_embedder = Embedder()
    return _default_embedder
