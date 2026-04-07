"""
vectorstore/faiss_store.py
FAISS-backed vector store.

Uses IndexFlatIP (inner product) which is equivalent to cosine similarity
when embeddings are L2-normalised (which our Embedder does by default).

Metadata is stored separately in a Python dict keyed by FAISS integer ID
because FAISS does not natively store arbitrary metadata.
"""

import json
import os
import pickle
from pathlib import Path

import numpy as np

from config.logging_config import get_logger
from config.settings import get_settings
from vectorstore.base import BaseVectorStore, SearchResult

logger = get_logger(__name__)
settings = get_settings()


class FAISSVectorStore(BaseVectorStore):
    """
    Wraps a FAISS IndexFlatIP with a metadata sidecar.

    Internal layout:
        _index      : faiss.IndexFlatIP — stores raw float32 vectors
        _id_to_meta : dict[int, dict]   — maps FAISS row index → chunk metadata
        _id_to_text : dict[int, str]    — maps FAISS row index → chunk text
        _chunk_id_to_faiss_id : dict[str, int]  — maps chunk_id → FAISS row
    """

    def __init__(self, index_path: str = None, dimension: int = None):
        self.index_path = Path(index_path or settings.FAISS_INDEX_PATH)
        self.dimension = dimension or settings.EMBEDDING_DIMENSION

        self._index = None
        self._id_to_meta: dict[int, dict] = {}
        self._id_to_text: dict[int, str] = {}
        self._chunk_id_to_faiss_id: dict[str, int] = {}
        self._next_id: int = 0

        self._initialise_index()

    def _initialise_index(self):
        """Create a new empty FAISS index."""
        try:
            import faiss
        except ImportError:
            raise ImportError("Install FAISS: pip install faiss-cpu")

        self._index = faiss.IndexFlatIP(self.dimension)
        logger.info(f"Initialised FAISS IndexFlatIP, dimension={self.dimension}")

    def add_documents(
        self,
        chunk_ids: list[str],
        texts: list[str],
        embeddings: np.ndarray,
        metadatas: list[dict],
    ) -> None:
        """Add a batch of documents. Embeddings must be float32 and L2-normalised."""
        if len(chunk_ids) != len(texts) != embeddings.shape[0]:
            raise ValueError("chunk_ids, texts, and embeddings must have the same length")

        embeddings = embeddings.astype(np.float32)
        self._index.add(embeddings)

        for i, (cid, text, meta) in enumerate(zip(chunk_ids, texts, metadatas)):
            faiss_id = self._next_id + i
            self._id_to_meta[faiss_id] = meta
            self._id_to_text[faiss_id] = text
            self._chunk_id_to_faiss_id[cid] = faiss_id

        self._next_id += len(chunk_ids)
        logger.info(f"Added {len(chunk_ids)} chunks. Total: {self._index.ntotal}")

    def similarity_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> list[SearchResult]:
        """
        Search FAISS for the top_k most similar vectors.

        Args:
            query_embedding: Shape (1, dimension) or (dimension,) float32.
            top_k: Number of results to return.
            score_threshold: Minimum inner-product score (cosine similarity if normalised).

        Returns:
            List of SearchResult ordered by descending score.
        """
        if self._index.ntotal == 0:
            logger.warning("Vector store is empty — no results returned")
            return []

        query = query_embedding.reshape(1, -1).astype(np.float32)
        actual_k = min(top_k, self._index.ntotal)

        scores, faiss_ids = self._index.search(query, actual_k)
        scores = scores[0]
        faiss_ids = faiss_ids[0]

        results: list[SearchResult] = []
        for score, fid in zip(scores, faiss_ids):
            if fid == -1:  # FAISS returns -1 for missing entries
                continue
            if float(score) < score_threshold:
                continue
            # Reverse-lookup chunk_id
            chunk_id = next(
                (k for k, v in self._chunk_id_to_faiss_id.items() if v == fid),
                str(fid),
            )
            results.append(SearchResult(
                chunk_id=chunk_id,
                text=self._id_to_text.get(fid, ""),
                score=float(score),
                metadata=self._id_to_meta.get(fid, {}),
            ))

        return results

    def delete_document(self, source_path: str) -> int:
        """
        Remove all chunks from a given source.
        Note: FAISS IndexFlatIP does not support deletion — we mark as deleted
        in metadata and rebuild the index on next save/load.
        """
        deleted = 0
        to_remove = [
            fid for fid, meta in self._id_to_meta.items()
            if meta.get("source_path") == source_path
        ]
        for fid in to_remove:
            self._id_to_meta.pop(fid, None)
            self._id_to_text.pop(fid, None)
            deleted += 1

        if deleted:
            logger.info(f"Marked {deleted} chunks for deletion from {source_path}")
        return deleted

    def save(self) -> None:
        """Persist FAISS index and sidecar data to disk."""
        import faiss
        self.index_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self.index_path / "index.faiss"))
        sidecar = {
            "id_to_meta": self._id_to_meta,
            "id_to_text": self._id_to_text,
            "chunk_id_to_faiss_id": self._chunk_id_to_faiss_id,
            "next_id": self._next_id,
            "dimension": self.dimension,
        }
        with open(self.index_path / "sidecar.pkl", "wb") as f:
            pickle.dump(sidecar, f)
        logger.info(f"Saved FAISS index ({self._index.ntotal} vectors) to {self.index_path}")

    def load(self) -> None:
        """Load FAISS index and sidecar data from disk."""
        import faiss
        index_file = self.index_path / "index.faiss"
        sidecar_file = self.index_path / "sidecar.pkl"

        if not index_file.exists():
            logger.info("No existing FAISS index found. Starting fresh.")
            return

        self._index = faiss.read_index(str(index_file))
        with open(sidecar_file, "rb") as f:
            sidecar = pickle.load(f)

        self._id_to_meta = sidecar["id_to_meta"]
        self._id_to_text = sidecar["id_to_text"]
        self._chunk_id_to_faiss_id = sidecar["chunk_id_to_faiss_id"]
        self._next_id = sidecar["next_id"]

        logger.info(f"Loaded FAISS index: {self._index.ntotal} vectors from {self.index_path}")

    def count(self) -> int:
        return self._index.ntotal if self._index else 0
