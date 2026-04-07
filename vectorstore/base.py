"""
vectorstore/base.py
Abstract base class that defines the contract every vector store must fulfil.
Swap FAISS for Chroma (or Weaviate) by implementing this interface.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class SearchResult:
    """A single retrieved chunk with its similarity score."""
    chunk_id: str
    text: str
    score: float          # Higher is more similar
    metadata: dict


class BaseVectorStore(ABC):
    """
    Interface for all vector store backends.
    Concrete implementations: FAISSVectorStore, ChromaVectorStore.
    """

    @abstractmethod
    def add_documents(
        self,
        chunk_ids: list[str],
        texts: list[str],
        embeddings: np.ndarray,
        metadatas: list[dict],
    ) -> None:
        """Insert documents into the store. Embedding must already be computed."""

    @abstractmethod
    def similarity_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> list[SearchResult]:
        """Return the top_k most similar chunks for a query embedding."""

    @abstractmethod
    def delete_document(self, source_path: str) -> int:
        """Remove all chunks from a given source file. Returns count deleted."""

    @abstractmethod
    def save(self) -> None:
        """Persist the index to disk."""

    @abstractmethod
    def load(self) -> None:
        """Load the index from disk."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of stored vectors."""
