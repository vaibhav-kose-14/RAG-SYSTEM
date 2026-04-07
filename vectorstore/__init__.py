"""
vectorstore/__init__.py
Factory that returns the configured vector store backend.
"""

from config.settings import get_settings
from vectorstore.base import BaseVectorStore, SearchResult

settings = get_settings()


def get_vector_store() -> BaseVectorStore:
    """Instantiate and return the vector store specified in settings."""
    if settings.VECTOR_STORE_TYPE == "faiss":
        from vectorstore.faiss_store import FAISSVectorStore
        store = FAISSVectorStore()
        store.load()
        return store
    elif settings.VECTOR_STORE_TYPE == "chroma":
        from vectorstore.chroma_store import ChromaVectorStore
        store = ChromaVectorStore()
        store.load()
        return store
    else:
        raise ValueError(f"Unknown VECTOR_STORE_TYPE: {settings.VECTOR_STORE_TYPE!r}")


__all__ = ["BaseVectorStore", "SearchResult", "get_vector_store"]
