"""
api/dependencies.py
FastAPI dependency injection using @lru_cache for shared singletons.
These objects are expensive to construct (model loads, DB connections),
so we build them once and reuse across requests.
"""

from functools import lru_cache

from config.settings import get_settings
from embeddings.embedder import Embedder
from generation.generator import RAGGenerator
from generation.llm_client import BaseLLMClient, get_llm_client
from retrieval.retriever import Retriever
from vectorstore import get_vector_store
from vectorstore.base import BaseVectorStore

settings = get_settings()


@lru_cache(maxsize=1)
def get_shared_vector_store() -> BaseVectorStore:
    """Single vector store instance shared across all requests."""
    return get_vector_store()


@lru_cache(maxsize=1)
def get_shared_embedder() -> Embedder:
    """Single embedder instance — avoids reloading model weights."""
    return Embedder()


@lru_cache(maxsize=1)
def get_shared_llm() -> BaseLLMClient:
    return get_llm_client()


@lru_cache(maxsize=1)
def get_shared_retriever() -> Retriever:
    return Retriever(
        vector_store=get_shared_vector_store(),
        embedder=get_shared_embedder(),
    )


@lru_cache(maxsize=1)
def get_shared_generator() -> RAGGenerator:
    return RAGGenerator(
        retriever=get_shared_retriever(),
        llm=get_shared_llm(),
    )
