"""
vectorstore/chroma_store.py
ChromaDB-backed vector store.
ChromaDB handles metadata storage natively, which simplifies the implementation
compared to FAISS. Use this when you want persistent storage without managing
a sidecar file yourself.
"""

import numpy as np

from config.logging_config import get_logger
from config.settings import get_settings
from vectorstore.base import BaseVectorStore, SearchResult

logger = get_logger(__name__)
settings = get_settings()


class ChromaVectorStore(BaseVectorStore):
    """
    Wraps a ChromaDB collection.
    Embeddings are passed pre-computed so Chroma does not run its own model.
    """

    def __init__(
        self,
        persist_dir: str = None,
        collection_name: str = None,
    ):
        self.persist_dir = persist_dir or settings.CHROMA_PERSIST_DIR
        self.collection_name = collection_name or settings.CHROMA_COLLECTION_NAME
        self._client = None
        self._collection = None

    def _get_collection(self):
        """Lazy-initialise ChromaDB client and collection."""
        if self._collection is None:
            try:
                import chromadb
                from chromadb.config import Settings as ChromaSettings
            except ImportError:
                raise ImportError("Install chromadb: pip install chromadb")

            self._client = chromadb.PersistentClient(
                path=self.persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                f"ChromaDB collection '{self.collection_name}' ready. "
                f"Documents: {self._collection.count()}"
            )
        return self._collection

    def add_documents(
        self,
        chunk_ids: list[str],
        texts: list[str],
        embeddings: np.ndarray,
        metadatas: list[dict],
    ) -> None:
        collection = self._get_collection()

        # ChromaDB requires metadata values to be str/int/float/bool
        sanitised_meta = []
        for meta in metadatas:
            sanitised_meta.append({
                k: str(v) if not isinstance(v, (str, int, float, bool)) else v
                for k, v in meta.items()
            })

        collection.add(
            ids=chunk_ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=sanitised_meta,
        )
        logger.info(f"Added {len(chunk_ids)} chunks to Chroma. Total: {collection.count()}")

    def similarity_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> list[SearchResult]:
        collection = self._get_collection()

        if collection.count() == 0:
            logger.warning("Chroma collection is empty")
            return []

        actual_k = min(top_k, collection.count())
        results = collection.query(
            query_embeddings=[query_embedding.flatten().tolist()],
            n_results=actual_k,
            include=["documents", "metadatas", "distances"],
        )

        search_results: list[SearchResult] = []
        for chunk_id, text, meta, distance in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # Chroma returns cosine distance (0=identical, 2=opposite)
            # Convert to similarity: score = 1 - distance/2
            score = 1.0 - (distance / 2.0)
            if score < score_threshold:
                continue
            search_results.append(SearchResult(
                chunk_id=chunk_id,
                text=text,
                score=score,
                metadata=meta,
            ))

        return search_results

    def delete_document(self, source_path: str) -> int:
        collection = self._get_collection()
        # Query for all chunks from this source
        results = collection.get(where={"source_path": source_path})
        ids = results.get("ids", [])
        if ids:
            collection.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} chunks for {source_path}")
        return len(ids)

    def save(self) -> None:
        """ChromaDB with PersistentClient saves automatically. No-op here."""
        logger.debug("ChromaDB auto-persists — explicit save is a no-op")

    def load(self) -> None:
        """ChromaDB loads from persist_dir on client init. No-op here."""
        self._get_collection()

    def count(self) -> int:
        return self._get_collection().count()
