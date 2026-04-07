"""
retrieval/retriever.py
Retrieves the most relevant document chunks for a query.

Flow:
  1. Embed the query using the same model used at ingestion time.
  2. Search the vector store for top_k candidates.
  3. Optionally re-rank candidates with a cross-encoder for higher precision.
  4. Return a ranked list of RetrievalResult objects.
"""

from dataclasses import dataclass, field
from typing import Optional

from config.logging_config import get_logger
from config.settings import get_settings
from embeddings.embedder import Embedder, get_embedder
from vectorstore.base import BaseVectorStore, SearchResult

logger = get_logger(__name__)
settings = get_settings()


@dataclass
class RetrievalResult:
    """Enriched result returned to the generation pipeline."""
    chunk_id: str
    text: str
    score: float
    source_path: str
    file_name: str
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_search_result(cls, sr: SearchResult) -> "RetrievalResult":
        return cls(
            chunk_id=sr.chunk_id,
            text=sr.text,
            score=sr.score,
            source_path=sr.metadata.get("source_path", ""),
            file_name=sr.metadata.get("file_name", ""),
            metadata=sr.metadata,
        )


class Retriever:
    """
    Retrieves relevant chunks using semantic search.

    Args:
        vector_store: Any BaseVectorStore implementation.
        embedder: Embedder instance — must use the same model as ingestion.
        top_k: Number of chunks to return.
        score_threshold: Minimum similarity score to accept a result.
        use_reranker: Whether to apply cross-encoder re-ranking.
    """

    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedder: Optional[Embedder] = None,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        use_reranker: bool = False,
    ):
        self.vector_store = vector_store
        self.embedder = embedder or get_embedder()
        self.top_k = top_k or settings.RETRIEVAL_TOP_K
        self.score_threshold = score_threshold if score_threshold is not None else settings.RETRIEVAL_SCORE_THRESHOLD
        self.use_reranker = use_reranker
        self._reranker = None

    def _get_reranker(self):
        """Lazy-load the cross-encoder reranker."""
        if self._reranker is None:
            from retrieval.reranker import CrossEncoderReranker
            self._reranker = CrossEncoderReranker()
        return self._reranker

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[RetrievalResult]:
        """
        Retrieve the most relevant chunks for a natural-language query.

        Args:
            query: The user's question or search query.
            top_k: Override the instance-level top_k for this call.

        Returns:
            List of RetrievalResult, ordered by descending relevance score.
        """
        k = top_k or self.top_k

        if not query.strip():
            logger.warning("Empty query string passed to retriever")
            return []

        # Step 1: Embed the query
        query_embedding = self.embedder.embed_query(query)
        logger.debug(f"Embedded query: '{query[:80]}...' → shape {query_embedding.shape}")

        # Step 2: Fetch candidates (fetch 2× for re-ranking head-room)
        fetch_k = k * 2 if self.use_reranker else k
        raw_results = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=fetch_k,
            score_threshold=self.score_threshold,
        )

        if not raw_results:
            logger.info(f"No results found for query: '{query[:80]}'")
            return []

        # Step 3: Optional re-ranking
        if self.use_reranker and raw_results:
            reranker = self._get_reranker()
            raw_results = reranker.rerank(query, raw_results, top_k=k)
        else:
            raw_results = raw_results[:k]

        results = [RetrievalResult.from_search_result(r) for r in raw_results]

        logger.info(
            f"Retrieved {len(results)} chunks for query '{query[:60]}' "
            f"(top score: {results[0].score:.3f})"
        )
        return results

    def retrieve_with_context(self, query: str) -> tuple[list[RetrievalResult], str]:
        """
        Retrieve chunks and format them into a single context string for the LLM.

        Returns:
            (results, context_string)
        """
        results = self.retrieve(query)
        context_parts = []
        for i, r in enumerate(results, start=1):
            header = f"[Source {i}: {r.file_name or r.source_path}]"
            context_parts.append(f"{header}\n{r.text}")

        context = "\n\n---\n\n".join(context_parts)
        return results, context
