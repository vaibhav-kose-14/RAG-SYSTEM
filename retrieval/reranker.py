"""
retrieval/reranker.py
Cross-encoder re-ranker: rescores (query, passage) pairs to improve precision.

Bi-encoder retrieval (FAISS) is fast but uses independent query and chunk
embeddings. A cross-encoder sees BOTH at once and scores their relevance
jointly — much more accurate, but ~100× slower, so it only runs on the
small candidate set (e.g. top 10) from the bi-encoder.
"""

from typing import Optional

from config.logging_config import get_logger
from vectorstore.base import SearchResult

logger = get_logger(__name__)

# Default cross-encoder; can override via constructor
DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    """
    Re-ranks a list of SearchResult objects using a cross-encoder model.

    Usage:
        reranker = CrossEncoderReranker()
        reranked = reranker.rerank(query, candidates, top_k=5)
    """

    def __init__(self, model_name: str = DEFAULT_CROSS_ENCODER):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError:
                raise ImportError("Install sentence-transformers: pip install sentence-transformers")
            logger.info(f"Loading cross-encoder: {self.model_name}")
            self._model = CrossEncoder(self.model_name)

    def rerank(
        self,
        query: str,
        candidates: list[SearchResult],
        top_k: Optional[int] = None,
    ) -> list[SearchResult]:
        """
        Score each (query, candidate_text) pair and return top_k results.

        Args:
            query: The original user query.
            candidates: SearchResults from bi-encoder retrieval.
            top_k: Number to return (default: all candidates).

        Returns:
            Re-ordered list of SearchResult with updated scores.
        """
        if not candidates:
            return []

        self._load_model()

        pairs = [[query, r.text] for r in candidates]
        scores = self._model.predict(pairs)

        # Attach new scores and sort descending
        for result, score in zip(candidates, scores):
            result.score = float(score)

        candidates.sort(key=lambda r: r.score, reverse=True)
        result_count = top_k or len(candidates)

        logger.debug(
            f"Reranked {len(candidates)} candidates → returning top {result_count}"
        )
        return candidates[:result_count]
