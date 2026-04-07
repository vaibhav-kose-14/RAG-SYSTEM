"""
evaluation/metrics.py
Custom evaluation metrics for the RAG pipeline.

Three core dimensions:
  1. Retrieval Precision — did we fetch the right chunks?
  2. Answer Relevance   — does the answer address the question?
  3. Context Recall     — does the context contain the ground-truth answer?

All metrics return a float in [0.0, 1.0].
"""

import re
from typing import Optional

import numpy as np

from config.logging_config import get_logger

logger = get_logger(__name__)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors."""
    a = a.flatten()
    b = b.flatten()
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def retrieval_precision_at_k(
    retrieved_chunk_ids: list[str],
    relevant_chunk_ids: set[str],
    k: Optional[int] = None,
) -> float:
    """
    Precision@K: fraction of the top-k retrieved chunks that are relevant.

    Args:
        retrieved_chunk_ids: IDs of chunks returned by the retriever, ranked.
        relevant_chunk_ids: Ground-truth set of relevant chunk IDs.
        k: Cutoff. Defaults to len(retrieved_chunk_ids).

    Returns:
        float in [0, 1].
    """
    if not retrieved_chunk_ids or not relevant_chunk_ids:
        return 0.0
    cutoff = k or len(retrieved_chunk_ids)
    top_k = retrieved_chunk_ids[:cutoff]
    hits = sum(1 for cid in top_k if cid in relevant_chunk_ids)
    return hits / cutoff


def answer_relevance_score(
    question: str,
    answer: str,
    embedder,
) -> float:
    """
    Measures how well the answer addresses the question using embedding similarity.
    A perfect answer should be semantically close to the question it answers.

    Note: This is a proxy metric. For production, prefer LLM-as-judge scoring.
    """
    if not question.strip() or not answer.strip():
        return 0.0
    q_emb = embedder.embed_query(question)
    a_emb = embedder.embed_query(answer)
    return cosine_similarity(q_emb, a_emb)


def context_recall_score(
    ground_truth_answer: str,
    retrieved_context: str,
    embedder,
) -> float:
    """
    Measures whether the ground-truth answer is entailed by the retrieved context.
    Uses embedding similarity as a proxy for semantic coverage.
    """
    if not ground_truth_answer.strip() or not retrieved_context.strip():
        return 0.0
    gt_emb = embedder.embed_query(ground_truth_answer)
    ctx_emb = embedder.embed_query(retrieved_context[:2000])  # Truncate long contexts
    return cosine_similarity(gt_emb, ctx_emb)


def faithfulness_score(answer: str, context: str, embedder) -> float:
    """
    Simple faithfulness proxy: how similar is the answer to the context?
    High similarity → answer grounded in context (not hallucinated).
    """
    if not answer.strip() or not context.strip():
        return 0.0
    a_emb = embedder.embed_query(answer[:500])
    c_emb = embedder.embed_query(context[:2000])
    return cosine_similarity(a_emb, c_emb)
