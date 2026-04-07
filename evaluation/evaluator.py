"""
evaluation/evaluator.py
Batch evaluator: runs a list of question/answer pairs through all metrics
and produces a structured EvaluationReport.

Usage:
    evaluator = RAGEvaluator(generator, embedder)
    report = evaluator.evaluate(test_cases)
    print(report.summary())
"""

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from config.logging_config import get_logger
from evaluation.metrics import (
    answer_relevance_score,
    context_recall_score,
    faithfulness_score,
    retrieval_precision_at_k,
)

logger = get_logger(__name__)


@dataclass
class TestCase:
    """A single evaluation example."""
    question: str
    ground_truth_answer: str
    relevant_chunk_ids: list[str] = field(default_factory=list)  # Optional for precision@k


@dataclass
class CaseResult:
    question: str
    ground_truth: str
    generated_answer: str
    retrieved_chunk_ids: list[str]
    retrieval_precision: float
    answer_relevance: float
    context_recall: float
    faithfulness: float
    total_latency_ms: float


@dataclass
class EvaluationReport:
    cases: list[CaseResult]
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def summary(self) -> dict:
        """Compute mean scores across all test cases."""
        if not self.cases:
            return {}
        keys = ["retrieval_precision", "answer_relevance", "context_recall", "faithfulness"]
        return {
            k: round(sum(getattr(c, k) for c in self.cases) / len(self.cases), 4)
            for k in keys
        } | {"n_cases": len(self.cases), "timestamp": self.timestamp}

    def to_json(self, path: Optional[str] = None) -> str:
        data = {
            "summary": self.summary(),
            "cases": [
                {
                    "question": c.question[:120],
                    "retrieval_precision": c.retrieval_precision,
                    "answer_relevance": c.answer_relevance,
                    "context_recall": c.context_recall,
                    "faithfulness": c.faithfulness,
                    "latency_ms": c.total_latency_ms,
                }
                for c in self.cases
            ],
        }
        serialised = json.dumps(data, indent=2)
        if path:
            Path(path).write_text(serialised)
            logger.info(f"Evaluation report written to {path}")
        return serialised


class RAGEvaluator:
    """
    Runs a test suite against the RAG pipeline and computes all metrics.

    Args:
        generator: RAGGenerator instance.
        embedder: Embedder used for similarity-based metrics.
    """

    def __init__(self, generator, embedder):
        self.generator = generator
        self.embedder = embedder

    def evaluate(self, test_cases: list[TestCase]) -> EvaluationReport:
        logger.info(f"Starting evaluation on {len(test_cases)} test cases")
        results: list[CaseResult] = []

        for i, tc in enumerate(test_cases):
            logger.info(f"Evaluating case {i+1}/{len(test_cases)}: '{tc.question[:60]}'")
            try:
                rag_answer = self.generator.answer(tc.question)
                retrieved_ids = [s.chunk_id for s in rag_answer.sources]
                context = rag_answer.context_used

                prec = retrieval_precision_at_k(retrieved_ids, set(tc.relevant_chunk_ids))
                relevance = answer_relevance_score(tc.question, rag_answer.answer, self.embedder)
                recall = context_recall_score(tc.ground_truth_answer, context, self.embedder)
                faith = faithfulness_score(rag_answer.answer, context, self.embedder)

                results.append(CaseResult(
                    question=tc.question,
                    ground_truth=tc.ground_truth_answer,
                    generated_answer=rag_answer.answer,
                    retrieved_chunk_ids=retrieved_ids,
                    retrieval_precision=prec,
                    answer_relevance=relevance,
                    context_recall=recall,
                    faithfulness=faith,
                    total_latency_ms=rag_answer.total_latency_ms,
                ))

            except Exception as exc:
                logger.error(f"Evaluation failed for case {i+1}: {exc}", exc_info=True)

        report = EvaluationReport(cases=results)
        logger.info(f"Evaluation complete. Summary: {report.summary()}")
        return report
