"""
scripts/run_evaluation.py
Runs the evaluation framework against a set of built-in test cases
and writes a JSON report to data/processed/eval_report.json.

Usage:
    python scripts/run_evaluation.py
    python scripts/run_evaluation.py --output my_report.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.logging_config import setup_logging, get_logger
from config.settings import get_settings
from embeddings.embedder import Embedder
from evaluation.evaluator import RAGEvaluator, TestCase
from generation.generator import RAGGenerator
from generation.llm_client import get_llm_client
from retrieval.retriever import Retriever
from vectorstore import get_vector_store

settings = get_settings()
setup_logging(settings.LOG_LEVEL)
logger = get_logger("run_evaluation")

# ── Built-in test cases (based on sample documents) ───────────────────────────
TEST_CASES = [
    TestCase(
        question="What is Retrieval Augmented Generation?",
        ground_truth_answer=(
            "RAG combines a retrieval system with a generative language model. "
            "It retrieves relevant documents from an external knowledge base at "
            "query time and provides them as context to the LLM, reducing "
            "hallucinations and keeping knowledge up-to-date."
        ),
    ),
    TestCase(
        question="What are the main types of machine learning?",
        ground_truth_answer=(
            "The three main types of machine learning are supervised learning, "
            "unsupervised learning, and reinforcement learning."
        ),
    ),
    TestCase(
        question="What is FAISS and what index types does it support?",
        ground_truth_answer=(
            "FAISS is an open-source library by Meta AI for efficient similarity "
            "search. It supports IndexFlatL2, IndexFlatIP, IndexIVFFlat, "
            "IndexHNSWFlat, and IndexPQ."
        ),
    ),
    TestCase(
        question="How does cosine similarity work?",
        ground_truth_answer=(
            "Cosine similarity measures the cosine of the angle between two vectors. "
            "It ranges from -1 to 1, where 1 means identical direction. "
            "Formula: cos(θ) = (A · B) / (||A|| × ||B||)"
        ),
    ),
    TestCase(
        question="What is MLOps?",
        ground_truth_answer=(
            "MLOps is the practice of deploying, monitoring, and maintaining ML "
            "models in production, including experiment tracking, model versioning, "
            "CI/CD pipelines, and monitoring for data drift."
        ),
    ),
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run RAG evaluation")
    parser.add_argument("--output", type=str, default="data/processed/eval_report.json")
    return parser.parse_args()


def main():
    args = parse_args()

    logger.info(f"Running evaluation on {len(TEST_CASES)} test cases")

    store = get_vector_store()
    if store.count() == 0:
        logger.error(
            "Vector store is empty. Run 'python scripts/ingest_documents.py "
            "--dir data/sample' first."
        )
        sys.exit(1)

    embedder = Embedder()
    retriever = Retriever(vector_store=store, embedder=embedder)
    llm = get_llm_client()
    generator = RAGGenerator(retriever=retriever, llm=llm)

    evaluator = RAGEvaluator(generator=generator, embedder=embedder)
    report = evaluator.evaluate(TEST_CASES)

    summary = report.summary()
    logger.info("── Evaluation Summary ──────────────────────────────")
    for metric, value in summary.items():
        logger.info(f"  {metric:<30} {value}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_json(str(output_path))

    print("\n📊 Evaluation Results")
    print("─" * 40)
    for metric, value in summary.items():
        if isinstance(value, float):
            bar_len = int(value * 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            print(f"  {metric:<25} [{bar}] {value:.4f}")
        else:
            print(f"  {metric:<25} {value}")
    print(f"\nFull report saved to: {output_path}")


if __name__ == "__main__":
    main()
