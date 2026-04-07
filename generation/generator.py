"""
generation/generator.py
The RAG generator: takes a query, retrieves context, calls the LLM, and
returns a structured answer object that includes provenance and token usage.
"""

from dataclasses import dataclass, field
from typing import Optional

from config.logging_config import get_logger
from config.settings import get_settings
from generation.llm_client import BaseLLMClient, LLMResponse, get_llm_client
from generation.prompt_templates import PromptTemplate, get_prompt
from retrieval.retriever import RetrievalResult, Retriever

logger = get_logger(__name__)
settings = get_settings()


@dataclass
class RAGAnswer:
    """Full answer object returned to the API layer."""
    question: str
    answer: str
    sources: list[RetrievalResult]
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    context_used: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def source_files(self) -> list[str]:
        """Unique list of source file names used to generate this answer."""
        return list(dict.fromkeys(r.file_name for r in self.sources if r.file_name))


class RAGGenerator:
    """
    Orchestrates retrieval + generation.

    Usage:
        generator = RAGGenerator(retriever=retriever, llm=llm_client)
        answer = generator.answer("What is RAG?")
    """

    def __init__(
        self,
        retriever: Retriever,
        llm: Optional[BaseLLMClient] = None,
        prompt_name: str = "default",
    ):
        self.retriever = retriever
        self.llm = llm or get_llm_client()
        self.prompt: PromptTemplate = get_prompt(prompt_name)

    def answer(self, question: str) -> RAGAnswer:
        """
        Full RAG pipeline: retrieve → build prompt → generate → return.

        Args:
            question: Natural-language question from the user.

        Returns:
            RAGAnswer with the generated text and full provenance.
        """
        import time

        if not question.strip():
            raise ValueError("Question cannot be empty")

        logger.info(f"Processing question: '{question[:100]}'")

        # ── Step 1: Retrieval ────────────────────────────────────────────────
        t_retrieval_start = time.perf_counter()
        sources, context = self.retriever.retrieve_with_context(question)
        retrieval_latency_ms = (time.perf_counter() - t_retrieval_start) * 1000

        if not sources:
            logger.warning("No relevant context found — answering with no context")
            context = "No relevant documents found."

        # ── Step 2: Build prompt ─────────────────────────────────────────────
        user_message = self.prompt.format(context=context, question=question)

        # ── Step 3: LLM generation ───────────────────────────────────────────
        t_gen_start = time.perf_counter()
        llm_response: LLMResponse = self.llm.complete(
            system_prompt=self.prompt.system,
            user_message=user_message,
        )
        generation_latency_ms = (time.perf_counter() - t_gen_start) * 1000

        total_latency_ms = retrieval_latency_ms + generation_latency_ms

        logger.info(
            f"Answer generated | sources={len(sources)} | "
            f"tokens={llm_response.total_tokens} | "
            f"latency={total_latency_ms:.0f}ms "
            f"(retrieval={retrieval_latency_ms:.0f}ms + gen={generation_latency_ms:.0f}ms)"
        )

        return RAGAnswer(
            question=question,
            answer=llm_response.text,
            sources=sources,
            model=llm_response.model,
            prompt_tokens=llm_response.prompt_tokens,
            completion_tokens=llm_response.completion_tokens,
            total_tokens=llm_response.total_tokens,
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=generation_latency_ms,
            total_latency_ms=total_latency_ms,
            context_used=context,
        )
