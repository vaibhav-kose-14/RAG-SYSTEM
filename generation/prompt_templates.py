"""
generation/prompt_templates.py
All LLM prompts live here so they can be versioned, tested, and swapped
without touching generation logic.
"""

from dataclasses import dataclass


@dataclass
class PromptTemplate:
    system: str
    user_template: str  # Expects {context} and {question} placeholders

    def format(self, context: str, question: str) -> str:
        return self.user_template.format(context=context, question=question)


# ── Default RAG prompt ────────────────────────────────────────────────────────

RAG_PROMPT = PromptTemplate(
    system=(
        "You are a precise and helpful AI assistant. "
        "Answer questions using ONLY the provided context. "
        "If the context does not contain enough information to answer "
        "the question, say so clearly — do not make up information. "
        "Cite the source documents when possible."
    ),
    user_template=(
        "Context:\n"
        "{context}\n\n"
        "---\n\n"
        "Question: {question}\n\n"
        "Answer (based only on the context above):"
    ),
)

# ── Concise variant for short answers ────────────────────────────────────────

CONCISE_PROMPT = PromptTemplate(
    system=(
        "You are a helpful assistant. Answer in 1-3 sentences using only "
        "the provided context. If the context is insufficient, say 'I don't know'."
    ),
    user_template=(
        "Context:\n{context}\n\nQuestion: {question}\n\nBrief answer:"
    ),
)

# ── Prompt registry ───────────────────────────────────────────────────────────

PROMPT_REGISTRY: dict[str, PromptTemplate] = {
    "default": RAG_PROMPT,
    "concise": CONCISE_PROMPT,
}


def get_prompt(name: str = "default") -> PromptTemplate:
    if name not in PROMPT_REGISTRY:
        raise ValueError(f"Unknown prompt: '{name}'. Available: {list(PROMPT_REGISTRY)}")
    return PROMPT_REGISTRY[name]
