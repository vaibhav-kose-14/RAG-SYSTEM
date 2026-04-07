"""
api/schemas.py
Pydantic models for request validation and response serialisation.
Keeping schemas in one file makes it easy to evolve the API contract.
"""

from typing import Optional
from pydantic import BaseModel, Field


# ── Request models ────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000, description="User question")
    top_k: Optional[int] = Field(default=None, ge=1, le=20, description="Override retrieval top_k")
    prompt_variant: Optional[str] = Field(default="default", description="Prompt template name")

    class Config:
        json_schema_extra = {
            "example": {
                "question": "What is Retrieval Augmented Generation?",
                "top_k": 5,
            }
        }


# ── Response models ───────────────────────────────────────────────────────────

class SourceDocument(BaseModel):
    chunk_id: str
    file_name: str
    score: float
    excerpt: str = Field(description="First 200 chars of the chunk text")


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceDocument]
    model: str
    total_tokens: int
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float


class UploadResponse(BaseModel):
    filename: str
    chunks_created: int
    message: str


class HealthResponse(BaseModel):
    status: str
    version: str
    vector_store_type: str
    vector_store_doc_count: int
    embedding_model: str
    llm_provider: str
    llm_model: str


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
