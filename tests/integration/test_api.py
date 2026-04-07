"""
tests/integration/test_api.py
Integration tests for the FastAPI routes using the async test client.
These mock the generator so they don't require a real LLM or vector store.
"""

import io
import pytest
from unittest.mock import MagicMock, patch
from httpx import AsyncClient, ASGITransport

from main import app
from api.dependencies import get_shared_generator, get_shared_vector_store


@pytest.fixture
def mock_vector_store():
    store = MagicMock()
    store.count.return_value = 42
    return store


@pytest.fixture
def mock_generator():
    from generation.generator import RAGAnswer
    from retrieval.retriever import RetrievalResult

    gen = MagicMock()
    gen.answer.return_value = RAGAnswer(
        question="What is RAG?",
        answer="RAG stands for Retrieval Augmented Generation.",
        sources=[
            RetrievalResult(
                chunk_id="doc_0001",
                text="RAG combines retrieval with generation.",
                score=0.91,
                source_path="/tmp/doc.txt",
                file_name="doc.txt",
            )
        ],
        model="gpt-4o-mini",
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        retrieval_latency_ms=45.0,
        generation_latency_ms=800.0,
        total_latency_ms=845.0,
        context_used="RAG combines retrieval with generation.",
    )
    return gen


@pytest.mark.asyncio
async def test_health_endpoint(mock_vector_store):
    app.dependency_overrides[get_shared_vector_store] = lambda: mock_vector_store

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["vector_store_doc_count"] == 42

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_query_endpoint(mock_generator, mock_vector_store):
    app.dependency_overrides[get_shared_generator] = lambda: mock_generator
    app.dependency_overrides[get_shared_vector_store] = lambda: mock_vector_store

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/query",
            json={"question": "What is RAG?"},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "RAG stands for Retrieval Augmented Generation."
    assert len(data["sources"]) == 1
    assert data["sources"][0]["file_name"] == "doc.txt"
    assert data["total_tokens"] == 150

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_query_empty_question_returns_422():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/v1/query", json={"question": "ab"})  # too short
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_upload_unsupported_type():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/upload-document",
            files={"file": ("test.xyz", b"content", "application/octet-stream")},
        )
    assert response.status_code == 415
