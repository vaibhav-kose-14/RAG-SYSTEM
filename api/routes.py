"""
api/routes.py
FastAPI route handlers.

Endpoints:
  GET  /health           — liveness + readiness check
  POST /upload-document  — ingest a file into the vector store
  POST /query            — answer a question using RAG
"""

import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse

from api.dependencies import (
    get_shared_embedder,
    get_shared_generator,
    get_shared_vector_store,
)
from api.schemas import (
    ErrorResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SourceDocument,
    UploadResponse,
)
from config.logging_config import get_logger
from config.settings import get_settings
from ingestion.pipeline import IngestionPipeline
from monitoring.metrics_tracker import MetricsTracker

logger = get_logger(__name__)
settings = get_settings()
metrics = MetricsTracker()

router = APIRouter()


# ── Health ────────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(vector_store=Depends(get_shared_vector_store)):
    """Liveness + readiness check. Returns system configuration and doc count."""
    return HealthResponse(
        status="ok",
        version=settings.APP_VERSION,
        vector_store_type=settings.VECTOR_STORE_TYPE,
        vector_store_doc_count=vector_store.count(),
        embedding_model=settings.EMBEDDING_MODEL,
        llm_provider=settings.LLM_PROVIDER,
        llm_model=settings.LLM_MODEL,
    )


# ── Upload ────────────────────────────────────────────────────────────────────

@router.post(
    "/upload-document",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Ingestion"],
)
async def upload_document(
    file: UploadFile = File(...),
    vector_store=Depends(get_shared_vector_store),
    embedder=Depends(get_shared_embedder),
):
    """
    Upload a PDF, DOCX, or HTML file. The file is ingested, chunked,
    embedded, and stored in the vector database.
    """
    allowed = {".pdf", ".docx", ".html", ".htm", ".txt", ".md"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{suffix}'. Allowed: {sorted(allowed)}",
        )

    # Write upload to a temp file (UploadFile is a stream)
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        logger.info(f"Ingesting uploaded file: {file.filename}")

        # Run ingestion pipeline
        pipeline = IngestionPipeline()
        chunks = pipeline.ingest_file(tmp_path)

        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No text could be extracted from the uploaded file.",
            )

        # Generate embeddings and store
        texts = [c.text for c in chunks]
        chunk_ids = [c.chunk_id for c in chunks]
        metadatas = [{**c.metadata, "source_path": str(tmp_path), "file_name": file.filename}
                     for c in chunks]

        embeddings = embedder.embed_texts(texts)
        vector_store.add_documents(chunk_ids, texts, embeddings, metadatas)
        vector_store.save()

        logger.info(f"Stored {len(chunks)} chunks from {file.filename}")
        return UploadResponse(
            filename=file.filename,
            chunks_created=len(chunks),
            message=f"Successfully ingested '{file.filename}' into {len(chunks)} chunks.",
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Ingestion failed for {file.filename}: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion error: {str(exc)}",
        )
    finally:
        tmp_path.unlink(missing_ok=True)


# ── Query ─────────────────────────────────────────────────────────────────────

@router.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query(
    request: QueryRequest,
    generator=Depends(get_shared_generator),
):
    """
    Answer a question using the RAG pipeline.
    Retrieves relevant document chunks, then generates a grounded answer.
    """
    try:
        logger.info(f"Query received: '{request.question[:80]}'")

        # Override top_k if provided in request
        if request.top_k:
            generator.retriever.top_k = request.top_k

        # Override prompt variant if provided
        if request.prompt_variant and request.prompt_variant != "default":
            from generation.prompt_templates import get_prompt
            generator.prompt = get_prompt(request.prompt_variant)

        rag_answer = generator.answer(request.question)

        # Track metrics asynchronously (non-blocking)
        metrics.record_query(
            question=rag_answer.question,
            latency_ms=rag_answer.total_latency_ms,
            tokens=rag_answer.total_tokens,
            num_sources=len(rag_answer.sources),
        )

        sources = [
            SourceDocument(
                chunk_id=s.chunk_id,
                file_name=s.file_name,
                score=round(s.score, 4),
                excerpt=s.text[:200],
            )
            for s in rag_answer.sources
        ]

        return QueryResponse(
            question=rag_answer.question,
            answer=rag_answer.answer,
            sources=sources,
            model=rag_answer.model,
            total_tokens=rag_answer.total_tokens,
            retrieval_latency_ms=round(rag_answer.retrieval_latency_ms, 2),
            generation_latency_ms=round(rag_answer.generation_latency_ms, 2),
            total_latency_ms=round(rag_answer.total_latency_ms, 2),
        )

    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        logger.error(f"Query failed: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query error: {str(exc)}",
        )
