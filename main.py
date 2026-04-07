"""
main.py
FastAPI application factory.
Run locally:   uvicorn main:app --reload --port 8000
Production:    gunicorn main:app -k uvicorn.workers.UvicornWorker -w 4
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from config.logging_config import setup_logging
from config.settings import get_settings
from monitoring.middleware import RequestLoggingMiddleware

settings = get_settings()

setup_logging(settings.LOG_LEVEL)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.
    - on startup: pre-load the vector store and embedding model
    - on shutdown: nothing special needed
    """
    from config.logging_config import get_logger
    logger = get_logger("startup")

    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    logger.info(f"LLM provider: {settings.LLM_PROVIDER} / {settings.LLM_MODEL}")
    logger.info(f"Vector store: {settings.VECTOR_STORE_TYPE}")
    logger.info(f"Embedding model: {settings.EMBEDDING_MODEL}")

    # Pre-warm shared singletons (model weights load once at startup)
    from api.dependencies import get_shared_embedder, get_shared_vector_store
    get_shared_vector_store()
    get_shared_embedder()

    logger.info("Startup complete — ready to serve requests")
    yield
    logger.info("Shutting down")


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Production-grade Retrieval Augmented Generation API",
        lifespan=lifespan,
    )

    # ── Middleware ────────────────────────────────────────────────────────────
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],   # Restrict in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Routes ────────────────────────────────────────────────────────────────
    app.include_router(router, prefix="/api/v1")

    return app


app = create_app()
