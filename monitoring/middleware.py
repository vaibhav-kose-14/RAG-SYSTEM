"""
monitoring/middleware.py
FastAPI middleware that logs every HTTP request with timing.
Adds X-Process-Time header to every response.
"""

import time
import uuid

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from config.logging_config import get_logger

logger = get_logger(__name__)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Logs method, path, status code, and processing time for every request.
    Also attaches a unique X-Request-ID header for tracing.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = str(uuid.uuid4())[:8]
        start = time.perf_counter()

        # Attach request ID for downstream use
        request.state.request_id = request_id

        logger.info(
            f"→ {request.method} {request.url.path} "
            f"[req={request_id}]"
        )

        try:
            response: Response = await call_next(request)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.error(
                f"✗ {request.method} {request.url.path} "
                f"UNHANDLED ERROR in {elapsed_ms:.0f}ms [req={request_id}]: {exc}",
                exc_info=True,
            )
            raise

        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        response.headers["X-Request-ID"] = request_id

        logger.info(
            f"← {request.method} {request.url.path} "
            f"HTTP {response.status_code} in {elapsed_ms:.0f}ms [req={request_id}]"
        )
        return response
